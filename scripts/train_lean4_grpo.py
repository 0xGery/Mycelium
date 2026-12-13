# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers>=4.46.0",
#   "trl>=0.15.0",
#   "peft>=0.14.0",
#   "accelerate>=1.0.0",
#   "datasets>=3.0.0",
#   "huggingface_hub>=0.26.0",
#   "tiktoken",
#   "sentencepiece",
#   "protobuf",
# ]
# ///

import argparse
import inspect
import re
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

FORBIDDEN_TOKENS = re.compile(r"\b(sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\b")


def install_lean(toolchain: str = "leanprover/lean4:v4.14.0") -> str:
    elan_bin = Path.home() / ".elan" / "bin" / "lean"
    if not elan_bin.exists():
        url = "https://" + "raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
        installer = "/tmp/elan-init.sh"
        urllib.request.urlretrieve(url, installer)
        subprocess.run(["sh", installer, "-y", "--default-toolchain", toolchain], check=True)
    return str(elan_bin)


def extract_lean_block(text: str) -> tuple[str, bool]:
    m = re.search(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), True
    return text.strip(), False


def verify_lean_proof(lean_bin: str, code: str, expected_decl: str, timeout_s: int = 10) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty"
    if FORBIDDEN_TOKENS.search(code):
        return False, "forbidden_token"
    if expected_decl and expected_decl not in code:
        return False, "decl_modified"

    with tempfile.NamedTemporaryFile(suffix=".lean", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        res = subprocess.run(
            [lean_bin, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode == 0:
            return True, "ok"
        diag = (res.stderr or res.stdout or "").lower()
        if "unsolved goals" in diag and "unknown identifier" not in diag and "type mismatch" not in diag:
            return False, "unsolved_goals"
        return False, "compile_error"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def completion_to_str(comp) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list):
        return "\n".join(m.get("content", "") for m in comp if isinstance(m, dict))
    return str(comp)


def filter_kwargs(cls, kwargs: dict) -> dict:
    valid = set(inspect.signature(cls.__init__).parameters.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def evaluate_split(model, tok, rows: list[dict], lean_bin: str, max_new_tokens: int = 320) -> dict:
    model.eval()
    passed = 0
    unsolved_goals = 0
    forbidden = 0
    decl_mod = 0
    compile_err = 0

    for row in rows:
        messages = [{"role": "user", "content": row["prompt"]}]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([prompt_text], return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )

        completion = tok.decode(out[0][prompt_len:], skip_special_tokens=True)
        lean_code, _ = extract_lean_block(completion)
        ok, reason = verify_lean_proof(lean_bin, lean_code, row["decl"])
        if ok:
            passed += 1
        elif reason == "unsolved_goals":
            unsolved_goals += 1
        elif reason == "forbidden_token":
            forbidden += 1
        elif reason == "decl_modified":
            decl_mod += 1
        else:
            compile_err += 1

    total = max(1, len(rows))
    return {
        "pass_at_1": round(100.0 * passed / total, 2),
        "passed": passed,
        "total": len(rows),
        "unsolved_goals": unsolved_goals,
        "compile_error": compile_err,
        "forbidden": forbidden,
        "decl_modified": decl_mod,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--dataset-id", default="nullxgery/mycelium-lean4-v1")
    ap.add_argument("--sft-repo-id", default="nullxgery/mycelium-lean4-sft")
    ap.add_argument("--grpo-repo-id", default="nullxgery/mycelium-lean4-grpo")
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--grpo-epochs", type=int, default=3)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=320)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    lean_bin = install_lean()
    print(f"[{time.time() - t0:.1f}s] Lean 4 binary ready: {lean_bin}")

    ds = load_dataset(args.dataset_id)
    sft_rows = [dict(r) for r in ds["train_sft"]]
    rl_rows = [dict(r) for r in ds["train_rl"]]
    test_rows = [dict(r) for r in ds["test"]]
    print(f"[{time.time() - t0:.1f}s] Loaded splits: train_sft={len(sft_rows)}, train_rl={len(rl_rows)}, test={len(test_rows)}")

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Arm 0: Base model evaluation
    arm0 = evaluate_split(base_model, tok, test_rows, lean_bin, max_new_tokens=args.max_completion_length)
    print(f"[{time.time() - t0:.1f}s] Arm 0 (Base) test metrics: {arm0}")

    # Attach LoRA adapter for Stage 1 SFT + Stage 2 GRPO
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Stage 1: LoRA SFT on compiler-verified proofs
    sft_formatted = []
    for r in sft_rows:
        msgs = [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": f"```lean4\n{r['lean4_proof']}\n```"},
        ]
        sft_formatted.append({"text": tok.apply_chat_template(msgs, tokenize=False)})
    sft_ds = Dataset.from_list(sft_formatted)

    sft_dir = "/tmp/mycelium-sft"
    sft_args = SFTConfig(
        **filter_kwargs(
            SFTConfig,
            {
                "output_dir": sft_dir,
                "num_train_epochs": args.sft_epochs,
                "per_device_train_batch_size": 4,
                "gradient_accumulation_steps": 2,
                "learning_rate": 2e-4,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.1,
                "bf16": True,
                "logging_steps": 2,
                "save_strategy": "no",
                "report_to": "none",
                "dataset_text_field": "text",
                "max_seq_length": 1024,
                "max_length": 1024,
            },
        )
    )
    sft_trainer_kwargs = {
        "model": model,
        "args": sft_args,
        "train_dataset": sft_ds,
    }
    sft_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in sft_params:
        sft_trainer_kwargs["processing_class"] = tok
    elif "tokenizer" in sft_params:
        sft_trainer_kwargs["tokenizer"] = tok

    print(f"[{time.time() - t0:.1f}s] Starting Stage 1 LoRA SFT...")
    sft_trainer = SFTTrainer(**sft_trainer_kwargs)
    sft_trainer.train()

    arm1 = evaluate_split(model, tok, test_rows, lean_bin, max_new_tokens=args.max_completion_length)
    print(f"[{time.time() - t0:.1f}s] Arm 1 (Stage 1 SFT) test metrics: {arm1}")
    model.push_to_hub(args.sft_repo_id, private=args.private)
    tok.push_to_hub(args.sft_repo_id, private=args.private)
    print(f"[{time.time() - t0:.1f}s] Pushed Stage 1 SFT adapter to {args.sft_repo_id}")

    # Stage 2: Online GRPO with shaped Lean 4 compiler reward
    rl_formatted = []
    for r in rl_rows:
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        rl_formatted.append({"prompt": prompt_str, "decl": r["decl"]})
    rl_ds = Dataset.from_list(rl_formatted)

    def lean4_reward_fn(prompts, completions, decl=None, **kwargs) -> list[float]:
        decls = decl if decl is not None else [""] * len(completions)
        texts = [completion_to_str(c) for c in completions]

        def score_one(item: tuple[str, str]) -> float:
            raw_text, expected_decl = item
            lean_code, has_fence = extract_lean_block(raw_text)
            ok, reason = verify_lean_proof(lean_bin, lean_code, expected_decl)
            if ok:
                return 1.2 if has_fence else 1.05
            if reason == "unsolved_goals":
                return -0.10
            if reason in ("empty", "forbidden_token", "decl_modified"):
                return -1.0
            return -0.35

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(score_one, zip(texts, decls)))

    grpo_dir = "/tmp/mycelium-grpo"
    grpo_args = GRPOConfig(
        **filter_kwargs(
            GRPOConfig,
            {
                "output_dir": grpo_dir,
                "num_train_epochs": args.grpo_epochs,
                "per_device_train_batch_size": 8,
                "gradient_accumulation_steps": 2,
                "learning_rate": 1e-5,
                "bf16": True,
                "num_generations": args.num_generations,
                "max_completion_length": args.max_completion_length,
                "max_prompt_length": 512,
                "beta": 0.02,
                "logging_steps": 1,
                "save_strategy": "no",
                "report_to": "none",
            },
        )
    )
    grpo_trainer_kwargs = {
        "model": model,
        "reward_funcs": lean4_reward_fn,
        "args": grpo_args,
        "train_dataset": rl_ds,
    }
    grpo_params = inspect.signature(GRPOTrainer.__init__).parameters
    if "processing_class" in grpo_params:
        grpo_trainer_kwargs["processing_class"] = tok
    elif "tokenizer" in grpo_params:
        grpo_trainer_kwargs["tokenizer"] = tok

    print(f"[{time.time() - t0:.1f}s] Starting Stage 2 Online GRPO (G={args.num_generations}, shaped compiler reward)...")
    grpo_trainer = GRPOTrainer(**grpo_trainer_kwargs)
    grpo_trainer.train()

    arm2 = evaluate_split(model, tok, test_rows, lean_bin, max_new_tokens=args.max_completion_length)
    print("\n================ MYCELIUM LEAN 4 RESULTS ================")
    print(f"Arm 0 (Base {args.model_id}): {arm0}")
    print(f"Arm 1 (Stage 1 LoRA SFT):      {arm1}")
    print(f"Arm 2 (Stage 2 Lean 4 GRPO):   {arm2}")
    print("=========================================================\n")

    model.push_to_hub(args.grpo_repo_id, private=args.private)
    tok.push_to_hub(args.grpo_repo_id, private=args.private)
    print(f"[{time.time() - t0:.1f}s] Pushed final GRPO adapter to {args.grpo_repo_id}")


if __name__ == "__main__":
    main()
