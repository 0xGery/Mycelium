# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers>=4.46.0",
#   "peft>=0.14.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.26.0",
#   "tiktoken",
#   "sentencepiece",
#   "protobuf",
# ]
# ///

import argparse
import io
import json
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

FORBIDDEN_TOKENS = re.compile(r"\b(sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\b")


def install_lean(toolchain: str = "leanprover/lean4:v4.14.0") -> str:
    elan_bin = Path.home() / ".elan" / "bin" / "lean"
    if not elan_bin.exists():
        url = "https://" + "raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
        installer = "/tmp/elan-init.sh"
        urllib.request.urlretrieve(url, installer)
        subprocess.run(["sh", installer, "-y", "--default-toolchain", toolchain], check=True)
    return str(elan_bin)


def extract_lean_block(text: str) -> str:
    m = re.search(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def verify_lean_proof(lean_bin: str, code: str, expected_decl: str, timeout_s: int = 12) -> tuple[bool, str, str]:
    if not code or not code.strip():
        return False, "empty", "Empty output; no Lean 4 code block found."
    m_forb = FORBIDDEN_TOKENS.search(code)
    if m_forb:
        return False, "forbidden_token", f"Forbidden token `{m_forb.group(0)}` is disallowed."
    if expected_decl and expected_decl not in code:
        return False, "decl_modified", f"Required declaration `{expected_decl}` was missing or altered."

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
            return True, "ok", ""
        diag = (res.stderr or res.stdout or "Unknown Lean compilation error").strip()
        return False, "compile_error", diag[:600]
    except subprocess.TimeoutExpired:
        return False, "timeout", f"Lean typechecker exceeded {timeout_s}s timeout."
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def make_theorem_task(task_id: str, category: str, decl: str) -> dict:
    return {
        "id": task_id,
        "category": category,
        "decl": decl,
        "prompt": (
            "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, "
            "no `sorry`, no `axiom`). Output only a ```lean4 code block.\n\n"
            f"```lean4\n{decl} := by\n```"
        ),
    }


def make_code_spec_task(task_id: str, category: str, fn_code: str, decl: str) -> dict:
    return {
        "id": task_id,
        "category": category,
        "decl": decl,
        "prompt": (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no `sorry`, no `axiom`). Keep all definitions and the theorem declaration "
            "intact. Output only a ```lean4 code block.\n\n"
            f"```lean4\n{fn_code}\n\n{decl} := by\n```"
        ),
    }


def build_ood_tasks() -> list[dict]:
    return [
        # 1. Custom algebraic data types & structural tree induction (unseen in training)
        make_code_spec_task(
            "ood-01",
            "tree_induction",
            "inductive BinTree (α : Type)\n  | leaf\n  | node (l : BinTree α) (v : α) (r : BinTree α)\n\ndef nodeCount {α : Type} : BinTree α → Nat\n  | .leaf => 0\n  | .node l _ r => 1 + nodeCount l + nodeCount r\n\ndef mirrorTree {α : Type} : BinTree α → BinTree α\n  | .leaf => .leaf\n  | .node l v r => .node (mirrorTree r) v (mirrorTree l)",
            "theorem mirrorTree_involutive {α : Type} (t : BinTree α) : mirrorTree (mirrorTree t) = t",
        ),
        make_code_spec_task(
            "ood-02",
            "tree_induction",
            "inductive BinTree (α : Type)\n  | leaf\n  | node (l : BinTree α) (v : α) (r : BinTree α)\n\ndef nodeCount {α : Type} : BinTree α → Nat\n  | .leaf => 0\n  | .node l _ r => 1 + nodeCount l + nodeCount r\n\ndef mirrorTree {α : Type} : BinTree α → BinTree α\n  | .leaf => .leaf\n  | .node l v r => .node (mirrorTree r) v (mirrorTree l)",
            "theorem nodeCount_mirror {α : Type} (t : BinTree α) : nodeCount (mirrorTree t) = nodeCount t",
        ),
        make_code_spec_task(
            "ood-03",
            "expr_induction",
            "inductive ArithExpr\n  | lit (n : Nat)\n  | add (a b : ArithExpr)\n\ndef evalArith : ArithExpr → Nat\n  | .lit n => n\n  | .add a b => evalArith a + evalArith b\n\ndef simplifyZero : ArithExpr → ArithExpr\n  | .lit n => .lit n\n  | .add a (.lit 0) => simplifyZero a\n  | .add a b => .add (simplifyZero a) (simplifyZero b)",
            "theorem evalArith_simplifyZero (e : ArithExpr) : evalArith (simplifyZero e) = evalArith e",
        ),
        # 2. Unseen List induction & compositional lemmas
        make_theorem_task(
            "ood-04",
            "list_induction",
            "theorem take_add_drop_eq (n : Nat) (xs : List α) : xs.take n ++ xs.drop n = xs",
        ),
        make_theorem_task(
            "ood-05",
            "list_induction",
            "theorem reverse_map_comm (f : α → β) (xs : List α) : (xs.map f).reverse = xs.reverse.map f",
        ),
        make_theorem_task(
            "ood-06",
            "list_induction",
            "theorem filter_append_comm (p : α → Bool) (xs ys : List α) : (xs ++ ys).filter p = xs.filter p ++ ys.filter p",
        ),
        make_theorem_task(
            "ood-07",
            "list_induction",
            "theorem zip_length_eq_min (xs : List α) (ys : List β) : (List.zip xs ys).length = min xs.length ys.length",
        ),
        make_code_spec_task(
            "ood-08",
            "list_induction",
            "def prodList : List Nat → Nat\n  | [] => 1\n  | x :: xs => x * prodList xs",
            "theorem prodList_append (xs ys : List Nat) : prodList (xs ++ ys) = prodList xs * prodList ys",
        ),
        # 3. Unseen BitVec 32 / 64 / 256 involution & associativity laws
        make_theorem_task(
            "ood-09",
            "bitvec_ood",
            "theorem bv64_xor_cancel_right (x y : BitVec 64) : (x ^^^ y) ^^^ y = x",
        ),
        make_theorem_task(
            "ood-10",
            "bitvec_ood",
            "theorem bv32_not_not (x : BitVec 32) : ~~~(~~~x) = x",
        ),
        make_theorem_task(
            "ood-11",
            "bitvec_ood",
            "theorem bv256_and_assoc (x y z : BitVec 256) : (x &&& y) &&& z = x &&& (y &&& z)",
        ),
        make_theorem_task(
            "ood-12",
            "bitvec_ood",
            "theorem bv64_or_assoc (x y z : BitVec 64) : (x ||| y) ||| z = x ||| (y ||| z)",
        ),
        # 4. Multi-field protocol structures & conservation invariants (unseen)
        make_code_spec_task(
            "ood-13",
            "protocol_invariant",
            "structure VaultLedger where\n  liquid : Nat\n  staked : Nat\n\ndef stakeFunds (v : VaultLedger) (amt : Nat) : VaultLedger :=\n  if amt ≤ v.liquid then { liquid := v.liquid - amt, staked := v.staked + amt } else v",
            "theorem stakeFunds_total_preserved (v : VaultLedger) (amt : Nat) : (stakeFunds v amt).liquid + (stakeFunds v amt).staked = v.liquid + v.staked",
        ),
        make_code_spec_task(
            "ood-14",
            "protocol_invariant",
            "structure ReplayGuard where\n  highWater : Nat\n  acceptedCount : Nat\n\ndef observeSeq (g : ReplayGuard) (seq : Nat) : ReplayGuard :=\n  if g.highWater < seq then { highWater := seq, acceptedCount := g.acceptedCount + 1 } else g",
            "theorem observeSeq_highWater_mono (g : ReplayGuard) (seq : Nat) : g.highWater ≤ (observeSeq g seq).highWater",
        ),
        make_code_spec_task(
            "ood-15",
            "protocol_invariant",
            "structure QuorumBox where\n  signers : Nat\n  approvals : Nat\n\ndef addApproval (q : QuorumBox) : QuorumBox :=\n  if q.approvals < q.signers then { q with approvals := q.approvals + 1 } else q",
            "theorem addApproval_bounded (q : QuorumBox) (h : q.approvals ≤ q.signers) : (addApproval q).approvals ≤ (addApproval q).signers",
        ),
        make_code_spec_task(
            "ood-16",
            "protocol_invariant",
            "def splitThreeWay (total a b : Nat) : Nat × Nat × Nat :=\n  let x := min total a\n  let y := min (total - x) b\n  (x, y, total - x - y)",
            "theorem splitThreeWay_sum (total a b : Nat) : let r := splitThreeWay total a b; r.1 + r.2.1 + r.2.2 = total",
        ),
        make_code_spec_task(
            "ood-17",
            "protocol_invariant",
            "inductive ProposalStatus\n  | draft\n  | active\n  | executed\n  | vetoed\n  deriving DecidableEq\n\ndef vetoProposal : ProposalStatus → ProposalStatus\n  | .executed => .executed\n  | _ => .vetoed",
            "theorem vetoProposal_executed_immutable : vetoProposal .executed = .executed",
        ),
        make_code_spec_task(
            "ood-18",
            "protocol_invariant",
            "def boundedWindow (cursor winLen totalLen : Nat) : Nat :=\n  min winLen (totalLen - cursor)",
            "theorem boundedWindow_le_winLen (cursor winLen totalLen : Nat) : boundedWindow cursor winLen totalLen ≤ winLen",
        ),
        # 5. Unseen arithmetic, division, and min/max symmetry lemmas
        make_theorem_task(
            "ood-19",
            "arith_ood",
            "theorem mod_idemp_256 (x : Nat) : (x % 256) % 256 = x % 256",
        ),
        make_theorem_task(
            "ood-20",
            "arith_ood",
            "theorem add_mod_cancel_64 (a : Nat) : (a + 64) % 64 = a % 64",
        ),
        make_theorem_task(
            "ood-21",
            "arith_ood",
            "theorem mul_two_eq_add_self (n : Nat) : 2 * n = n + n",
        ),
        make_theorem_task(
            "ood-22",
            "arith_ood",
            "theorem nat_div_le_self (a b : Nat) : a / b ≤ a",
        ),
        make_theorem_task(
            "ood-23",
            "arith_ood",
            "theorem nat_min_comm (a b : Nat) : min a b = min b a",
        ),
        make_theorem_task(
            "ood-24",
            "arith_ood",
            "theorem nat_max_comm (a b : Nat) : max a b = max b a",
        ),
    ]


def generate_reply(model, tok, messages: list[dict], max_new_tokens: int) -> str:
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
    return tok.decode(out[0][prompt_len:], skip_special_tokens=True)


def evaluate_arm_ood(
    arm_name: str,
    model,
    tok,
    tasks: list[dict],
    lean_bin: str,
    max_rounds: int = 3,
    max_new_tokens: int = 384,
) -> dict:
    model.eval()
    pass_at_1 = 0
    repaired_total = 0
    records = []

    for task in tasks:
        messages = [{"role": "user", "content": task["prompt"]}]
        solved_round = 0
        last_reason = "none"
        last_diag = ""
        final_code = ""

        for round_idx in range(1, max_rounds + 1):
            reply = generate_reply(model, tok, messages, max_new_tokens=max_new_tokens)
            lean_code = extract_lean_block(reply)
            ok, reason, diag = verify_lean_proof(lean_bin, lean_code, task["decl"])
            last_reason = reason
            last_diag = diag
            final_code = lean_code

            if ok:
                solved_round = round_idx
                if round_idx == 1:
                    pass_at_1 += 1
                repaired_total += 1
                break

            if round_idx < max_rounds:
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Lean 4 verification failed (`{reason}`):\n```\n{diag}\n```\n"
                        f"Fix the Lean 4 proof using only core Lean 4 (no `sorry`, no `axiom`, "
                        f"keep all definitions and `{task['decl']}` intact). Output only a ```lean4 code block."
                    ),
                })

        records.append({
            "id": task["id"],
            "category": task["category"],
            "solved_round": solved_round,
            "final_status": "ok" if solved_round > 0 else last_reason,
            "last_diag": last_diag,
            "final_code": final_code,
        })

    n = max(1, len(tasks))
    summary = {
        "arm": arm_name,
        "total": len(tasks),
        "pass_at_1_count": pass_at_1,
        "pass_at_1_pct": round(100.0 * pass_at_1 / n, 2),
        "repair_at_3_count": repaired_total,
        "repair_at_3_pct": round(100.0 * repaired_total / n, 2),
        "repair_gain_pct": round(100.0 * (repaired_total - pass_at_1) / n, 2),
    }
    return {"summary": summary, "records": records}


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-id", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--sft-repo-id", default="nullxgery/mycelium-lean4-sft")
    ap.add_argument("--grpo-repo-id", default="nullxgery/mycelium-lean4-grpo")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    lean_bin = install_lean()
    tasks = build_ood_tasks()
    print(f"[{time.time() - t0:.1f}s] Ready: Lean 4 + {len(tasks)} unseen OOD verification tasks")

    tok = AutoTokenizer.from_pretrained(args.base_model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Arm 0: Base model
    res_base = evaluate_arm_ood(
        f"Arm 0: Base ({args.base_model_id})",
        base_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[{time.time() - t0:.1f}s] {res_base['summary']}")

    # Arm 1: Stage 1 LoRA SFT
    peft_model = PeftModel.from_pretrained(base_model, args.sft_repo_id, adapter_name="sft")
    peft_model.set_adapter("sft")
    res_sft = evaluate_arm_ood(
        f"Arm 1: Stage 1 SFT ({args.sft_repo_id})",
        peft_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[{time.time() - t0:.1f}s] {res_sft['summary']}")

    # Arm 2: Stage 2 Online GRPO
    peft_model.load_adapter(args.grpo_repo_id, adapter_name="grpo")
    peft_model.set_adapter("grpo")
    res_grpo = evaluate_arm_ood(
        f"Arm 2: Stage 2 GRPO ({args.grpo_repo_id})",
        peft_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[{time.time() - t0:.1f}s] {res_grpo['summary']}")

    print("\n================ MYCELIUM OOD BENCHMARK (24 UNSEEN TASKS) ================")
    for r in (res_base["summary"], res_sft["summary"], res_grpo["summary"]):
        print(
            f"{r['arm']:<46} | pass@1={r['pass_at_1_pct']:6.2f}% ({r['pass_at_1_count']:2d}/{r['total']}) "
            f"| repair@3={r['repair_at_3_pct']:6.2f}% ({r['repair_at_3_count']:2d}/{r['total']})"
        )
    print("==========================================================================\n")

    payload = {
        "benchmark": "mycelium-lean4-ood-24",
        "verifier": "leanprover/lean4:v4.14.0",
        "max_rounds": args.max_rounds,
        "arms": {
            "base": res_base,
            "sft": res_sft,
            "grpo": res_grpo,
        },
    }
    api = HfApi()
    api.upload_file(
        path_or_fileobj=io.BytesIO(json.dumps(payload, indent=2).encode("utf-8")),
        path_in_repo="ood_eval_results.json",
        repo_id=args.grpo_repo_id,
        repo_type="model",
        commit_message="Add 24-task unseen OOD + 3-round Lean 4 compiler repair benchmark results",
    )
    print(f"[{time.time() - t0:.1f}s] Uploaded ood_eval_results.json to {args.grpo_repo_id}")


if __name__ == "__main__":
    main()
