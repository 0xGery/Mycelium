from __future__ import annotations

import os
import time
from dataclasses import dataclass

from mycelium.checker import (
    CheckResult,
    TheoremTarget,
    ensure_lean_binary,
    extract_lean_block,
    parse_theorem_target,
    verify_lean_candidate,
)
from mycelium.refuter import refute_theorem


@dataclass
class ProveOutcome:
    outcome: str  # "Proved" | "False" | "Stuck"
    theorem: str
    elapsed_s: float
    rounds_used: int
    candidates_checked: int
    verified_code: str | None = None
    counterexample: str | None = None
    partial_code: str | None = None
    open_goals: list[str] | None = None
    diagnostics: str = ""


class HFProverBackend:
    """Generates Lean 4 proof candidates using nullxgery/mycelium-lean4-grpo-v2."""

    def __init__(
        self,
        backend: str = "local",
        base_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        adapter_id: str = "nullxgery/mycelium-lean4-grpo-v2",
        endpoint_url: str | None = None,
    ):
        self.backend = backend
        self.base_model_id = base_model_id
        self.adapter_id = adapter_id
        self.endpoint_url = endpoint_url or os.environ.get("MYCELIUM_ENDPOINT_URL")
        self._model = None
        self._tok = None
        self._client = None

    def _load_local(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local neural prover requires `torch`, `transformers`, and `peft`. "
                "Run with `uv run --extra local mycelium prove ...` or pass `--backend hf-endpoint`."
            ) from exc

        self._tok = AutoTokenizer.from_pretrained(self.base_model_id)
        self._tok.padding_side = "left"
        if self._tok.pad_token_id is None:
            self._tok.pad_token_id = self._tok.eos_token_id

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            torch_dtype=dtype,
            device_map="auto",
        )
        self._model = PeftModel.from_pretrained(base, self.adapter_id)
        self._model.eval()

    def _load_endpoint(self) -> None:
        if self._client is not None:
            return
        if not self.endpoint_url:
            raise RuntimeError(
                "No inference endpoint URL configured. Set `MYCELIUM_ENDPOINT_URL` or pass `--endpoint-url`."
            )
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(base_url=self.endpoint_url, token=os.environ.get("HF_TOKEN"))

    def generate_candidates(
        self,
        messages: list[dict[str, str]],
        num_candidates: int = 4,
        max_new_tokens: int = 448,
    ) -> list[str]:
        if self.backend == "hf-endpoint":
            self._load_endpoint()
            assert self._client is not None
            replies: list[str] = []
            for idx in range(num_candidates):
                resp = self._client.chat.completions.create(
                    model=self.adapter_id,
                    messages=messages,
                    max_tokens=max_new_tokens,
                    temperature=0.0 if idx == 0 else 0.65,
                    top_p=0.95,
                )
                replies.append(resp.choices[0].message.content or "")
            return replies

        self._load_local()
        import torch

        assert self._tok is not None and self._model is not None
        prompt_text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok([prompt_text], return_tensors="pt").to(self._model.device)
        prompt_len = inputs["input_ids"].shape[1]

        replies = []
        # Candidate 0: deterministic greedy pass
        with torch.no_grad():
            greedy_out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tok.pad_token_id,
            )
        replies.append(self._tok.decode(greedy_out[0][prompt_len:], skip_special_tokens=True))

        # Candidates 1..k-1: parallel sampled exploration
        if num_candidates > 1:
            with torch.no_grad():
                sampled_out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.65,
                    top_p=0.95,
                    num_return_sequences=num_candidates - 1,
                    pad_token_id=self._tok.pad_token_id,
                )
            for seq in sampled_out:
                replies.append(self._tok.decode(seq[prompt_len:], skip_special_tokens=True))

        return replies


def _build_initial_prompt(target: TheoremTarget) -> str:
    skeleton = (
        f"{target.prefix_code}\n\n{target.signature} := by\n"
        if target.prefix_code
        else f"{target.signature} := by\n"
    )
    if target.prefix_code:
        return (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no `sorry`, no `axiom`, no `native_decide`). Keep all definitions and "
            "the theorem declaration intact. Output only a ```lean4 code block.\n\n"
            f"```lean4\n{skeleton}```"
        )
    return (
        "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, "
        "no `sorry`, no `axiom`, no `native_decide`). Output only a ```lean4 code block.\n\n"
        f"```lean4\n{skeleton}```"
    )


def _score_progress(res: CheckResult) -> tuple[int, int]:
    """Higher tuple is closer to a complete proof."""
    if res.ok:
        return (100, 0)
    if res.status == "unsolved_goals":
        return (50, -len(res.open_goals))
    if res.status == "compile_error":
        return (20, -len(res.diagnostics))
    if res.status == "decl_modified":
        return (5, 0)
    return (0, 0)


def run_prove(
    source_code: str,
    theorem_name: str,
    budget_rounds: int = 3,
    candidates_per_round: int = 4,
    backend: str = "local",
    base_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    adapter_id: str = "nullxgery/mycelium-lean4-grpo-v2",
    endpoint_url: str | None = None,
    skip_refute: bool = False,
) -> ProveOutcome:
    t0 = time.time()
    lean_bin = ensure_lean_binary()
    target = parse_theorem_target(source_code, theorem_name)

    # 1. Pre-flight counterexample check -> False
    if not skip_refute:
        ref = refute_theorem(lean_bin, target)
        if ref.falsified:
            return ProveOutcome(
                outcome="False",
                theorem=theorem_name,
                elapsed_s=round(time.time() - t0, 2),
                rounds_used=0,
                candidates_checked=0,
                counterexample=ref.counterexample,
                diagnostics=ref.reason,
            )

    # 2. Explore -> Check -> Re-plan loop
    prover = HFProverBackend(
        backend=backend,
        base_model_id=base_model_id,
        adapter_id=adapter_id,
        endpoint_url=endpoint_url,
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": _build_initial_prompt(target)}]

    best_attempt: tuple[str, CheckResult] | None = None
    total_checked = 0

    for round_idx in range(1, budget_rounds + 1):
        replies = prover.generate_candidates(messages, num_candidates=candidates_per_round)
        round_best: tuple[str, CheckResult] | None = None

        for raw_reply in replies:
            total_checked += 1
            lean_code = extract_lean_block(raw_reply)
            chk = verify_lean_candidate(
                lean_bin=lean_bin,
                code=lean_code,
                expected_signature=target.signature,
                required_prefix=target.prefix_code,
            )
            if chk.ok:
                return ProveOutcome(
                    outcome="Proved",
                    theorem=theorem_name,
                    elapsed_s=round(time.time() - t0, 2),
                    rounds_used=round_idx,
                    candidates_checked=total_checked,
                    verified_code=chk.lean_code,
                )

            if round_best is None or _score_progress(chk) > _score_progress(round_best[1]):
                round_best = (raw_reply, chk)

        assert round_best is not None
        if best_attempt is None or _score_progress(round_best[1]) > _score_progress(best_attempt[1]):
            best_attempt = round_best

        if round_idx < budget_rounds:
            best_reply, best_chk = round_best
            messages.append({"role": "assistant", "content": best_reply})
            messages.append({
                "role": "user",
                "content": (
                    f"Lean 4 verification failed (`{best_chk.status}`):\n```\n{best_chk.diagnostics}\n```\n"
                    f"Fix the Lean 4 proof using only core Lean 4 (no `sorry`, no `axiom`, no `native_decide`, "
                    f"keep all definitions and `{target.signature}` intact). Output only a ```lean4 code block."
                ),
            })

    # 3. Exhausted budget without full proof -> Stuck
    stuck_code = best_attempt[1].lean_code if best_attempt else None
    stuck_goals = best_attempt[1].open_goals if best_attempt else []
    stuck_diag = best_attempt[1].diagnostics if best_attempt else "No candidates generated."
    return ProveOutcome(
        outcome="Stuck",
        theorem=theorem_name,
        elapsed_s=round(time.time() - t0, 2),
        rounds_used=budget_rounds,
        candidates_checked=total_checked,
        partial_code=stuck_code,
        open_goals=stuck_goals,
        diagnostics=stuck_diag,
    )
