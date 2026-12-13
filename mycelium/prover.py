from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from mycelium.checker import (
    CheckResult,
    TheoremTarget,
    ensure_lean_binary,
    extract_lean_block,
    parse_theorem_target,
    verify_lean_candidate,
)
from mycelium.refuter import refute_theorem

DEFAULT_REPO_URL = "git+https://github.com/0xGery/Mycelium.git#egg=mycelium-lean4[local]"
SENTINEL_PREFIX = "MYCELIUM_OUTCOME_JSON:"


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
    helper_lemmas: list[str] | None = None
    diagnostics: str = ""


class HFProverBackend:
    """Generates Lean 4 proof candidates via HF Inference Endpoint or GPU worker."""

    def __init__(
        self,
        backend: str = "hf-job",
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
                "Local GPU/CPU execution requires `torch`, `transformers`, and `peft`. "
                "Use `--backend hf-job` (default) or `--backend hf-endpoint`."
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
        with torch.no_grad():
            greedy_out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tok.pad_token_id,
            )
        replies.append(self._tok.decode(greedy_out[0][prompt_len:], skip_special_tokens=True))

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


def _build_theorem_prompt(prefix_code: str, signature: str, extra_hint: str = "") -> str:
    skeleton = (
        f"{prefix_code}\n\n{signature} := by\n"
        if prefix_code.strip()
        else f"{signature} := by\n"
    )
    hint_block = f"\n{extra_hint.strip()}\n" if extra_hint.strip() else ""
    if prefix_code.strip():
        return (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no `sorry`, no `axiom`, no `native_decide`). Keep all definitions, "
            "helper theorems, and the target theorem declaration intact. Output only a ```lean4 code block.\n"
            f"{hint_block}\n"
            f"```lean4\n{skeleton}```"
        )
    return (
        "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, "
        "no `sorry`, no `axiom`, no `native_decide`). Output only a ```lean4 code block.\n"
        f"{hint_block}\n"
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


def _try_tactic_closers(
    lean_bin: str,
    lean_code: str,
    expected_signature: str,
    required_prefix: str,
) -> CheckResult | None:
    """Probes core Lean 4 finishing tactics on `unsolved_goals` candidates."""
    lines = [ln for ln in lean_code.rstrip().splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    indent = last_line[: len(last_line) - len(last_line.lstrip())] or "  "
    base = lean_code.rstrip()

    closers = [
        f"{base}\n{indent}all_goals omega",
        f"{base}\n{indent}all_goals (simp_all; try omega)",
        f"{base}\n{indent}all_goals ac_rfl",
        f"{base}; omega",
        f"{base} <;> omega",
    ]
    for candidate in closers:
        chk = verify_lean_candidate(
            lean_bin=lean_bin,
            code=candidate,
            expected_signature=expected_signature,
            required_prefix=required_prefix,
        )
        if chk.ok:
            return chk
    return None


def _validate_lemma_statement(lean_bin: str, prefix_code: str, lemma_sig: str, timeout_s: int = 10) -> bool:
    """Checks that a proposed helper theorem signature is well-typed in Lean 4 before proving it."""
    if not lemma_sig.startswith("private theorem "):
        return False
    probe = (
        f"{prefix_code.strip()}\n\n{lemma_sig} := by\n  sorry\n"
        if prefix_code.strip()
        else f"{lemma_sig} := by\n  sorry\n"
    )
    with tempfile.TemporaryDirectory(prefix="mycelium_sig_") as tmpdir:
        p = Path(tmpdir) / "SigCheck.lean"
        p.write_text(probe, encoding="utf-8")
        try:
            res = subprocess.run(
                [lean_bin, str(p)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _lift_open_goal_to_lemma(
    lean_bin: str,
    prefix_code: str,
    open_goal: str,
    idx: int,
) -> str | None:
    """Converts a Lean 4 `unsolved goals` block into a minimal, type-checked `private theorem`."""
    if "⊢" not in open_goal:
        return None
    ctx_part, target_part = open_goal.split("⊢", 1)
    goal_type = " ".join(line.strip() for line in target_part.strip().splitlines() if line.strip())
    if not goal_type:
        return None

    def sanitize(s: str) -> str:
        s = s.replace("✝", "_ctx")
        s = re.sub(r"\bType\s+u_\d+\b", "Type", s)
        s = re.sub(r"\bSort\s+u_\d+\b", "Type", s)
        return s

    goal_type = sanitize(goal_type)
    raw_binders: list[tuple[list[str], str]] = []
    ident_pat = re.compile(r"[^\W\d][\w']*")

    for raw_line in ctx_part.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("case ") or ":" not in line:
            continue
        lhs, rhs = line.split(":", 1)
        lhs_clean = sanitize(lhs.strip())
        rhs_clean = sanitize(rhs.strip())
        if not lhs_clean or not rhs_clean:
            continue
        names = lhs_clean.split()
        if not names or not all(ident_pat.fullmatch(n) for n in names):
            continue
        raw_binders.append((names, rhs_clean))

    needed_tokens = set(ident_pat.findall(goal_type))
    kept_binders: list[str] = []
    for names, rhs_clean in reversed(raw_binders):
        used_names = [n for n in names if n in needed_tokens]
        if used_names:
            kept_binders.append(f"({' '.join(used_names)} : {rhs_clean})")
            needed_tokens.update(ident_pat.findall(rhs_clean))
    kept_binders.reverse()

    binder_str = (" " + " ".join(kept_binders)) if kept_binders else ""
    lemma_sig = f"private theorem mycelium_subgoal_{idx}{binder_str} : {goal_type}"
    if _validate_lemma_statement(lean_bin, prefix_code, lemma_sig):
        return lemma_sig
    return None


def _plan_helper_lemmas(
    prover: HFProverBackend,
    lean_bin: str,
    prefix_code: str,
    target: TheoremTarget,
    diagnostics: str,
) -> list[str]:
    """Asks the model to decompose a stuck theorem into 1-2 standalone helper theorem signatures."""
    context_block = f"{prefix_code.strip()}\n\n{target.signature} := by\n" if prefix_code.strip() else f"{target.signature} := by\n"
    prompt = (
        "The following Lean 4 theorem got stuck during direct proof search. "
        "Propose 1 or 2 small, standalone helper `private theorem` signatures (ending with `:= by sorry`) "
        "that capture the missing arithmetic, case-split, or inductive step needed to prove the theorem. "
        "Use only core Lean 4 (no Mathlib). Output only a ```lean4 code block.\n\n"
        f"Compiler diagnostics:\n```\n{diagnostics[:800]}\n```\n\n"
        f"```lean4\n{context_block}```"
    )
    replies = prover.generate_candidates([{"role": "user", "content": prompt}], num_candidates=2, max_new_tokens=256)
    valid_sigs: list[str] = []
    seen: set[str] = set()

    for reply in replies:
        code = extract_lean_block(reply)
        for m in re.finditer(r"(?m)^(?:private\s+|protected\s+)?(?:lemma|theorem)\s+([^\n:]+:\s*[^\n]+?)\s*:=", code):
            decl_body = m.group(1).strip()
            name_tok = decl_body.split()[0]
            if name_tok == target.name:
                continue
            lemma_sig = f"private theorem {decl_body}"
            if lemma_sig in seen:
                continue
            seen.add(lemma_sig)
            if _validate_lemma_statement(lean_bin, prefix_code, lemma_sig):
                valid_sigs.append(lemma_sig)
                if len(valid_sigs) >= 2:
                    return valid_sigs
    return valid_sigs


def _extract_lemma_block(code: str, sig_body: str) -> str | None:
    """Extracts the verified helper block and normalizes its header to `private theorem`."""
    m = re.search(
        rf"(?m)^(?:private\s+|protected\s+)?(?:lemma|theorem)\s+({re.escape(sig_body)}\s*:=.*)",
        code,
        flags=re.DOTALL,
    )
    if not m:
        return None
    return f"private theorem {m.group(1).strip()}"


def _prove_sublemma(
    prover: HFProverBackend,
    lean_bin: str,
    prefix_code: str,
    lemma_sig: str,
    num_candidates: int,
) -> tuple[str | None, int]:
    """Attempts to prove a single decomposed helper theorem."""
    sig_body = lemma_sig.removeprefix("private theorem ").strip()
    prompt = _build_theorem_prompt(
        prefix_code,
        lemma_sig,
        extra_hint="Use core Lean 4 tactics such as `omega`, `simp`, `cases`, or `induction`.",
    )
    replies = prover.generate_candidates([{"role": "user", "content": prompt}], num_candidates=num_candidates)
    checked = 0
    for raw_reply in replies:
        checked += 1
        lean_code = extract_lean_block(raw_reply)
        chk = verify_lean_candidate(
            lean_bin=lean_bin,
            code=lean_code,
            expected_signature=sig_body,
            required_prefix=prefix_code,
        )
        if not chk.ok and chk.status == "unsolved_goals":
            closed = _try_tactic_closers(lean_bin, lean_code, sig_body, prefix_code)
            if closed and closed.ok:
                chk = closed
        if chk.ok:
            block = _extract_lemma_block(chk.lean_code, sig_body)
            if block:
                return block, checked
    return None, checked


def _run_prove_hf_job(
    source_code: str,
    theorem_name: str,
    budget_rounds: int,
    candidates_per_round: int,
    base_model_id: str,
    adapter_id: str,
    flavor: str,
    t0: float,
    stream_logs: bool = True,
) -> ProveOutcome:
    hf_bin = shutil.which("hf")
    if not hf_bin:
        raise RuntimeError("`hf` CLI not found in PATH. Install `huggingface_hub[cli]` first.")

    with tempfile.TemporaryDirectory(prefix="mycelium_hfjob_") as tmpdir:
        tmp_lean = Path(tmpdir) / "target.lean"
        tmp_lean.write_text(source_code, encoding="utf-8")

        cmd = [
            hf_bin,
            "jobs",
            "uv",
            "run",
            "--flavor",
            flavor,
            "--secrets",
            "HF_TOKEN",
            "--with",
            DEFAULT_REPO_URL,
            "mycelium",
            "prove",
            str(tmp_lean),
            "--theorem",
            theorem_name,
            "--budget",
            str(budget_rounds),
            "--candidates",
            str(candidates_per_round),
            "--backend",
            "local",
            "--base-model-id",
            base_model_id,
            "--adapter-id",
            adapter_id,
            "--skip-refute",
            "--sentinel-json",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        tail_lines: list[str] = []
        payload: dict | None = None

        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n")
            if SENTINEL_PREFIX in line:
                raw_json = line.split(SENTINEL_PREFIX, 1)[1].strip()
                payload = json.loads(raw_json)
                continue
            tail_lines.append(line)
            if len(tail_lines) > 40:
                tail_lines.pop(0)
            if stream_logs and (
                "url:" in line
                or "id:" in line
                or "Loading weights:" in line
                or "→ " in line
                or "✓ " in line
                or "✗ " in line
                or "? " in line
            ):
                print(f"  [hf-job] {line.strip()}", file=sys.stderr, flush=True)

        rc = proc.wait()
        if payload is None:
            return ProveOutcome(
                outcome="Stuck",
                theorem=theorem_name,
                elapsed_s=round(time.time() - t0, 2),
                rounds_used=0,
                candidates_checked=0,
                diagnostics=f"HF Job exited with code {rc} without sentinel payload:\n" + "\n".join(tail_lines),
            )

        return ProveOutcome(
            outcome=payload["outcome"],
            theorem=payload["theorem"],
            elapsed_s=round(time.time() - t0, 2),
            rounds_used=payload.get("rounds_used", budget_rounds),
            candidates_checked=payload.get("candidates_checked", 0),
            verified_code=payload.get("verified_code"),
            counterexample=payload.get("counterexample"),
            partial_code=payload.get("partial_code"),
            open_goals=payload.get("open_goals"),
            helper_lemmas=payload.get("helper_lemmas"),
            diagnostics=payload.get("diagnostics", ""),
        )


def run_prove(
    source_code: str,
    theorem_name: str,
    budget_rounds: int = 3,
    candidates_per_round: int = 4,
    backend: str = "hf-job",
    base_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    adapter_id: str = "nullxgery/mycelium-lean4-grpo-v2",
    endpoint_url: str | None = None,
    flavor: str = "h200",
    skip_refute: bool = False,
    stream_logs: bool = True,
) -> ProveOutcome:
    t0 = time.time()
    target = parse_theorem_target(source_code, theorem_name)

    # 1. Pre-flight counterexample check -> False
    if not skip_refute:
        lean_bin = ensure_lean_binary()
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

    # 2. Remote Hugging Face Jobs GPU execution
    if backend == "hf-job":
        return _run_prove_hf_job(
            source_code=source_code,
            theorem_name=theorem_name,
            budget_rounds=budget_rounds,
            candidates_per_round=candidates_per_round,
            base_model_id=base_model_id,
            adapter_id=adapter_id,
            flavor=flavor,
            t0=t0,
            stream_logs=stream_logs,
        )

    lean_bin = ensure_lean_binary()
    prover = HFProverBackend(
        backend=backend,
        base_model_id=base_model_id,
        adapter_id=adapter_id,
        endpoint_url=endpoint_url,
    )

    best_attempt: tuple[str, CheckResult] | None = None
    total_checked = 0
    verified_helper_blocks: list[str] = []
    verified_helper_sigs: list[str] = []

    # Round 1: Direct whole-theorem exploration
    initial_prompt = _build_theorem_prompt(target.prefix_code, target.signature)
    replies = prover.generate_candidates([{"role": "user", "content": initial_prompt}], num_candidates=candidates_per_round)
    for raw_reply in replies:
        total_checked += 1
        lean_code = extract_lean_block(raw_reply)
        chk = verify_lean_candidate(
            lean_bin=lean_bin,
            code=lean_code,
            expected_signature=target.signature,
            required_prefix=target.prefix_code,
        )
        if not chk.ok and chk.status == "unsolved_goals":
            closed = _try_tactic_closers(lean_bin, lean_code, target.signature, target.prefix_code)
            if closed and closed.ok:
                chk = closed
        if chk.ok:
            return ProveOutcome(
                outcome="Proved",
                theorem=theorem_name,
                elapsed_s=round(time.time() - t0, 2),
                rounds_used=1,
                candidates_checked=total_checked,
                verified_code=chk.lean_code,
            )
        if best_attempt is None or _score_progress(chk) > _score_progress(best_attempt[1]):
            best_attempt = (raw_reply, chk)

    # Rounds 2..budget: Plan -> Split -> Explore -> Assemble
    for round_idx in range(2, budget_rounds + 1):
        assert best_attempt is not None
        prev_reply, prev_chk = best_attempt

        current_prefix = target.prefix_code
        if verified_helper_blocks:
            joined_helpers = "\n\n".join(verified_helper_blocks)
            current_prefix = f"{target.prefix_code}\n\n{joined_helpers}".strip()

        if round_idx == 2:
            if stream_logs:
                print("→ splitting  decomposing stuck obligation into helper theorems", file=sys.stderr, flush=True)
            candidate_sigs: list[str] = []
            for g_idx, g_text in enumerate(prev_chk.open_goals[:2], start=1):
                lifted = _lift_open_goal_to_lemma(lean_bin, current_prefix, g_text, g_idx)
                if lifted and lifted not in candidate_sigs:
                    candidate_sigs.append(lifted)

            planned = _plan_helper_lemmas(prover, lean_bin, current_prefix, target, prev_chk.diagnostics)
            for p_sig in planned:
                if p_sig not in candidate_sigs:
                    candidate_sigs.append(p_sig)

            for sig in candidate_sigs[:3]:
                if stream_logs:
                    print(f"→ sublemma   exploring `{sig}`", file=sys.stderr, flush=True)
                helper_block, sub_checked = _prove_sublemma(
                    prover=prover,
                    lean_bin=lean_bin,
                    prefix_code=current_prefix,
                    lemma_sig=sig,
                    num_candidates=candidates_per_round,
                )
                total_checked += sub_checked
                if helper_block:
                    verified_helper_blocks.append(helper_block)
                    verified_helper_sigs.append(sig)
                    current_prefix = f"{current_prefix}\n\n{helper_block}".strip()
                    if stream_logs:
                        print(f"✓ sublemma   proved `{sig.split(':')[0].strip()}`", file=sys.stderr, flush=True)

        if verified_helper_blocks and round_idx == 2:
            if stream_logs:
                print(
                    f"→ assembling combining {len(verified_helper_blocks)} verified helper theorem(s) into `{target.name}`",
                    file=sys.stderr,
                    flush=True,
                )
            helper_names = ", ".join(s.split("(")[0].split(":")[0].replace("private theorem ", "").strip() for s in verified_helper_sigs)
            assemble_hint = (
                f"You have already verified helper theorem(s) `{helper_names}` in scope above `{target.name}`. "
                f"Use them (e.g., via `simp [{helper_names}]`, `rw [...]`, or `omega`) to complete `{target.name}`."
            )
            assemble_prompt = _build_theorem_prompt(current_prefix, target.signature, extra_hint=assemble_hint)
            messages: list[dict[str, str]] = [{"role": "user", "content": assemble_prompt}]
        else:
            repair_prefix_note = (
                f" Keep all verified helper theorems above `{target.name}` intact."
                if verified_helper_blocks
                else ""
            )
            messages = [
                {"role": "user", "content": _build_theorem_prompt(current_prefix, target.signature)},
                {"role": "assistant", "content": prev_reply},
                {
                    "role": "user",
                    "content": (
                        f"Lean 4 verification failed (`{prev_chk.status}`):\n```\n{prev_chk.diagnostics}\n```\n"
                        f"Fix the Lean 4 proof using only core Lean 4 (no `sorry`, no `axiom`, no `native_decide`, "
                        f"keep all definitions and `{target.signature}` intact.{repair_prefix_note}) Output only a ```lean4 code block."
                    ),
                },
            ]

        replies = prover.generate_candidates(messages, num_candidates=candidates_per_round)
        for raw_reply in replies:
            total_checked += 1
            lean_code = extract_lean_block(raw_reply)
            chk = verify_lean_candidate(
                lean_bin=lean_bin,
                code=lean_code,
                expected_signature=target.signature,
                required_prefix=target.prefix_code,
            )
            if not chk.ok and chk.status == "unsolved_goals":
                closed = _try_tactic_closers(lean_bin, lean_code, target.signature, target.prefix_code)
                if closed and closed.ok:
                    chk = closed
            if chk.ok:
                return ProveOutcome(
                    outcome="Proved",
                    theorem=theorem_name,
                    elapsed_s=round(time.time() - t0, 2),
                    rounds_used=round_idx,
                    candidates_checked=total_checked,
                    verified_code=chk.lean_code,
                    helper_lemmas=verified_helper_sigs or None,
                )
            if _score_progress(chk) > _score_progress(best_attempt[1]):
                best_attempt = (raw_reply, chk)

    assert best_attempt is not None
    return ProveOutcome(
        outcome="Stuck",
        theorem=theorem_name,
        elapsed_s=round(time.time() - t0, 2),
        rounds_used=budget_rounds,
        candidates_checked=total_checked,
        partial_code=best_attempt[1].lean_code,
        open_goals=best_attempt[1].open_goals,
        helper_lemmas=verified_helper_sigs or None,
        diagnostics=best_attempt[1].diagnostics,
    )
