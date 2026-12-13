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


def parse_open_goals(diag: str) -> list[str]:
    if "unsolved goals" not in diag:
        return []
    blocks = re.split(r"(?m)^.*error:\s*unsolved goals\s*$", diag)
    if len(blocks) < 2:
        return []
    tail = blocks[-1].strip()
    goals = [g.strip() for g in re.split(r"\n\s*\n", tail) if "⊢" in g]
    return goals if goals else [tail[:400]]


def verify_lean_proof(
    lean_bin: str,
    code: str,
    expected_decl: str,
    required_prefix: str = "",
    timeout_s: int = 12,
) -> tuple[bool, str, str, list[str]]:
    if not code or not code.strip():
        return False, "empty", "Empty output; no Lean 4 code block found.", []
    m_forb = FORBIDDEN_TOKENS.search(code)
    if m_forb:
        return False, "forbidden_token", f"Forbidden token `{m_forb.group(0)}` is disallowed.", []
    if expected_decl and expected_decl not in code:
        return False, "decl_modified", f"Required declaration `{expected_decl}` was missing or altered.", []
    if required_prefix.strip() and required_prefix.strip() not in code:
        return False, "decl_modified", "Prefix definitions were missing or altered.", []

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
            return True, "ok", "", []
        diag = (res.stderr or res.stdout or "Unknown Lean compilation error").strip()
        goals = parse_open_goals(diag)
        lower = diag.lower()
        is_pure_unsolved = (
            len(goals) > 0
            and "unknown identifier" not in lower
            and "type mismatch" not in lower
            and "unknown tactic" not in lower
        )
        return False, ("unsolved_goals" if is_pure_unsolved else "compile_error"), diag[:900], goals
    except subprocess.TimeoutExpired:
        return False, "timeout", f"Lean typechecker exceeded {timeout_s}s timeout.", []
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def try_tactic_closers(
    lean_bin: str,
    lean_code: str,
    expected_decl: str,
    required_prefix: str,
    diag: str = "",
) -> str | None:
    raw_lines = lean_code.rstrip().splitlines()
    lines = [ln for ln in raw_lines if ln.strip()]
    if not lines:
        return None

    candidates: list[str] = []
    if "no goals to be solved" in diag and len(raw_lines) > 1:
        for trim in (1, 2):
            if len(raw_lines) > trim:
                candidates.append("\n".join(raw_lines[:-trim]))

    last_line = lines[-1]
    indent = last_line[: len(last_line) - len(last_line.lstrip())] or "  "
    base = lean_code.rstrip()

    candidates.extend([
        f"{base}\n{indent}all_goals omega",
        f"{base}\n{indent}all_goals (simp_all [Nat.and_assoc, Nat.or_assoc, Nat.xor_assoc]; try omega)",
        f"{base}\n{indent}all_goals (split <;> simp_all <;> try omega)",
        f"{base}\n{indent}all_goals ac_rfl",
        f"{base}; omega",
        f"{base} <;> omega",
    ])

    for cand in candidates:
        ok, _, _, _ = verify_lean_proof(lean_bin, cand, expected_decl, required_prefix)
        if ok:
            return cand
    return None


def validate_lemma_sig(lean_bin: str, prefix_code: str, lemma_sig: str) -> bool:
    if not lemma_sig.startswith("private theorem "):
        return False
    probe = (
        f"{prefix_code.strip()}\n\n{lemma_sig} := by\n  sorry\n"
        if prefix_code.strip()
        else f"{lemma_sig} := by\n  sorry\n"
    )
    with tempfile.NamedTemporaryFile(suffix=".lean", mode="w", delete=False) as f:
        f.write(probe)
        tmp_path = f.name
    try:
        res = subprocess.run([lean_bin, tmp_path], capture_output=True, text=True, timeout=10)
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def lift_open_goal_to_lemma(lean_bin: str, prefix_code: str, open_goal: str, idx: int) -> str | None:
    if "⊢" not in open_goal:
        return None
    ctx_part, target_part = open_goal.split("⊢", 1)

    def sanitize(s: str) -> str:
        s = s.replace("✝", "_ctx")
        s = re.sub(r"\b(?:Type|Sort)\s+u_\d+\b", "Type", s)
        return s

    goal_type = sanitize(" ".join(ln.strip() for ln in target_part.strip().splitlines() if ln.strip()))
    if not goal_type:
        return None

    ident_pat = re.compile(r"[^\W\d][\w']*")
    raw_binders: list[tuple[list[str], str]] = []
    for raw_ln in ctx_part.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("case ") or ":" not in ln:
            continue
        lhs, rhs = ln.split(":", 1)
        lc, rc = sanitize(lhs.strip()), sanitize(rhs.strip())
        names = lc.split()
        if names and rc and all(ident_pat.fullmatch(n) for n in names):
            raw_binders.append((names, rc))

    needed = set(ident_pat.findall(goal_type))
    kept: list[str] = []
    for names, rc in reversed(raw_binders):
        used = [n for n in names if n in needed]
        if used:
            kept.append(f"({' '.join(used)} : {rc})")
            needed.update(ident_pat.findall(rc))
    kept.reverse()

    binder_str = (" " + " ".join(kept)) if kept else ""
    sig = f"private theorem mycelium_subgoal_{idx}{binder_str} : {goal_type}"
    return sig if validate_lemma_sig(lean_bin, prefix_code, sig) else None


def build_prompt(prefix_code: str, decl: str, extra_hint: str = "") -> str:
    skeleton = f"{prefix_code.strip()}\n\n{decl} := by\n" if prefix_code.strip() else f"{decl} := by\n"
    hint_block = f"\n{extra_hint.strip()}\n" if extra_hint.strip() else ""
    if prefix_code.strip():
        return (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no `sorry`, no `axiom`). Keep all definitions and the theorem declaration "
            f"intact. Output only a ```lean4 code block.\n{hint_block}\n"
            f"```lean4\n{skeleton}```"
        )
    return (
        "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, "
        f"no `sorry`, no `axiom`). Output only a ```lean4 code block.\n{hint_block}\n"
        f"```lean4\n{skeleton}```"
    )


def make_theorem_task(task_id: str, category: str, decl: str) -> dict:
    return {
        "id": task_id,
        "category": category,
        "prefix_code": "",
        "decl": decl,
        "prompt": build_prompt("", decl),
    }


def make_code_spec_task(task_id: str, category: str, fn_code: str, decl: str) -> dict:
    return {
        "id": task_id,
        "category": category,
        "prefix_code": fn_code,
        "decl": decl,
        "prompt": build_prompt(fn_code, decl),
    }


def build_ood_tasks() -> list[dict]:
    return [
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


def generate_candidates(
    model,
    tok,
    messages: list[dict],
    num_candidates: int,
    max_new_tokens: int,
) -> list[str]:
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([prompt_text], return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    replies: list[str] = []
    with torch.no_grad():
        greedy = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    replies.append(tok.decode(greedy[0][prompt_len:], skip_special_tokens=True))

    if num_candidates > 1:
        with torch.no_grad():
            sampled = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.65,
                top_p=0.95,
                num_return_sequences=num_candidates - 1,
                pad_token_id=tok.pad_token_id,
            )
        for seq in sampled:
            replies.append(tok.decode(seq[prompt_len:], skip_special_tokens=True))

    return replies


def score_progress(status: str, goals: list[str], diag: str) -> tuple[int, int]:
    if status == "ok":
        return (100, 0)
    if status == "unsolved_goals":
        return (50, -len(goals))
    if status == "compile_error":
        return (20, -len(diag))
    return (0, 0)


def evaluate_arm_ood(
    arm_name: str,
    model,
    tok,
    tasks: list[dict],
    lean_bin: str,
    max_rounds: int = 3,
    candidates_per_round: int = 4,
    max_new_tokens: int = 448,
) -> dict:
    model.eval()
    pass_at_1 = 0
    repaired_total = 0
    records = []

    for task in tasks:
        prefix_code = task["prefix_code"]
        decl = task["decl"]
        thm_name = decl.split()[1]
        solved_round = 0
        best_attempt: tuple[str, str, str, list[str], str] | None = None
        helper_blocks: list[str] = []
        helper_sigs: list[str] = []

        for round_idx in range(1, max_rounds + 1):
            cur_prefix = (
                f"{prefix_code.strip()}\n\n" + "\n\n".join(helper_blocks)
                if helper_blocks
                else prefix_code
            )

            if round_idx == 1:
                messages = [{"role": "user", "content": task["prompt"]}]
            elif round_idx == 2 and best_attempt is not None:
                b_reply, b_status, b_diag, b_goals, _ = best_attempt
                candidate_sigs: list[str] = []
                for gi, g_text in enumerate(b_goals[:2], start=1):
                    ls = lift_open_goal_to_lemma(lean_bin, cur_prefix, g_text, gi)
                    if ls and ls not in candidate_sigs:
                        candidate_sigs.append(ls)

                plan_prompt = (
                    "Propose 1 or 2 small standalone `private theorem` signatures (ending with `:= by sorry`) "
                    f"needed to prove the theorem below in core Lean 4. Output only a ```lean4 block.\n\n"
                    f"Diagnostics:\n```\n{b_diag[:600]}\n```\n\n"
                    f"```lean4\n{cur_prefix.strip()}\n\n{decl} := by\n```"
                )
                for p_rep in generate_candidates(model, tok, [{"role": "user", "content": plan_prompt}], 2, 220):
                    for pm in re.finditer(
                        r"(?m)^(?:private\s+|protected\s+)?(?:lemma|theorem)\s+([^\n:]+:\s*[^\n]+?)\s*:=",
                        extract_lean_block(p_rep),
                    ):
                        db = pm.group(1).strip()
                        if db.split()[0] != thm_name:
                            psig = f"private theorem {db}"
                            if psig not in candidate_sigs and validate_lemma_sig(lean_bin, cur_prefix, psig):
                                candidate_sigs.append(psig)

                for hsig in candidate_sigs[:3]:
                    sbody = hsig[len("private theorem ") :].strip()
                    sub_prompt = build_prompt(
                        cur_prefix,
                        hsig,
                        extra_hint="Use core Lean 4 tactics like `omega`, `simp`, `cases`, or `induction`.",
                    )
                    for srep in generate_candidates(model, tok, [{"role": "user", "content": sub_prompt}], candidates_per_round, max_new_tokens):
                        scode = extract_lean_block(srep)
                        sok, sst, sdiag, _ = verify_lean_proof(lean_bin, scode, sbody, cur_prefix)
                        if not sok and (sst == "unsolved_goals" or "no goals to be solved" in sdiag):
                            closed = try_tactic_closers(lean_bin, scode, sbody, cur_prefix, sdiag)
                            if closed:
                                sok, scode = True, closed
                        if sok:
                            hm = re.search(
                                rf"(?m)^(?:private\s+|protected\s+)?(?:lemma|theorem)\s+({re.escape(sbody)}\s*:=.*)",
                                scode,
                                flags=re.DOTALL,
                            )
                            if hm:
                                hblk = f"private theorem {hm.group(1).strip()}"
                                helper_blocks.append(hblk)
                                helper_sigs.append(hsig)
                                cur_prefix = f"{cur_prefix}\n\n{hblk}".strip()
                                break

                if helper_blocks:
                    hnames = ", ".join(
                        s.split("(")[0].split(":")[0].replace("private theorem ", "").strip()
                        for s in helper_sigs
                    )
                    messages = [
                        {
                            "role": "user",
                            "content": build_prompt(
                                cur_prefix,
                                decl,
                                extra_hint=f"Use verified helper theorem(s) `{hnames}` in scope above `{thm_name}` to complete the proof.",
                            ),
                        }
                    ]
                else:
                    messages = [
                        {"role": "user", "content": build_prompt(cur_prefix, decl)},
                        {"role": "assistant", "content": b_reply},
                        {
                            "role": "user",
                            "content": (
                                f"Lean 4 verification failed (`{b_status}`):\n```\n{b_diag}\n```\n"
                                f"Fix the Lean 4 proof using only core Lean 4 (no `sorry`, no `axiom`, "
                                f"keep all definitions and `{decl}` intact). Output only a ```lean4 code block."
                            ),
                        },
                    ]
            else:
                assert best_attempt is not None
                b_reply, b_status, b_diag, _, _ = best_attempt
                messages = [
                    {"role": "user", "content": build_prompt(cur_prefix, decl)},
                    {"role": "assistant", "content": b_reply},
                    {
                        "role": "user",
                        "content": (
                            f"Lean 4 verification failed (`{b_status}`):\n```\n{b_diag}\n```\n"
                            f"Fix the Lean 4 proof keeping all helper theorems and `{decl}` intact. "
                            "Output only a ```lean4 code block."
                        ),
                    },
                ]

            replies = generate_candidates(model, tok, messages, candidates_per_round, max_new_tokens)
            for idx, reply in enumerate(replies):
                lean_code = extract_lean_block(reply)
                ok, reason, diag, goals = verify_lean_proof(lean_bin, lean_code, decl, prefix_code)

                # Strict 1-shot greedy check for pass@1
                if round_idx == 1 and idx == 0 and ok:
                    pass_at_1 += 1
                    repaired_total += 1
                    solved_round = 1
                    best_attempt = (reply, "ok", "", [], lean_code)
                    break

                if not ok and (reason == "unsolved_goals" or "no goals to be solved" in diag):
                    closed = try_tactic_closers(lean_bin, lean_code, decl, prefix_code, diag)
                    if closed:
                        ok = True
                        reason = "ok"
                        diag = ""
                        goals = []
                        lean_code = closed

                if ok:
                    solved_round = round_idx
                    repaired_total += 1
                    best_attempt = (reply, "ok", "", [], lean_code)
                    break

                if best_attempt is None or score_progress(reason, goals, diag) > score_progress(
                    best_attempt[1], best_attempt[3], best_attempt[2]
                ):
                    best_attempt = (reply, reason, diag, goals, lean_code)

            if solved_round > 0:
                break

        assert best_attempt is not None
        records.append({
            "id": task["id"],
            "category": task["category"],
            "solved_round": solved_round,
            "final_status": "ok" if solved_round > 0 else best_attempt[1],
            "helper_lemmas": helper_sigs or None,
            "last_diag": best_attempt[2],
            "final_code": best_attempt[4],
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
    ap.add_argument("--sft-repo-id", default="nullxgery/mycelium-lean4-sft-v3")
    ap.add_argument("--grpo-repo-id", default="nullxgery/mycelium-lean4-grpo-v3")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--candidates-per-round", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=448)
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

    res_base = evaluate_arm_ood(
        f"Arm 0: Base ({args.base_model_id})",
        base_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        candidates_per_round=args.candidates_per_round,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[{time.time() - t0:.1f}s] {res_base['summary']}")

    peft_model = PeftModel.from_pretrained(base_model, args.sft_repo_id, adapter_name="sft")
    peft_model.set_adapter("sft")
    res_sft = evaluate_arm_ood(
        f"Arm 1: Stage 1 SFT ({args.sft_repo_id})",
        peft_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        candidates_per_round=args.candidates_per_round,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[{time.time() - t0:.1f}s] {res_sft['summary']}")

    peft_model.load_adapter(args.grpo_repo_id, adapter_name="grpo")
    peft_model.set_adapter("grpo")
    res_grpo = evaluate_arm_ood(
        f"Arm 2: Stage 2 GRPO ({args.grpo_repo_id})",
        peft_model,
        tok,
        tasks,
        lean_bin,
        max_rounds=args.max_rounds,
        candidates_per_round=args.candidates_per_round,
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
        "candidates_per_round": args.candidates_per_round,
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
        commit_message="Update 24-task OOD benchmark with Mycelium sub-lemma decomposition & tactic closers",
    )
    print(f"[{time.time() - t0:.1f}s] Uploaded ood_eval_results.json to {args.grpo_repo_id}")


if __name__ == "__main__":
    main()
