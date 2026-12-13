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


def build_crypto_state_50_tasks() -> list[dict]:
    return [
        # 1. Modular & Prime-Field Limb Arithmetic (10)
        make_theorem_task(
            "crypto-01",
            "mod_field_arith",
            "theorem mod_add_comm_256 (a b : Nat) : (a + b) % 256 = (b + a) % 256",
        ),
        make_theorem_task(
            "crypto-02",
            "mod_field_arith",
            "theorem mod_add_idemp_p65537 (a b : Nat) : ((a % 65537) + (b % 65537)) % 65537 = (a + b) % 65537",
        ),
        make_theorem_task(
            "crypto-03",
            "mod_field_arith",
            "theorem mod_sub_add_cancel_p65537 (a b : Nat) (ha : a < 65537) (hb : b < 65537) : ((a + 65537 - b) % 65537 + b) % 65537 = a",
        ),
        make_theorem_task(
            "crypto-04",
            "mod_field_arith",
            "theorem mod_lt_prime (x : Nat) : x % 2147483647 < 2147483647",
        ),
        make_theorem_task(
            "crypto-05",
            "mod_field_arith",
            "theorem limb128_reconstruct_bound (lo hi : Nat) (hlo : lo < 2 ^ 128) (hhi : hi < 2 ^ 128) : lo + hi * (2 ^ 128) < 2 ^ 256",
        ),
        make_theorem_task(
            "crypto-06",
            "mod_field_arith",
            "theorem limb128_lo_extract (lo hi : Nat) (hlo : lo < 2 ^ 128) : (lo + hi * (2 ^ 128)) % (2 ^ 128) = lo",
        ),
        make_theorem_task(
            "crypto-07",
            "mod_field_arith",
            "theorem limb128_hi_extract (lo hi : Nat) (hlo : lo < 2 ^ 128) : (lo + hi * (2 ^ 128)) / (2 ^ 128) = hi",
        ),
        make_theorem_task(
            "crypto-08",
            "mod_field_arith",
            "theorem mod_mul_comm_sym (a b m : Nat) : (a * b) % m = (b * a) % m",
        ),
        make_theorem_task(
            "crypto-09",
            "mod_field_arith",
            "theorem mod_add_assoc_sym (a b c m : Nat) : ((a + b) % m + c) % m = (a + (b + c) % m) % m",
        ),
        make_theorem_task(
            "crypto-10",
            "mod_field_arith",
            "theorem double_mod_lt_p257 (x : Nat) : (2 * (x % 257)) % 257 < 257",
        ),
        # 2. Bitwise, XOR Stream Ciphers & Feistel Rounds (10)
        make_theorem_task(
            "crypto-11",
            "bitwise_xor_mask",
            "theorem otp_encrypt_decrypt_256 (msg key : BitVec 256) : (msg ^^^ key) ^^^ key = msg",
        ),
        make_theorem_task(
            "crypto-12",
            "bitwise_xor_mask",
            "theorem otp_encrypt_decrypt_left_128 (msg key : BitVec 128) : key ^^^ (key ^^^ msg) = msg",
        ),
        make_code_spec_task(
            "crypto-13",
            "bitwise_xor_mask",
            "def feistelRound (s : BitVec 64 × BitVec 64) (k : BitVec 64) : BitVec 64 × BitVec 64 :=\n  (s.2, s.1 ^^^ (s.2 ^^^ k))\n\ndef feistelUnround (s : BitVec 64 × BitVec 64) (k : BitVec 64) : BitVec 64 × BitVec 64 :=\n  (s.2 ^^^ (s.1 ^^^ k), s.1)",
            "theorem feistel_roundtrip (l r k : BitVec 64) : feistelUnround (feistelRound (l, r) k) k = (l, r)",
        ),
        make_theorem_task(
            "crypto-14",
            "bitwise_xor_mask",
            "theorem bv256_xor_comm (a b : BitVec 256) : a ^^^ b = b ^^^ a",
        ),
        make_theorem_task(
            "crypto-15",
            "bitwise_xor_mask",
            "theorem bv256_xor_self_zero (a : BitVec 256) : a ^^^ a = 0#256",
        ),
        make_theorem_task(
            "crypto-16",
            "bitwise_xor_mask",
            "theorem bv64_and_self_idemp (a : BitVec 64) : a &&& a = a",
        ),
        make_theorem_task(
            "crypto-17",
            "bitwise_xor_mask",
            "theorem bv64_or_self_idemp (a : BitVec 64) : a ||| a = a",
        ),
        make_theorem_task(
            "crypto-18",
            "bitwise_xor_mask",
            "theorem bv128_and_comm (a b : BitVec 128) : a &&& b = b &&& a",
        ),
        make_theorem_task(
            "crypto-19",
            "bitwise_xor_mask",
            "theorem bv64_and_mask_toNat_lt (x : BitVec 64) : (x &&& 255#64).toNat < 256",
        ),
        make_theorem_task(
            "crypto-20",
            "bitwise_xor_mask",
            "theorem bv32_xor_zero_right (x : BitVec 32) : x ^^^ 0#32 = x",
        ),
        # 3. Multi-Step Protocol & Ledger State Machines (10)
        make_code_spec_task(
            "crypto-21",
            "state_machine_inv",
            "structure EscrowAccount where\n  free : Nat\n  locked : Nat\n\ndef lockEscrow (e : EscrowAccount) (amt : Nat) : EscrowAccount :=\n  if amt ≤ e.free then { free := e.free - amt, locked := e.locked + amt } else e\n\ndef releaseEscrow (e : EscrowAccount) (amt : Nat) : EscrowAccount :=\n  if amt ≤ e.locked then { free := e.free + amt, locked := e.locked - amt } else e",
            "theorem escrow_lock_release_total (e : EscrowAccount) (a b : Nat) : let e1 := lockEscrow e a; let e2 := releaseEscrow e1 b; e2.free + e2.locked = e.free + e.locked",
        ),
        make_code_spec_task(
            "crypto-22",
            "state_machine_inv",
            "structure NonceTracker where\n  lastNonce : Nat\n  txCount : Nat\n\ndef stepNonce (s : NonceTracker) (n : Nat) : NonceTracker :=\n  if s.lastNonce < n then { lastNonce := n, txCount := s.txCount + 1 } else s",
            "theorem stepNonce_two_mono (s : NonceTracker) (n1 n2 : Nat) : s.lastNonce ≤ (stepNonce (stepNonce s n1) n2).lastNonce",
        ),
        make_code_spec_task(
            "crypto-23",
            "state_machine_inv",
            "structure TokenBucket where\n  tokens : Nat\n  capacity : Nat\n\ndef refillBucket (b : TokenBucket) (add : Nat) : TokenBucket :=\n  { b with tokens := min b.capacity (b.tokens + add) }\n\ndef consumeBucket (b : TokenBucket) (cost : Nat) : TokenBucket :=\n  if cost ≤ b.tokens then { b with tokens := b.tokens - cost } else b",
            "theorem bucket_refill_consume_le_cap (b : TokenBucket) (add cost : Nat) : (consumeBucket (refillBucket b add) cost).tokens ≤ (consumeBucket (refillBucket b add) cost).capacity",
        ),
        make_code_spec_task(
            "crypto-24",
            "state_machine_inv",
            "structure PoolState where\n  reserveA : Nat\n  reserveB : Nat\n\ndef rebalancePool (p : PoolState) (delta : Nat) (dir : Bool) : PoolState :=\n  if dir then\n    (if delta ≤ p.reserveA then { reserveA := p.reserveA - delta, reserveB := p.reserveB + delta } else p)\n  else\n    (if delta ≤ p.reserveB then { reserveA := p.reserveA + delta, reserveB := p.reserveB - delta } else p)",
            "theorem rebalancePool_sum_inv (p : PoolState) (delta : Nat) (dir : Bool) : (rebalancePool p delta dir).reserveA + (rebalancePool p delta dir).reserveB = p.reserveA + p.reserveB",
        ),
        make_code_spec_task(
            "crypto-25",
            "state_machine_inv",
            "structure CreditLine where\n  used : Nat\n  limit : Nat\n\ndef drawCredit (c : CreditLine) (amt : Nat) : CreditLine :=\n  if c.used + amt ≤ c.limit then { c with used := c.used + amt } else c\n\ndef repayCredit (c : CreditLine) (amt : Nat) : CreditLine :=\n  { c with used := c.used - amt }",
            "theorem credit_draw_repay_bounded (c : CreditLine) (d r : Nat) (h : c.used ≤ c.limit) : (repayCredit (drawCredit c d) r).used ≤ (repayCredit (drawCredit c d) r).limit",
        ),
        make_code_spec_task(
            "crypto-26",
            "state_machine_inv",
            "structure Validator where\n  stake : Nat\n  slashed : Nat\n\ndef slashValidator (v : Validator) (penalty : Nat) : Validator :=\n  let actual := min v.stake penalty\n  { stake := v.stake - actual, slashed := v.slashed + actual }",
            "theorem slashValidator_total_conserved (v : Validator) (penalty : Nat) : (slashValidator v penalty).stake + (slashValidator v penalty).slashed = v.stake + v.slashed",
        ),
        make_code_spec_task(
            "crypto-27",
            "state_machine_inv",
            "structure MultiSig where\n  threshold : Nat\n  approvals : Nat\n\ndef approveOnce (m : MultiSig) : MultiSig :=\n  if m.approvals < m.threshold then { m with approvals := m.approvals + 1 } else m",
            "theorem approveTwice_bounded (m : MultiSig) (h : m.approvals ≤ m.threshold) : (approveOnce (approveOnce m)).approvals ≤ (approveOnce (approveOnce m)).threshold",
        ),
        make_code_spec_task(
            "crypto-28",
            "state_machine_inv",
            "structure EpochClock where\n  epoch : Nat\n  slot : Nat\n  slotsPerEpoch : Nat\n\ndef tickSlot (c : EpochClock) : EpochClock :=\n  if c.slot + 1 < c.slotsPerEpoch then { c with slot := c.slot + 1 } else { c with epoch := c.epoch + 1, slot := 0 }",
            "theorem tickSlot_epoch_mono (c : EpochClock) : c.epoch ≤ (tickSlot c).epoch",
        ),
        make_code_spec_task(
            "crypto-29",
            "state_machine_inv",
            "def splitFee (fee : Nat) : Nat × Nat :=\n  (fee / 2, fee - fee / 2)",
            "theorem splitFee_exact (fee : Nat) : (splitFee fee).1 + (splitFee fee).2 = fee",
        ),
        make_code_spec_task(
            "crypto-30",
            "state_machine_inv",
            "def safeTransferAmt (bal req maxTx : Nat) : Nat :=\n  min bal (min req maxTx)",
            "theorem safeTransferAmt_bounds (bal req maxTx : Nat) : safeTransferAmt bal req maxTx ≤ bal ∧ safeTransferAmt bal req maxTx ≤ maxTx",
        ),
        # 4. Merkle Trees, Boolean Circuits & Packet Framing ADTs (10)
        make_code_spec_task(
            "crypto-31",
            "merkle_tree_adt",
            "inductive HashTree\n  | leaf (h : Nat)\n  | branch (l r : HashTree)\n\ndef leafCount : HashTree → Nat\n  | .leaf _ => 1\n  | .branch l r => leafCount l + leafCount r\n\ndef flipBranches : HashTree → HashTree\n  | .leaf h => .leaf h\n  | .branch l r => .branch (flipBranches r) (flipBranches l)",
            "theorem flipBranches_leafCount (t : HashTree) : leafCount (flipBranches t) = leafCount t",
        ),
        make_code_spec_task(
            "crypto-32",
            "merkle_tree_adt",
            "inductive HashTree\n  | leaf (h : Nat)\n  | branch (l r : HashTree)\n\ndef flipBranches : HashTree → HashTree\n  | .leaf h => .leaf h\n  | .branch l r => .branch (flipBranches r) (flipBranches l)",
            "theorem flipBranches_involutive (t : HashTree) : flipBranches (flipBranches t) = t",
        ),
        make_code_spec_task(
            "crypto-33",
            "merkle_tree_adt",
            "inductive HashTree\n  | leaf (h : Nat)\n  | branch (l r : HashTree)\n\ndef leafCount : HashTree → Nat\n  | .leaf _ => 1\n  | .branch l r => leafCount l + leafCount r",
            "theorem leafCount_pos (t : HashTree) : 1 ≤ leafCount t",
        ),
        make_code_spec_task(
            "crypto-34",
            "merkle_tree_adt",
            "inductive HashTree\n  | leaf (h : Nat)\n  | branch (l r : HashTree)\n\ndef treeDepth : HashTree → Nat\n  | .leaf _ => 0\n  | .branch l r => 1 + max (treeDepth l) (treeDepth r)\n\ndef flipBranches : HashTree → HashTree\n  | .leaf h => .leaf h\n  | .branch l r => .branch (flipBranches r) (flipBranches l)",
            "theorem flipBranches_depth (t : HashTree) : treeDepth (flipBranches t) = treeDepth t",
        ),
        make_code_spec_task(
            "crypto-35",
            "merkle_tree_adt",
            "inductive HashTree\n  | leaf (h : Nat)\n  | branch (l r : HashTree)\n\ndef leafCount : HashTree → Nat\n  | .leaf _ => 1\n  | .branch l r => leafCount l + leafCount r\n\ndef collectLeaves : HashTree → List Nat\n  | .leaf h => [h]\n  | .branch l r => collectLeaves l ++ collectLeaves r",
            "theorem collectLeaves_length (t : HashTree) : (collectLeaves t).length = leafCount t",
        ),
        make_code_spec_task(
            "crypto-36",
            "merkle_tree_adt",
            "inductive BoolCircuit\n  | var (i : Nat)\n  | neg (c : BoolCircuit)\n  | conj (a b : BoolCircuit)\n\ndef evalCircuit (env : Nat → Bool) : BoolCircuit → Bool\n  | .var i => env i\n  | .neg c => !(evalCircuit env c)\n  | .conj a b => evalCircuit env a && evalCircuit env b\n\ndef simplifyNeg : BoolCircuit → BoolCircuit\n  | .var i => .var i\n  | .neg (.neg c) => simplifyNeg c\n  | .neg c => .neg (simplifyNeg c)\n  | .conj a b => .conj (simplifyNeg a) (simplifyNeg b)",
            "theorem evalCircuit_simplifyNeg (env : Nat → Bool) (c : BoolCircuit) : evalCircuit env (simplifyNeg c) = evalCircuit env c",
        ),
        make_code_spec_task(
            "crypto-37",
            "merkle_tree_adt",
            "def sumBytes : List Nat → Nat\n  | [] => 0\n  | b :: bs => b + sumBytes bs",
            "theorem sumBytes_append (xs ys : List Nat) : sumBytes (xs ++ ys) = sumBytes xs + sumBytes ys",
        ),
        make_code_spec_task(
            "crypto-38",
            "merkle_tree_adt",
            "def sumBytes : List Nat → Nat\n  | [] => 0\n  | b :: bs => b + sumBytes bs",
            "theorem sumBytes_reverse (xs : List Nat) : sumBytes xs.reverse = sumBytes xs",
        ),
        make_code_spec_task(
            "crypto-39",
            "merkle_tree_adt",
            "def encodeFrame (payload : List Nat) : List Nat :=\n  [payload.length, 0, 0, 0] ++ payload",
            "theorem encodeFrame_length (payload : List Nat) : (encodeFrame payload).length = payload.length + 4",
        ),
        make_theorem_task(
            "crypto-40",
            "merkle_tree_adt",
            "theorem option_bind_some_eq {α β : Type} (x : α) (f : α → Option β) : (some x >>= f) = f x",
        ),
        # 5. Multi-Lemma Chains & Fold Invariants (10)
        make_code_spec_task(
            "crypto-41",
            "multi_lemma_chains",
            "def hashFold : Nat → List Nat → Nat\n  | acc, [] => acc\n  | acc, x :: xs => hashFold ((acc + x) % 65537) xs",
            "theorem hashFold_bound (acc : Nat) (xs : List Nat) (h : acc < 65537) : hashFold acc xs < 65537",
        ),
        make_code_spec_task(
            "crypto-42",
            "multi_lemma_chains",
            "def xorFold : BitVec 64 → List (BitVec 64) → BitVec 64\n  | acc, [] => acc\n  | acc, x :: xs => xorFold (acc ^^^ x) xs",
            "theorem xorFold_append (acc : BitVec 64) (xs ys : List (BitVec 64)) : xorFold acc (xs ++ ys) = xorFold (xorFold acc xs) ys",
        ),
        make_code_spec_task(
            "crypto-43",
            "multi_lemma_chains",
            "def sumBytes : List Nat → Nat\n  | [] => 0\n  | x :: xs => x + sumBytes xs\n\ntheorem sumBytes_append_helper (xs ys : List Nat) : sumBytes (xs ++ ys) = sumBytes xs + sumBytes ys := by\n  induction xs with\n  | nil => simp [sumBytes]\n  | cons x xs ih => simp [sumBytes, ih]; omega",
            "theorem sumBytes_three_chunks (a b c : List Nat) : sumBytes (a ++ b ++ c) = sumBytes a + sumBytes b + sumBytes c",
        ),
        make_code_spec_task(
            "crypto-44",
            "multi_lemma_chains",
            "structure ChannelState where\n  sent : Nat\n  acked : Nat\n\ndef sendPacket (c : ChannelState) : ChannelState :=\n  { c with sent := c.sent + 1 }\n\ndef ackPacket (c : ChannelState) : ChannelState :=\n  if c.acked < c.sent then { c with acked := c.acked + 1 } else c",
            "theorem send_then_ack_inv (c : ChannelState) (h : c.acked ≤ c.sent) : (ackPacket (sendPacket c)).acked ≤ (ackPacket (sendPacket c)).sent",
        ),
        make_code_spec_task(
            "crypto-45",
            "multi_lemma_chains",
            "def clamp64 (x : Nat) : Nat :=\n  min x 64",
            "theorem clamp64_idemp (x : Nat) : clamp64 (clamp64 x) = clamp64 x",
        ),
        make_code_spec_task(
            "crypto-46",
            "multi_lemma_chains",
            "def padToEven (xs : List Nat) : List Nat :=\n  if xs.length % 2 = 0 then xs else xs ++ [0]",
            "theorem padToEven_even_len (xs : List Nat) : (padToEven xs).length % 2 = 0",
        ),
        make_code_spec_task(
            "crypto-47",
            "multi_lemma_chains",
            "def boundedCounter (cur step maxVal : Nat) : Nat :=\n  min maxVal (cur + step)",
            "theorem boundedCounter_mono (cur step maxVal : Nat) (h : cur ≤ maxVal) : cur ≤ boundedCounter cur step maxVal",
        ),
        make_code_spec_task(
            "crypto-48",
            "multi_lemma_chains",
            "def polyEval2 (c0 c1 c2 x : Nat) : Nat :=\n  c0 + x * (c1 + x * c2)",
            "theorem polyEval2_mod_bound (c0 c1 c2 x : Nat) : (polyEval2 c0 c1 c2 x) % 65537 < 65537",
        ),
        make_code_spec_task(
            "crypto-49",
            "multi_lemma_chains",
            "def swapPair {α β : Type} (p : α × β) : β × α :=\n  (p.2, p.1)",
            "theorem swapPair_three_eq_one {α : Type} (p : α × α) : swapPair (swapPair (swapPair p)) = swapPair p",
        ),
        make_code_spec_task(
            "crypto-50",
            "multi_lemma_chains",
            "inductive MsgFrame\n  | ping (seq : Nat)\n  | data (seq len : Nat)\n  | close\n\ndef frameSeq : MsgFrame → Nat\n  | .ping s => s\n  | .data s _ => s\n  | .close => 0\n\ndef bumpFrame (delta : Nat) : MsgFrame → MsgFrame\n  | .ping s => .ping (s + delta)\n  | .data s l => .data (s + delta) l\n  | .close => .close",
            "theorem bumpFrame_zero_id (f : MsgFrame) : bumpFrame 0 f = f",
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
    by_cat: dict[str, dict[str, int]] = {}
    for rec in records:
        c = rec["category"]
        if c not in by_cat:
            by_cat[c] = {"total": 0, "pass_at_1": 0, "repair_at_3": 0}
        by_cat[c]["total"] += 1
        if rec["solved_round"] == 1:
            by_cat[c]["pass_at_1"] += 1
        if rec["solved_round"] > 0:
            by_cat[c]["repair_at_3"] += 1

    summary = {
        "arm": arm_name,
        "total": len(tasks),
        "pass_at_1_count": pass_at_1,
        "pass_at_1_pct": round(100.0 * pass_at_1 / n, 2),
        "repair_at_3_count": repaired_total,
        "repair_at_3_pct": round(100.0 * repaired_total / n, 2),
        "repair_gain_pct": round(100.0 * (repaired_total - pass_at_1) / n, 2),
        "by_category": by_cat,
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
    tasks = build_crypto_state_50_tasks()
    print(f"[{time.time() - t0:.1f}s] Ready: Lean 4 + {len(tasks)} cryptographic & state-machine OOD tasks")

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

    print("\n=========== MYCELIUM CRYPTO & STATE-MACHINE BENCHMARK (50 TASKS) ===========")
    for r in (res_base["summary"], res_sft["summary"], res_grpo["summary"]):
        print(
            f"{r['arm']:<46} | pass@1={r['pass_at_1_pct']:6.2f}% ({r['pass_at_1_count']:2d}/{r['total']}) "
            f"| repair@3={r['repair_at_3_pct']:6.2f}% ({r['repair_at_3_count']:2d}/{r['total']})"
        )
    print("==========================================================================\n")

    print("GRPO-v3 Per-Category Breakdown:")
    for cat, stats in res_grpo["summary"]["by_category"].items():
        print(f"  {cat:<22}: pass@1={stats['pass_at_1']}/{stats['total']} | repair@3={stats['repair_at_3']}/{stats['total']}")

    payload = {
        "benchmark": "mycelium-lean4-crypto-state-50",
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
        path_in_repo="crypto_state_50_results.json",
        repo_id=args.grpo_repo_id,
        repo_type="model",
        commit_message="Add 50-task cryptographic & state-machine OOD benchmark results",
    )
    print(f"[{time.time() - t0:.1f}s] Uploaded crypto_state_50_results.json to {args.grpo_repo_id}")


if __name__ == "__main__":
    main()
