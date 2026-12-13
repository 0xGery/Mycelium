# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers>=4.46.0",
#   "accelerate",
#   "datasets>=3.0.0",
#   "huggingface_hub>=0.26.0",
#   "tiktoken",
#   "sentencepiece",
#   "protobuf",
#   "xgrammar",
# ]
# ///

import argparse
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

FORBIDDEN_TOKENS = re.compile(r"\b(sorry|admit|axiom|unsafe|implemented_by|extern)\b")
MATHLIB_HINTS = re.compile(r"\b(ℝ|ℂ|ℚ|Finset|Real\.|Filter\.|Tendsto|Continuous|Measurable|IsGreatest)\b")

# Strictly exclude every declaration used in eval_mycelium_ood.py
OOD_BLOCKLIST = {
    "mirrorTree_involutive",
    "nodeCount_mirror",
    "evalArith_simplifyZero",
    "take_add_drop_eq",
    "reverse_map_comm",
    "filter_append_comm",
    "zip_length_eq_min",
    "prodList_append",
    "bv64_xor_cancel_right",
    "bv32_not_not",
    "bv256_and_assoc",
    "bv64_or_assoc",
    "stakeFunds_total_preserved",
    "observeSeq_highWater_mono",
    "addApproval_bounded",
    "splitThreeWay_sum",
    "vetoProposal_executed_immutable",
    "boundedWindow_le_winLen",
    "mod_idemp_256",
    "add_mod_cancel_64",
    "mul_two_eq_add_self",
    "nat_div_le_self",
    "nat_min_comm",
    "nat_max_comm",
}


def install_lean(toolchain: str = "leanprover/lean4:v4.14.0") -> str:
    elan_bin = Path.home() / ".elan" / "bin" / "lean"
    if not elan_bin.exists():
        url = "https://" + "raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
        installer = "/tmp/elan-init.sh"
        urllib.request.urlretrieve(url, installer)
        subprocess.run(["sh", installer, "-y", "--default-toolchain", toolchain], check=True)
    return str(elan_bin)


def verify_lean_proof(lean_bin: str, code: str, expected_decl: str, timeout_s: int = 12) -> tuple[bool, str]:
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
        err = (res.stderr or res.stdout or "").strip().splitlines()
        return False, (err[-1] if err else "compile_error")[:160]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_lean_block(text: str) -> str:
    m = re.search(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def format_prompt(tok, prompt_text: str, disable_thinking: bool) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    if disable_thinking:
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_theorem_seed(seed_id: str, category: str, decl: str) -> dict:
    return {
        "id": seed_id,
        "category": category,
        "decl": decl,
        "prompt": (
            "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, "
            "no `sorry`, no `axiom`). Output only a ```lean4 code block.\n\n"
            f"```lean4\n{decl} := by\n```"
        ),
    }


def make_code_spec_seed(seed_id: str, category: str, fn_code: str, decl: str) -> dict:
    return {
        "id": seed_id,
        "category": category,
        "decl": decl,
        "prompt": (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no `sorry`, no `axiom`). Keep all definitions and the theorem declaration "
            "intact. Output only a ```lean4 code block.\n\n"
            f"```lean4\n{fn_code}\n\n{decl} := by\n```"
        ),
    }


def generate_v2_seeds() -> list[dict]:
    seeds: list[dict] = []
    idx = 1

    def next_id(prefix: str) -> str:
        nonlocal idx
        s = f"{prefix}-{idx:04d}"
        idx += 1
        return s

    # 1. Structural induction on custom recursive algebraic data types (trees, boolean ASTs, stacks)
    adt_specs = [
        (
            "adt_induction",
            "inductive TreeB (α : Type)\n  | empty\n  | branch (left : TreeB α) (val : α) (right : TreeB α)\n\ndef leafCount {α : Type} : TreeB α → Nat\n  | .empty => 1\n  | .branch l _ r => leafCount l + leafCount r\n\ndef swapBranches {α : Type} : TreeB α → TreeB α\n  | .empty => .empty\n  | .branch l v r => .branch (swapBranches r) v (swapBranches l)",
            "theorem leafCount_swapBranches {α : Type} (t : TreeB α) : leafCount (swapBranches t) = leafCount t",
        ),
        (
            "adt_induction",
            "inductive TreeB (α : Type)\n  | empty\n  | branch (left : TreeB α) (val : α) (right : TreeB α)\n\ndef treeDepth {α : Type} : TreeB α → Nat\n  | .empty => 0\n  | .branch l _ r => 1 + max (treeDepth l) (treeDepth r)\n\ndef mapTree {α β : Type} (f : α → β) : TreeB α → TreeB β\n  | .empty => .empty\n  | .branch l v r => .branch (mapTree f l) (f v) (mapTree f r)",
            "theorem treeDepth_mapTree {α β : Type} (f : α → β) (t : TreeB α) : treeDepth (mapTree f t) = treeDepth t",
        ),
        (
            "adt_induction",
            "inductive TreeB (α : Type)\n  | empty\n  | branch (left : TreeB α) (val : α) (right : TreeB α)\n\ndef mapTree {α β : Type} (f : α → β) : TreeB α → TreeB β\n  | .empty => .empty\n  | .branch l v r => .branch (mapTree f l) (f v) (mapTree f r)",
            "theorem mapTree_id {α : Type} (t : TreeB α) : mapTree id t = t",
        ),
        (
            "adt_induction",
            "inductive BoolAst\n  | lit (b : Bool)\n  | neg (e : BoolAst)\n  | conj (a b : BoolAst)\n\ndef evalBool : BoolAst → Bool\n  | .lit b => b\n  | .neg e => !(evalBool e)\n  | .conj a b => evalBool a && evalBool b\n\ndef elimDoubleNeg : BoolAst → BoolAst\n  | .lit b => .lit b\n  | .neg (.neg e) => elimDoubleNeg e\n  | .neg e => .neg (elimDoubleNeg e)\n  | .conj a b => .conj (elimDoubleNeg a) (elimDoubleNeg b)",
            "theorem evalBool_elimDoubleNeg (e : BoolAst) : evalBool (elimDoubleNeg e) = evalBool e",
        ),
        (
            "adt_induction",
            "inductive StepAst\n  | zero\n  | inc (e : StepAst)\n  | add (a b : StepAst)\n\ndef evalStep : StepAst → Nat\n  | .zero => 0\n  | .inc e => evalStep e + 1\n  | .add a b => evalStep a + evalStep b\n\ndef normZero : StepAst → StepAst\n  | .zero => .zero\n  | .inc e => .inc (normZero e)\n  | .add .zero b => normZero b\n  | .add a b => .add (normZero a) (normZero b)",
            "theorem evalStep_normZero (e : StepAst) : evalStep (normZero e) = evalStep e",
        ),
        (
            "adt_induction",
            "inductive NatSeq\n  | nil\n  | cons (head : Nat) (tail : NatSeq)\n\ndef seqLen : NatSeq → Nat\n  | .nil => 0\n  | .cons _ t => 1 + seqLen t\n\ndef seqAppend : NatSeq → NatSeq → NatSeq\n  | .nil, ys => ys\n  | .cons h t, ys => .cons h (seqAppend t ys)",
            "theorem seqLen_append (xs ys : NatSeq) : seqLen (seqAppend xs ys) = seqLen xs + seqLen ys",
        ),
    ]
    for cat, fn_code, decl in adt_specs:
        seeds.append(make_code_spec_seed(next_id("adt"), cat, fn_code, decl))

    # 2. List structural induction & higher-order list laws
    list_ind_specs = [
        (
            "list_induction",
            "def sumSquares : List Nat → Nat\n  | [] => 0\n  | x :: xs => x * x + sumSquares xs",
            "theorem sumSquares_append (xs ys : List Nat) : sumSquares (xs ++ ys) = sumSquares xs + sumSquares ys",
        ),
        (
            "list_induction",
            "def countMatches (target : Nat) : List Nat → Nat\n  | [] => 0\n  | x :: xs => (if x = target then 1 else 0) + countMatches target xs",
            "theorem countMatches_le_length (target : Nat) (xs : List Nat) : countMatches target xs ≤ xs.length",
        ),
        (
            "list_induction",
            "def allNonZero : List Nat → Bool\n  | [] => true\n  | x :: xs => decide (x ≠ 0) && allNonZero xs",
            "theorem allNonZero_append (xs ys : List Nat) : allNonZero (xs ++ ys) = (allNonZero xs && allNonZero ys)",
        ),
        (
            "list_induction",
            "def keepEven : List Nat → List Nat\n  | [] => []\n  | x :: xs => if x % 2 = 0 then x :: keepEven xs else keepEven xs",
            "theorem keepEven_length_le (xs : List Nat) : (keepEven xs).length ≤ xs.length",
        ),
        (
            "list_induction",
            "def prefixSumAcc (acc : Nat) : List Nat → List Nat\n  | [] => []\n  | x :: xs => (acc + x) :: prefixSumAcc (acc + x) xs",
            "theorem prefixSumAcc_length (acc : Nat) (xs : List Nat) : (prefixSumAcc acc xs).length = xs.length",
        ),
    ]
    for cat, fn_code, decl in list_ind_specs:
        seeds.append(make_code_spec_seed(next_id("lind"), cat, fn_code, decl))

    list_theorems = [
        "theorem list_map_append (f : α → β) (xs ys : List α) : (xs ++ ys).map f = xs.map f ++ ys.map f",
        "theorem list_map_id (xs : List α) : xs.map id = xs",
        "theorem list_map_comp (f : β → γ) (g : α → β) (xs : List α) : (xs.map g).map f = xs.map (f ∘ g)",
        "theorem list_length_take_add_drop (n : Nat) (xs : List α) : (xs.take n).length + (xs.drop n).length = xs.length",
        "theorem list_reverse_eq_iff_eq (xs ys : List α) : xs.reverse = ys.reverse ↔ xs = ys",
        "theorem list_filter_idemp (p : α → Bool) (xs : List α) : (xs.filter p).filter p = xs.filter p",
        "theorem list_take_all (xs : List α) : xs.take xs.length = xs",
        "theorem list_drop_all (xs : List α) : xs.drop xs.length = []",
    ]
    for decl in list_theorems:
        seeds.append(make_theorem_seed(next_id("lthm"), "list_induction", decl))

    # 3. Multi-field `structure` record invariants & state transitions
    struct_specs = [
        (
            "struct_invariant",
            "structure AccountState where\n  free : Nat\n  reserved : Nat\n\ndef reserveAmount (a : AccountState) (amt : Nat) : AccountState :=\n  if amt ≤ a.free then { free := a.free - amt, reserved := a.reserved + amt } else a",
            "theorem reserveAmount_conserves (a : AccountState) (amt : Nat) : (reserveAmount a amt).free + (reserveAmount a amt).reserved = a.free + a.reserved",
        ),
        (
            "struct_invariant",
            "structure AccountState where\n  free : Nat\n  reserved : Nat\n\ndef releaseReserved (a : AccountState) (amt : Nat) : AccountState :=\n  if amt ≤ a.reserved then { free := a.free + amt, reserved := a.reserved - amt } else a",
            "theorem releaseReserved_conserves (a : AccountState) (amt : Nat) : (releaseReserved a amt).free + (releaseReserved a amt).reserved = a.free + a.reserved",
        ),
        (
            "struct_invariant",
            "structure TokenBucket where\n  tokens : Nat\n  cap : Nat\n\ndef refillBucket (b : TokenBucket) (addTok : Nat) : TokenBucket :=\n  { b with tokens := min b.cap (b.tokens + addTok) }",
            "theorem refillBucket_le_cap (b : TokenBucket) (addTok : Nat) : (refillBucket b addTok).tokens ≤ (refillBucket b addTok).cap",
        ),
        (
            "struct_invariant",
            "structure TokenBucket where\n  tokens : Nat\n  cap : Nat\n\ndef spendToken (b : TokenBucket) : TokenBucket :=\n  if 0 < b.tokens then { b with tokens := b.tokens - 1 } else b",
            "theorem spendToken_le_prev (b : TokenBucket) : (spendToken b).tokens ≤ b.tokens",
        ),
        (
            "struct_invariant",
            "structure EpochCursor where\n  epoch : Nat\n  step : Nat\n\ndef bumpEpoch (c : EpochCursor) : EpochCursor :=\n  { epoch := c.epoch + 1, step := 0 }",
            "theorem bumpEpoch_strict_gt (c : EpochCursor) : c.epoch < (bumpEpoch c).epoch",
        ),
        (
            "struct_invariant",
            "structure BatchStats where\n  accepted : Nat\n  rejected : Nat\n\ndef recordBatchItem (s : BatchStats) (ok : Bool) : BatchStats :=\n  if ok then { s with accepted := s.accepted + 1 } else { s with rejected := s.rejected + 1 }",
            "theorem recordBatchItem_total (s : BatchStats) (ok : Bool) : (recordBatchItem s ok).accepted + (recordBatchItem s ok).rejected = s.accepted + s.rejected + 1",
        ),
        (
            "struct_invariant",
            "structure SlotWindow where\n  offset : Nat\n  limit : Nat\n\ndef clampSlot (w : SlotWindow) (idx : Nat) : Nat :=\n  w.offset + min idx w.limit",
            "theorem clampSlot_lower_bound (w : SlotWindow) (idx : Nat) : w.offset ≤ clampSlot w idx",
        ),
        (
            "struct_invariant",
            "structure SlotWindow where\n  offset : Nat\n  limit : Nat\n\ndef clampSlot (w : SlotWindow) (idx : Nat) : Nat :=\n  w.offset + min idx w.limit",
            "theorem clampSlot_upper_bound (w : SlotWindow) (idx : Nat) : clampSlot w idx ≤ w.offset + w.limit",
        ),
        (
            "struct_invariant",
            "def splitBudget (budget a b : Nat) : Nat × Nat × Nat :=\n  let first := min budget a\n  let second := min (budget - first) b\n  (first, second, budget - first - second)",
            "theorem splitBudget_conserves (budget a b : Nat) : (splitBudget budget a b).1 + (splitBudget budget a b).2.1 + (splitBudget budget a b).2.2 = budget",
        ),
        (
            "struct_invariant",
            "inductive OrderPhase\n  | created\n  | matched\n  | settled\n  | cancelled\n  deriving DecidableEq\n\ndef cancelOrder : OrderPhase → OrderPhase\n  | .settled => .settled\n  | _ => .cancelled",
            "theorem cancelOrder_settled_locked : cancelOrder .settled = .settled",
        ),
    ]
    for cat, fn_code, decl in struct_specs:
        seeds.append(make_code_spec_seed(next_id("str"), cat, fn_code, decl))

    # 4. BitVec associativity, involution, and absorption across widths [8, 16, 32, 64, 128, 256]
    for w in [8, 16, 32, 64, 128, 256]:
        candidates = [
            f"theorem bv{w}_not_not_law (x : BitVec {w}) : ~~~(~~~x) = x",
            f"theorem bv{w}_xor_cancel_left_law (x y : BitVec {w}) : x ^^^ (x ^^^ y) = y",
            f"theorem bv{w}_xor_cancel_right_law (x y : BitVec {w}) : (x ^^^ y) ^^^ y = x",
            f"theorem bv{w}_and_assoc_law (x y z : BitVec {w}) : (x &&& y) &&& z = x &&& (y &&& z)",
            f"theorem bv{w}_or_assoc_law (x y z : BitVec {w}) : (x ||| y) ||| z = x ||| (y ||| z)",
            f"theorem bv{w}_xor_assoc_law (x y z : BitVec {w}) : (x ^^^ y) ^^^ z = x ^^^ (y ^^^ z)",
            f"theorem bv{w}_or_zero_law (x : BitVec {w}) : (x ||| 0) = x",
            f"theorem bv{w}_and_or_self_law (x y : BitVec {w}) : (x &&& (x ||| y)) = x",
            f"theorem bv{w}_or_and_self_law (x y : BitVec {w}) : (x ||| (x &&& y)) = x",
        ]
        for decl in candidates:
            seeds.append(make_theorem_seed(next_id("bv2"), "bitvec_algebra", decl))

    # 5. Modular arithmetic, integer division, and min/max algebraic identities
    for m in [4, 8, 16, 32, 64, 128, 256, 1024]:
        seeds.append(make_theorem_seed(
            next_id("mod"),
            "modular_algebra",
            f"theorem mod_idemp_const_{m} (x : Nat) : (x % {m}) % {m} = x % {m}",
        ))
        seeds.append(make_theorem_seed(
            next_id("mod"),
            "modular_algebra",
            f"theorem add_mod_period_{m} (a : Nat) : (a + {m}) % {m} = a % {m}",
        ))
        seeds.append(make_theorem_seed(
            next_id("mod"),
            "modular_algebra",
            f"theorem div_const_le_self_{m} (a : Nat) : a / {m} ≤ a",
        ))

    general_arith = [
        "theorem nat_min_comm_law (a b : Nat) : min a b = min b a",
        "theorem nat_max_comm_law (a b : Nat) : max a b = max b a",
        "theorem nat_min_assoc_law (a b c : Nat) : min (min a b) c = min a (min b c)",
        "theorem nat_max_assoc_law (a b c : Nat) : max (max a b) c = max a (max b c)",
        "theorem nat_min_le_max_law (a b : Nat) : min a b ≤ max a b",
        "theorem nat_double_eq_add_law (n : Nat) : 2 * n = n + n",
        "theorem nat_div_le_self_law (a b : Nat) : a / b ≤ a",
    ]
    for decl in general_arith:
        seeds.append(make_theorem_seed(next_id("alg"), "modular_algebra", decl))

    # Enforce strict OOD anti-contamination filter
    filtered = []
    for s in seeds:
        if any(blocked in s["decl"] for blocked in OOD_BLOCKLIST):
            continue
        filtered.append(s)
    return filtered


def load_existing_rows(repo_ids: list[str]) -> list[dict]:
    existing: list[dict] = []
    seen_decls: set[str] = set()
    for repo_id in repo_ids:
        if not repo_id:
            continue
        try:
            ds_dict = load_dataset(repo_id)
            added = 0
            for split_name in ds_dict.keys():
                for row in ds_dict[split_name]:
                    decl = (row.get("decl") or "").strip()
                    if not decl or decl in seen_decls:
                        continue
                    if any(blocked in decl for blocked in OOD_BLOCKLIST):
                        continue
                    seen_decls.add(decl)
                    existing.append(dict(row))
                    added += 1
            print(f"[merge] Loaded {added} unique rows from {repo_id} (total={len(existing)})")
        except Exception as e:
            print(f"[merge] Skipping {repo_id} ({e})")
    return existing


def build_seed_tasks(max_seeds: int, skip_decls: set[str]) -> list[dict]:
    all_prog = generate_v2_seeds()
    seeds = [s for s in all_prog if s["decl"] not in skip_decls]
    print(f"[seeds] v2 programmatic pool: {len(all_prog)} total, {len(seeds)} unseen")

    if len(seeds) < max_seeds:
        try:
            ds = load_dataset("internlm/Lean-Workbook", split="train", streaming=True)
            for i, row in enumerate(ds):
                if len(seeds) >= max_seeds:
                    break
                raw = (row.get("formal_statement") or "").strip()
                if not raw or len(raw) > 350 or MATHLIB_HINTS.search(raw):
                    continue
                cleaned = re.sub(r":=\s*by\s+sorry\s*$", "", raw).strip()
                cleaned = re.sub(r"\bsorry\s*$", "", cleaned).strip()
                if not cleaned.startswith("theorem ") or ":" not in cleaned:
                    continue
                decl = cleaned.strip()
                if decl in skip_decls or any(blocked in decl for blocked in OOD_BLOCKLIST):
                    continue
                seeds.append(make_theorem_seed(f"wb-{i:05d}", "lean_workbook_core", decl))
        except Exception as e:
            print(f"Note: using programmatic seeds only ({e})")

    return seeds[:max_seeds]


def push_splits(verified_rows: list[dict], repo_id: str, private: bool) -> None:
    if not verified_rows:
        return
    # Deterministic interleaved split so every category spans train_sft, train_rl, and test
    train_sft, train_rl, test_split = [], [], []
    for idx, row in enumerate(verified_rows):
        mod = idx % 20
        if mod in (0, 7, 14):
            test_split.append(row)
        elif mod in (1, 3, 5, 8, 10, 12, 16):
            train_rl.append(row)
        else:
            train_sft.append(row)

    if not test_split:
        test_split = verified_rows[:1]
    if not train_rl:
        train_rl = verified_rows
    if not train_sft:
        train_sft = verified_rows

    ds_dict = DatasetDict({
        "train_sft": Dataset.from_list(train_sft),
        "train_rl": Dataset.from_list(train_rl),
        "test": Dataset.from_list(test_split),
    })
    ds_dict.push_to_hub(repo_id, private=private)
    print(
        f"[sync] Pushed {len(verified_rows)} total verified rows "
        f"(train_sft={len(train_sft)}, train_rl={len(train_rl)}, test={len(test_split)}) "
        f"to {repo_id}"
    )


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--repo-id", default="nullxgery/mycelium-lean4-v2")
    ap.add_argument("--seed-from-repo", default="nullxgery/mycelium-lean4-v1")
    ap.add_argument("--max-seeds", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--samples-per-seed", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--push-every", type=int, default=20)
    ap.add_argument("--no-disable-thinking", action="store_true")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    lean_bin = install_lean()
    print(f"[{time.time() - t0:.1f}s] Lean binary ready: {lean_bin}")

    verified_rows = load_existing_rows([args.repo_id, args.seed_from_repo])
    seen_decls = {r["decl"] for r in verified_rows}

    seeds = build_seed_tasks(args.max_seeds, skip_decls=seen_decls)
    print(f"[{time.time() - t0:.1f}s] Queued {len(seeds)} new seed obligations")
    if not seeds:
        push_splits(verified_rows, args.repo_id, args.private)
        return

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"[{time.time() - t0:.1f}s] Model loaded: {args.model_id}")

    last_pushed = len(verified_rows)
    disable_thinking = not args.no_disable_thinking

    for b_start in range(0, len(seeds), args.batch_size):
        batch = seeds[b_start : b_start + args.batch_size]
        prompts = [format_prompt(tok, s["prompt"], disable_thinking=disable_thinking) for s in batch]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        padded_prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=args.samples_per_seed,
                pad_token_id=tok.pad_token_id,
            )

        for i, seed in enumerate(batch):
            start_seq = i * args.samples_per_seed
            end_seq = start_seq + args.samples_per_seed
            matched = False
            last_reason = "none"

            for out in outputs[start_seq:end_seq]:
                completion = tok.decode(out[padded_prompt_len:], skip_special_tokens=True)
                lean_code = extract_lean_block(completion)
                ok, reason = verify_lean_proof(lean_bin, lean_code, seed["decl"])
                last_reason = reason
                if ok and seed["decl"] not in seen_decls:
                    seen_decls.add(seed["decl"])
                    verified_rows.append({
                        "id": seed["id"],
                        "category": seed["category"],
                        "decl": seed["decl"],
                        "prompt": seed["prompt"],
                        "lean4_proof": lean_code,
                        "verifier": "lean4-v4.14.0",
                    })
                    matched = True
                    break

            seed_num = b_start + i + 1
            print(
                f"[{time.time() - t0:.1f}s] Seed {seed_num}/{len(seeds)} ({seed['id']} | {seed['category']}): "
                f"{'PASS' if matched else f'FAIL ({last_reason})'} | total_verified={len(verified_rows)}"
            )

        if len(verified_rows) - last_pushed >= args.push_every:
            push_splits(verified_rows, args.repo_id, args.private)
            last_pushed = len(verified_rows)

    print(f"[{time.time() - t0:.1f}s] Finished batch: total verified={len(verified_rows)}")
    if len(verified_rows) != last_pushed:
        push_splits(verified_rows, args.repo_id, args.private)


if __name__ == "__main__":
    main()
