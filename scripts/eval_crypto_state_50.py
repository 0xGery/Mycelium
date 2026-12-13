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
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_mycelium_ood import evaluate_arm_ood, install_lean, make_code_spec_task, make_theorem_task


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
