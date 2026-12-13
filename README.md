# Mycelium

**Machine-checked formal verification engine for Lean 4.**

Testing covers what you thought of; proofs cover everything. Give Mycelium a theorem or an unfinished proof file: it decomposes proof obligations, explores candidate strategies, and filters every attempt through the Lean 4 kernel. Nothing reaches you unless the machine checker accepts it.

> *"Nobody has to trust whoever, or whatever, wrote the code."*

---

## Core Architecture & Invariants

### How It Works (`Plan -> Explore -> Check -> Re-plan -> Deliver`)
1. **Plan:** Analyze the goal context and split complex obligations into helper lemmas.
2. **Explore:** Generate parallel candidate proof trajectories using RLVR-trained neural provers (`nullxgery/mycelium-lean4-grpo-v2`).
3. **Check:** Verify every candidate against the Lean 4 typechecker (`leanprover/lean4:v4.14.0`).
4. **Re-plan:** Feed exact compiler diagnostics (`stderr` goal states and tactic errors) back into subsequent repair rounds or branch into sub-lemmas.
5. **Deliver:** Re-check assembled proofs as a whole and emit clean, standalone Lean 4 code.

### Three Outcomes
Every verification run terminates in one of three explicit states:
* **`Proved`:** Compiles cleanly under Lean 4 with zero unproven assumptions and intact signatures.
* **`False`:** Concrete counterexample demonstrating why the statement does not hold.
* **`Stuck`:** Furthest verified partial proof alongside the remaining open subgoal state.

### Never Trust, Always Check
* **Immutable theorem statements:** Signatures and definitions are verified verbatim; Mycelium never weakens a specification to make a proof pass.
* **Zero escape hatches:** Any candidate containing `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, or `extern` is automatically rejected.
* **Isolated verification:** Proof checking runs in isolated temporary workspaces with strict execution timeouts and zero network access.

---

## Shipped Artifacts & Benchmarks (`v1`–`v2`)

### Hugging Face Hub Releases

| Artifact | Repository | Description |
| :--- | :--- | :--- |
| **Dataset v1** | [`nullxgery/mycelium-lean4-v1`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v1) | `142` compiler-verified Lean 4 obligations (`72` SFT / `49` RL / `21` test) |
| **Dataset v2** | [`nullxgery/mycelium-lean4-v2`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v2) | `195` compiler-verified Lean 4 obligations (`96` SFT / `69` RL / `30` test) with inductive ADTs and `structure` invariants |
| **Stage 1 SFT v1** | [`nullxgery/mycelium-lean4-sft`](https://huggingface.co/nullxgery/mycelium-lean4-sft) | Cold-start LoRA SFT adapter on `Qwen/Qwen2.5-Coder-7B-Instruct` (`v1`) |
| **Stage 2 GRPO v1** | [`nullxgery/mycelium-lean4-grpo`](https://huggingface.co/nullxgery/mycelium-lean4-grpo) | Online GRPO adapter trained with `lean4:v4.14.0` kernel rewards (`v1`) |
| **Stage 1 SFT v2** | [`nullxgery/mycelium-lean4-sft-v2`](https://huggingface.co/nullxgery/mycelium-lean4-sft-v2) | Cold-start LoRA SFT adapter on `Qwen/Qwen2.5-Coder-7B-Instruct` (`v2`) |
| **Stage 2 GRPO v2** | [`nullxgery/mycelium-lean4-grpo-v2`](https://huggingface.co/nullxgery/mycelium-lean4-grpo-v2) | Online GRPO adapter (`G=8`, shaped Lean 4 compiler rewards, `v2`) |

### In-Distribution & Out-of-Distribution Evaluation (`leanprover/lean4:v4.14.0`)

All evaluations run deterministically with greedy decoding (`do_sample=False`), zero Mathlib imports, zero forbidden tokens, and strict signature preservation. The OOD benchmark (`mycelium-lean4-ood-24`) consists of 24 strictly unseen obligations blocklisted during dataset synthesis.

| Model / Stage | Curriculum | ID Test Pass@1 | OOD Pass@1 (24) | OOD Repair@3 (24) |
| :--- | :--- | :---: | :---: | :---: |
| Base (`Qwen/Qwen2.5-Coder-7B-Instruct`) | Zero-shot | `0.00%` (`0/21`) / `6.67%` (`2/30`) | `0.00%` (`0/24`) | `8.33%` (`2/24`) |
| Stage 1 SFT v1 (`nullxgery/mycelium-lean4-sft`) | `v1` (`72` SFT) | `80.95%` (`17/21`) | `4.17%` (`1/24`) | `4.17%` (`1/24`) |
| Stage 2 GRPO v1 (`nullxgery/mycelium-lean4-grpo`) | `v1` (`49` RL, `G=8`) | `100.00%` (`21/21`) | `29.17%` (`7/24`) | `41.67%` (`10/24`) |
| Stage 1 SFT v2 (`nullxgery/mycelium-lean4-sft-v2`) | `v2` (`96` SFT) | `63.33%` (`19/30`) | `12.50%` (`3/24`) | `16.67%` (`4/24`) |
| **Stage 2 GRPO v2 (`nullxgery/mycelium-lean4-grpo-v2`)** | **`v2` (`69` RL, `G=8`)** | **`90.00%` (`27/30`)** | **`58.33%` (`14/24`)** | **`58.33%` (`14/24`)** |

#### Per-Category OOD Breakdown (`mycelium-lean4-ood-24`)

| OOD Category | Base (`7B-Coder`) | Stage 1 `SFT-v2` | Stage 2 `GRPO-v2` |
| :--- | :---: | :---: | :---: |
| `bitvec_ood` | `2/4` (`50.0%`) | `0/4` (`0.0%`) | **`4/4` (`100.0%`)** |
| `arith_ood` | `0/6` (`0.0%`) | `2/6` (`33.3%`) | **`5/6` (`83.3%`)** |
| `tree_induction` | `0/2` (`0.0%`) | `0/2` (`0.0%`) | **`1/2` (`50.0%`)** |
| `list_induction` | `0/5` (`0.0%`) | `1/5` (`20.0%`) | **`2/5` (`40.0%`)** |
| `protocol_invariant` | `0/6` (`0.0%`) | `1/6` (`16.7%`) | **`2/6` (`33.3%`)** |
| `expr_induction` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) |

---

## Four Levels of Control

* **L1 — Outcome:** Point at a repository, resolve every `sorry` / `Admitted`, and emit a verified patch.
* **L2 — Theorem:** Target a single theorem with a search budget and receive `Proved`, `False`, or `Stuck`.
* **L3 — Agents:** Steer the live proof-search tree—assign search/refute perks, prune dead branches, or redirect subgoals.
* **L4 — Primitives:** Composable verification primitives (`check`, `next`, `search`, `split`, `refute`, `formalize`) exposed via CLI and HTTP.

---

## Target Engineering Domains

* **Post-Quantum & Cryptographic Libraries:** Prove optimized modular arithmetic (`NTT`, Barrett/Montgomery reduction) matches reference specifications for all inputs, or surface the exact diverging input.
* **ZK Circuits & zkVMs:** Check witness constraints and Fiat–Shamir transcripts inline to catch underconstrained circuits early.
* **MPC, Custody & FHE:** Model protocol state machines and verify round invariants with zero remaining axioms.
* **Firmware & Kernels:** Verify parsers and state transitions with auditable, machine-checked proof patches.

---

## Roadmap

### Completed
* [x] **Compiler-Verified Synthetic Data Pipeline (`scripts/build_lean4_dataset.py`):** Automated synthesis and `lean4:v4.14.0` filtering across `BitVec` algebra, inductive ADTs, `List` induction, and protocol `structure` invariants (`v1`: 142 rows, `v2`: 195 rows).
* [x] **Two-Stage RLVR Training (`scripts/train_lean4_grpo.py`):** Cold-start LoRA SFT + Online GRPO (`G=8`) with shaped Lean 4 kernel rewards (`nullxgery/mycelium-lean4-grpo-v2`).
* [x] **Unseen OOD + Compiler Repair Benchmark (`scripts/eval_mycelium_ood.py`):** 24-task OOD evaluation lifting single-shot `pass@1` from `0.00%` (Base) and `12.50%` (`SFT-v2`) to `58.33%` (`GRPO-v2`).

### In Progress (Next Milestone)
* [ ] **`mycelium` CLI & Hugging Face Inference Runner (`L2` / `L4`):** `mycelium prove <file.lean> --theorem <name>` backed by `nullxgery/mycelium-lean4-grpo-v2` (Hugging Face Inference API or local/HF Jobs GPU) with `Proved` / `False` / `Stuck` classification and `native_decide` rejection.
* [ ] **Parallel Lemma Decomposition (`Plan -> Split -> Explore -> Assemble`):** Automatic sub-lemma extraction and parallel branch exploration for multi-step inductive and arithmetic proofs (`v3` curriculum).
* [ ] **Counterexample Refutation (`refute`):** Automated boundary and property-based falsification pass before exhausting proof search budgets.

### Planned
* [ ] **Deterministic Rust-to-Lean Extraction:** Integration with Charon + Aeneas and Hax for verifying production Rust cryptography and systems code.
* [ ] **Pre-Warmed Library Snapshots:** Cached Lean 4 environments for `Mathlib`, `CompPoly`, `ArkLib`, and `Clean`.
* [ ] **Cryptographic Counterexample Heuristics:** Specialized search for 256-bit prime fields and lattice parameter edge cases.
* [ ] **Constant-Time / Secret-Independence Verification:** Information-flow checks alongside functional correctness proofs.
* [ ] **Automatic Multi-Toolchain Pinning:** Seamless `elan` toolchain resolution across Lean 4 releases and Rocq (`Print Assumptions` / `coqchk`).

---

## Repository Structure

```text
scripts/
├── build_lean4_dataset.py   # Synthesizes and verifies Lean 4 obligations into HF Hub datasets
├── train_lean4_grpo.py      # Runs 3-arm Base vs SFT vs Online GRPO training and pushes adapters
├── eval_mycelium_ood.py     # Evaluates 24 unseen OOD obligations with pass@1 and repair@3
└── publish_hub_cards.py     # Publishes dataset and model documentation cards to HF Hub
```

## Reproducing on Hugging Face Jobs

```bash
# 1. Generate & verify compiler-checked dataset
hf jobs uv run --flavor h200 --secrets HF_TOKEN \
  --with "transformers>=5.26.0" --with tiktoken --with sentencepiece --with protobuf --with xgrammar \
  scripts/build_lean4_dataset.py --repo-id nullxgery/mycelium-lean4-v2 --private

# 2. Run Stage 1 LoRA SFT + Stage 2 Online GRPO
hf jobs uv run --flavor h200 --secrets HF_TOKEN \
  scripts/train_lean4_grpo.py --dataset-id nullxgery/mycelium-lean4-v2 \
    --sft-repo-id nullxgery/mycelium-lean4-sft-v2 --grpo-repo-id nullxgery/mycelium-lean4-grpo-v2 --private

# 3. Evaluate 24-task OOD generalization + 3-round compiler repair
hf jobs uv run --flavor h200 --secrets HF_TOKEN \
  scripts/eval_mycelium_ood.py \
    --sft-repo-id nullxgery/mycelium-lean4-sft-v2 --grpo-repo-id nullxgery/mycelium-lean4-grpo-v2
```
