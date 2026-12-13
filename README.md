# Mycelium

**Machine-checked formal verification engine for Lean 4.**

Testing covers what you thought of; proofs cover everything. Give Mycelium a theorem, an unfinished proof file, or an entire Lean 4 repository: it decomposes proof obligations, resolves dependencies topologically, explores candidate strategies, and filters every attempt through the Lean 4 kernel (`leanprover/lean4:v4.14.0`). Nothing reaches you unless the machine checker accepts it.

> *"Nobody has to trust whoever, or whatever, wrote the code."*

---

## Capabilities

* **Kernel-Gated Verification (`check`):** Compiles Lean 4 (`v4.14.0`) in isolated temporary directories while enforcing verbatim theorem signatures and prefix definitions.
* **Fast Counterexample Refutation (`refute`):** Tests boundary and domain inputs via Lean 4 `#eval` (`<1s`) to catch false propositions before spending proof search budget.
* **Subgoal Inspection & Helper Lifting (`next`, `split`):** Extracts open goal states (`⊢`) and lifts valid local context into type-checked `private theorem` helper signatures.
* **Iterative Proof Search & Repair (`prove`):** Runs bounded rounds (`Plan -> Split -> Explore -> Assemble`) using `nullxgery/mycelium-lean4-grpo-v3`, automatic tactic closers (`omega`, `simp_all`, `ac_rfl`), and compiler-diagnostic repair.
* **Dependency-Ordered Repo Solver (`repo`):** Scans multi-file Lean 4 directories, builds a topological DAG across imports and symbol references, proves upstream `sorry` theorems first, and skips downstream theorems if an upstream dependency fails or falsifies.
* **L4 JSON HTTP Server (`serve`):** Exposes `/health`, `/check`, `/refute`, `/split`, `/next`, `/prove`, and `/repo` on a local Bun server.

### Three Explicit Outcomes
Every verification run terminates in one of three states:
* **`Proved`:** Compiles cleanly under Lean 4 (`v4.14.0`) with zero unproven assumptions and intact signatures.
* **`False`:** Concrete counterexample demonstrating why the proposition does not hold.
* **`Stuck`:** Furthest verified partial proof alongside the remaining open subgoal state and compiler diagnostics.

### Hard Invariants
* **Immutable specifications:** Theorem signatures and prefix definitions are verified verbatim; Mycelium never weakens a specification to make a proof pass.
* **Zero escape hatches:** Any candidate containing `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, or `extern` is automatically rejected.
* **Sandboxed execution:** Every candidate compiles in an isolated temporary workspace with strict per-check timeouts.

---

## Live Demo Walkthrough (`examples/repo_demo`)

Given two interdependent files (`Chain.lean` defining `appendCustom` with `appendCustom_nil` and `appendCustom_assoc`, and `Derived.lean` importing `Chain` for `appendCustom_nil_twice`):

### 1. Inspect Remaining Open Subgoal & Lift Helper (`mycelium next`)

```zsh
./bin/mycelium next examples/repo_demo/Chain.lean --theorem appendCustom_nil
```

```text
→ next       appendCustom_nil  [unsolved_goals] (1 open subgoal(s))

case cons
α : Type u_1
x : α
xs : List α
ih : appendCustom xs [] = xs
⊢ appendCustom (x :: xs) [] = x :: xs

→ lifted subgoal signatures:
  + private theorem mycelium_subgoal_1 (x : α) (xs : List α) : appendCustom (x :: xs) [] = x :: xs
```

### 2. Plan Cross-File Dependencies (`mycelium repo --dry-run`)

```zsh
./bin/mycelium repo examples/repo_demo --dry-run
```

```text
→ repo plan  3 obligation(s) across 2 file(s)
1. Chain.lean::appendCustom_nil
2. Chain.lean::appendCustom_assoc
3. Derived.lean::appendCustom_nil_twice  [after: Chain.lean::appendCustom_nil, Chain.lean::appendCustom_assoc]
```

### 3. Prove & Kernel-Verify on GPU (`mycelium prove`)

```zsh
./bin/mycelium prove examples/repo_demo/Chain.lean \
  --theorem appendCustom_nil \
  --backend hf-job \
  --flavor l4x1 \
  --budget 1 \
  --candidates 1
```

```text
→ planning   target `appendCustom_nil` in Chain.lean
→ exploring  1 candidates/round · budget=1 · backend=hf-job:l4x1 · model=nullxgery/mycelium-lean4-grpo-v3
  [hf-job] ✓ Job started
  [hf-job] id: 6b1edd58cc12545d6566e2fc
→ checking   lean 4.14.0 · 0 sorry · 0 axioms · 0 native_decide
✓ Proved     appendCustom_nil  (247.22s, 1 checked)

def appendCustom : List α → List α → List α
  | [], ys => ys
  | x :: xs, ys => x :: appendCustom xs ys

theorem appendCustom_nil (xs : List α) : appendCustom xs [] = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [appendCustom, ih]
```

---

## Detailed Results & Shipped Artifacts (`v1`–`v3`)

### Out-of-Distribution Benchmark (`mycelium-lean4-ood-24`)

Evaluated across **24 unseen Lean 4 obligations** spanning arithmetic inequalities, `BitVec` invariants, `structure` state transitions, recursive inductive ADTs, and multi-lemma compositions (`leanprover/lean4:v4.14.0`, `max_rounds=3`, `candidates_per_round=4`):

| Model / Stage | Curriculum & Training | OOD Pass@1 (24) | OOD Repair@3 (24) | Gain vs Base (Repair@3) |
| :--- | :--- | :---: | :---: | :---: |
| Base (`Qwen/Qwen2.5-Coder-7B-Instruct`) | Zero-shot baseline | `0.00%` (`0/24`) | `12.50%` (`3/24`) | — |
| Stage 1 SFT v1 (`nullxgery/mycelium-lean4-sft`) | `v1` (`72` SFT examples) | `4.17%` (`1/24`) | `4.17%` (`1/24`) | `-8.33 pp` |
| Stage 2 GRPO v1 (`nullxgery/mycelium-lean4-grpo`) | `v1` (`49` RL prompts, `G=8`) | `29.17%` (`7/24`) | `41.67%` (`10/24`) | `+29.17 pp` |
| Stage 1 SFT v2 (`nullxgery/mycelium-lean4-sft-v2`) | `v2` (`96` SFT examples) | `12.50%` (`3/24`) | `16.67%` (`4/24`) | `+4.17 pp` |
| Stage 2 GRPO v2 (`nullxgery/mycelium-lean4-grpo-v2`) | `v2` (`69` RL prompts, `G=8`) | `58.33%` (`14/24`) | `58.33%` (`14/24`) | `+45.83 pp` |
| Stage 1 SFT v3 (`nullxgery/mycelium-lean4-sft-v3`) | `v3` (multi-step SFT) | `25.00%` (`6/24`) | `87.50%` (`21/24`) | `+75.00 pp` |
| **Stage 2 GRPO v3 (`nullxgery/mycelium-lean4-grpo-v3`)** | **`v3` (multi-step RL, `G=8`)** | **`58.33%` (`14/24`)** | **`87.50%` (`21/24`)** | **`+75.00 pp`** |

### Key Empirical Findings
* **RLVR drives first-attempt generalization:** Online GRPO with binary + shaped compiler rewards lifts Pass@1 from `0.00%` (base) and `25.00%` (`SFT-v3`) to `58.33%` (`GRPO-v3`).
* **Sub-lemma decomposition + tactic repair unlocks multi-step proofs:** Combining goal-state `private theorem` lifting with automated `omega`/`simp_all` closers and compiler-diagnostic repair lifts `GRPO-v3` from `58.33%` Pass@1 to `87.50%` (`21/24`) Repair@3.

### Hugging Face Hub Releases

| Artifact | Repository | Description |
| :--- | :--- | :--- |
| **Dataset v1** | [`nullxgery/mycelium-lean4-v1`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v1) | `142` compiler-verified Lean 4 obligations (`72` SFT / `49` RL / `21` test) |
| **Dataset v2** | [`nullxgery/mycelium-lean4-v2`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v2) | `195` compiler-verified Lean 4 obligations (`96` SFT / `69` RL / `30` test) |
| **Dataset v3** | [`nullxgery/mycelium-lean4-v3`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v3) | Multi-step curriculum (`structure` + `omega`, nested ADTs, `generalizing` induction, helper chains) |
| **Stage 1 SFT v3** | [`nullxgery/mycelium-lean4-sft-v3`](https://huggingface.co/nullxgery/mycelium-lean4-sft-v3) | Cold-start LoRA SFT adapter on `Qwen/Qwen2.5-Coder-7B-Instruct` |
| **Stage 2 GRPO v3** | [`nullxgery/mycelium-lean4-grpo-v3`](https://huggingface.co/nullxgery/mycelium-lean4-grpo-v3) | Online GRPO adapter (`G=8`, Lean 4 compiler rewards) + archived OOD evaluation traces |

---

## Limitations

* **Core Lean 4 only (no Mathlib):** Verification runs against standalone Lean `v4.14.0` without Mathlib or external Lake package resolution. Proofs must use core Lean 4 definitions and tactics (`omega`, `simp`, `induction`, `cases`, `rw`, `split`, `ac_rfl`, `decide`).
* **Remote GPU cold-start & credit cost:** Running `prove` or `repo` via `--backend hf-job` spins up a cloud container and downloads Lean 4 + model weights per job (`~1–4` minutes per theorem on `l4x1`), consuming Hugging Face Jobs credits.
* **Static dependency heuristics in `repo`:** Cross-file and intra-file topological ordering infers edges from `import` statements and identifier regex matches rather than full Lean environment elaboration graphs, and does not yet execute multi-file `lake build` module imports directly during isolated single-file checks.
* **No local-first runtime flag yet:** Neural proof generation currently supports `--backend hf-job` or an OpenAI-compatible HTTP endpoint (`--backend hf-endpoint` / `MYCELIUM_ENDPOINT_URL`) rather than a dedicated local Apple Silicon (`mlx-lm` / `llama.cpp`) CLI flag.
* **Bounded search horizon:** Deep nonlinear algebraic identities or multi-lemma induction chains requiring custom generalizations beyond `budget=3` rounds still terminate as `Stuck` with open subgoals.

---

## Quickstart & CLI Reference

```zsh
bun install
bun run typecheck
bun run build

# Verify a completed Lean 4 proof against hard invariants (<1s)
./bin/mycelium check results/verified/tree_mirror_verified.lean --theorem nodeCount_mirror

# Refute false statements via Lean 4 #eval counterexamples (<1s)
./bin/mycelium refute examples/buggy_clamp.lean --theorem buggyClamp_lt_10

# Inspect open subgoals and lifted helper signatures (<1s)
./bin/mycelium next examples/repo_demo/Chain.lean --theorem appendCustom_nil

# Lift open goals into standalone helper signatures (<1s)
./bin/mycelium split examples/tree_mirror.lean --theorem nodeCount_mirror

# Prove a single theorem via Hugging Face Jobs
./bin/mycelium prove examples/tree_mirror.lean --theorem nodeCount_mirror --flavor l4x1 --out results/verified/tree_mirror_verified.lean

# Plan or prove all `sorry` obligations across a directory
./bin/mycelium repo examples/repo_demo --dry-run
./bin/mycelium repo examples/repo_demo --flavor l4x1 --write

# Start the local Bun HTTP server
./bin/mycelium serve --port 8420
```

---

## Repository Structure

```text
├── src/
│   ├── cli.ts                  # `mycelium check | refute | split | next | prove | repo | serve`
│   ├── checker.ts              # Lean 4 sandbox runner, signature lock, forbidden-token gate
│   ├── refuter.ts              # Lean 4 `#eval` boundary & domain counterexample search
│   ├── prover.ts               # Plan -> Split -> Explore -> Assemble + HF Jobs GPU dispatch
│   ├── repo.ts                 # Dependency-ordered multi-file `sorry` solver & `next` inspector
│   └── server.ts               # Bun.serve() L4 HTTP API
├── scripts/
│   ├── build_lean4_dataset.py  # v1/v2 dataset synthesis and verification
│   ├── build_lean4_v3.py       # v3 multi-step curriculum generator
│   ├── train_lean4_grpo.py     # Stage 1 SFT + Stage 2 Online GRPO training on H200
│   ├── eval_mycelium_ood.py    # 24-task OOD evaluation harness
│   └── eval_crypto_state_50.py # 50-task cryptographic & state-machine OOD benchmark
├── examples/                   # Sample Lean 4 obligations & multi-file repo demo
└── results/                    # Archived OOD evaluation traces and verified proofs
```
