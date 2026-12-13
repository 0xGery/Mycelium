# Mycelium

**Machine-checked formal verification engine for Lean 4.**

Testing covers what you thought of; proofs cover everything. Give Mycelium a theorem, an unfinished proof file, or an entire Lean 4 repository: it decomposes proof obligations, resolves dependencies topologically, explores candidate strategies, and filters every attempt through the Lean 4 kernel (`leanprover/lean4:v4.14.0`). Nothing reaches you unless the machine checker accepts it.

> *"Nobody has to trust whoever, or whatever, wrote the code."*

---

## Architecture

* **Local Engine & CLI (`src/*.ts`, Bun + TypeScript):** Fast parallel Lean 4 kernel verification (`Bun.spawn`), `#eval` counterexample refutation (`refute`), open-subgoal inspection (`next`), goal-state sub-lemma lifting (`split`), dependency-ordered repo-wide `sorry` resolution (`repo`), and an L4 JSON HTTP server (`serve`).
* **Remote RLVR Prover & Training (`scripts/*.py`, Hugging Face Jobs H200):** Executes neural proof generation (`nullxgery/mycelium-lean4-grpo-v3`), dataset synthesis (`build_lean4_v3.py`), and online GRPO training (`train_lean4_grpo.py`) on cloud GPUs without local Python/PyTorch dependencies.

### Three Outcomes
Every verification run terminates in one of three explicit states:
* **`Proved`:** Compiles cleanly under Lean 4 (`v4.14.0`) with zero unproven assumptions and intact signatures.
* **`False`:** Concrete counterexample demonstrating why the statement does not hold.
* **`Stuck`:** Furthest verified partial proof alongside the remaining open subgoal state.

### Hard Invariants
* **Immutable theorem statements:** Signatures and prefix definitions are verified verbatim; Mycelium never weakens a specification to make a proof pass.
* **Zero escape hatches:** Any candidate containing `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, or `extern` is automatically rejected.
* **Isolated verification:** Proof checking runs in isolated temporary workspaces with strict timeouts.

---

## Quickstart (Bun CLI & L4 HTTP Server)

```zsh
bun install
bun run typecheck
bun run build

# 1. Verify an existing proof against hard invariants
./bin/mycelium check results/verified/tree_mirror_verified.lean --theorem nodeCount_mirror

# 2. Catch false propositions via Lean 4 #eval counterexamples (<1s)
./bin/mycelium refute examples/buggy_clamp.lean --theorem buggyClamp_lt_10

# 3. Inspect remaining open subgoals and lifted helper signatures (<1s)
./bin/mycelium next examples/repo_demo/Chain.lean --theorem appendCustom_nil

# 4. Lift open goals into type-checked helper theorem signatures
./bin/mycelium split examples/tree_mirror.lean --theorem nodeCount_mirror

# 5. Prove a single theorem via Hugging Face Jobs (H200) with Plan -> Split -> Explore -> Assemble
./bin/mycelium prove examples/tree_mirror.lean --theorem nodeCount_mirror --out results/verified/tree_mirror_verified.lean

# 6. Plan or prove all `sorry` obligations across a multi-file Lean 4 repository
./bin/mycelium repo examples/repo_demo --dry-run
./bin/mycelium repo examples/repo_demo --write

# 7. Start the L4 JSON HTTP server (/check, /refute, /split, /next, /prove, /repo)
./bin/mycelium serve --port 8420
```

---

## Shipped Artifacts & Benchmarks (`v1`–`v3`)

### Hugging Face Hub Releases

| Artifact | Repository | Description |
| :--- | :--- | :--- |
| **Dataset v1** | [`nullxgery/mycelium-lean4-v1`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v1) | `142` compiler-verified Lean 4 obligations (`72` SFT / `49` RL / `21` test) |
| **Dataset v2** | [`nullxgery/mycelium-lean4-v2`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v2) | `195` compiler-verified Lean 4 obligations (`96` SFT / `69` RL / `30` test) |
| **Dataset v3** | [`nullxgery/mycelium-lean4-v3`](https://huggingface.co/datasets/nullxgery/mycelium-lean4-v3) | Multi-step curriculum adding `structure` + `omega`, nested ADT, `generalizing` induction, and helper-lemma chains |
| **Stage 1 SFT v3** | [`nullxgery/mycelium-lean4-sft-v3`](https://huggingface.co/nullxgery/mycelium-lean4-sft-v3) | Cold-start LoRA SFT adapter on `Qwen/Qwen2.5-Coder-7B-Instruct` (`v3`) |
| **Stage 2 GRPO v3** | [`nullxgery/mycelium-lean4-grpo-v3`](https://huggingface.co/nullxgery/mycelium-lean4-grpo-v3) | Online GRPO adapter (`G=8`, shaped Lean 4 compiler rewards, `v3`) |

### Out-of-Distribution Evaluation (`mycelium-lean4-ood-24`)

| Model / Stage | Curriculum | OOD Pass@1 (24) | OOD Repair@3 (24) |
| :--- | :--- | :---: | :---: |
| Base (`Qwen/Qwen2.5-Coder-7B-Instruct`) | Zero-shot | `0.00%` (`0/24`) | `12.50%` (`3/24`) |
| Stage 1 SFT v1 (`nullxgery/mycelium-lean4-sft`) | `v1` (`72` SFT) | `4.17%` (`1/24`) | `4.17%` (`1/24`) |
| Stage 2 GRPO v1 (`nullxgery/mycelium-lean4-grpo`) | `v1` (`49` RL, `G=8`) | `29.17%` (`7/24`) | `41.67%` (`10/24`) |
| Stage 1 SFT v2 (`nullxgery/mycelium-lean4-sft-v2`) | `v2` (`96` SFT) | `12.50%` (`3/24`) | `16.67%` (`4/24`) |
| Stage 2 GRPO v2 (`nullxgery/mycelium-lean4-grpo-v2`) | `v2` (`69` RL, `G=8`) | `58.33%` (`14/24`) | `58.33%` (`14/24`) |
| Stage 1 SFT v3 (`nullxgery/mycelium-lean4-sft-v3`) | `v3` (multi-step SFT) | `25.00%` (`6/24`) | `87.50%` (`21/24`) |
| **Stage 2 GRPO v3 (`nullxgery/mycelium-lean4-grpo-v3`)** | **`v3` (multi-step RL, `G=8`)** | **`58.33%` (`14/24`)** | **`87.50%` (`21/24`)** |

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
│   └── eval_mycelium_ood.py    # 24-task OOD evaluation harness
├── examples/                   # Sample Lean 4 obligations & multi-file repo demo
└── results/                    # Archived OOD evaluation traces and verified proofs
```
