# Mycelium

**Machine-checked formal verification engine for Rust & Lean 4.**

Testing covers what you thought of; proofs cover everything. Give Mycelium a Rust cryptographic primitive, a standalone theorem, or an entire Lean 4 repository: it extracts formal Lean 4 specifications, audits constant-time discipline, resolves proof dependencies topologically, explores candidate strategies, and filters every attempt through the Lean 4 kernel (`leanprover/lean4:v4.14.0`). Nothing reaches you unless the machine checker accepts it.

> *"Nobody has to trust whoever, or whatever, wrote the code."*

---

## Capabilities

* **Rust-to-Lean 4 Extraction (`extract`):** Deterministically translates pure Rust structs, arithmetic/bitvector functions, and `/// @ensures` postconditions into type-checked Lean 4 specifications (`--mode nat` or `--mode bitvec`).
* **Constant-Time Side-Channel Checker (`ct`):** Performs taint analysis over secret inputs to catch secret-dependent branches (`CT001`), variable-time `/` or `%` (`CT002`), secret-indexed table lookups (`CT003`), and secret-bounded loops (`CT004`).
* **Kernel-Gated Verification (`check`):** Compiles Lean 4 (`v4.14.0`) in isolated temporary directories while enforcing verbatim theorem signatures and prefix definitions.
* **Fast Counterexample Refutation (`refute`):** Tests boundary and domain inputs via Lean 4 `#eval` (`<1s`) to catch false propositions before spending proof search budget.
* **Subgoal Inspection & Helper Lifting (`next`, `split`):** Extracts open goal states (`⊢`) and lifts valid local context into type-checked `private theorem` helper signatures.
* **Iterative Proof Search & Repair (`prove`):** Runs bounded rounds (`Plan -> Split -> Explore -> Assemble`) using `nullxgery/mycelium-lean4-grpo-v3` on Hugging Face Jobs (`--backend hf-job`) or a zero-cost local OpenAI-compatible server (`--backend local`, e.g., `mlx_lm.server`, `llama-server`, Ollama).
* **Dependency-Ordered Repo Solver (`repo`):** Scans multi-file Lean 4 directories, builds a topological DAG across imports and symbol references, proves upstream `sorry` theorems first, and skips downstream theorems if an upstream dependency fails or falsifies.
* **L4 JSON HTTP Server (`serve`):** Exposes `/health`, `/extract`, `/ct`, `/check`, `/refute`, `/split`, `/next`, `/prove`, and `/repo` on a local Bun server.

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

## Live Demo Walkthrough

### 1. Audit Constant-Time Discipline & Extract Lean 4 Specs from Rust (`mycelium ct` + `mycelium extract`)

```zsh
./bin/mycelium ct examples/crypto_ct.rs
./bin/mycelium extract examples/crypto_ct.rs --fn lock_escrow --mode nat
./bin/mycelium extract examples/crypto_ct.rs --fn xor_stream_mask --mode bitvec
```

```text
✓ Constant-Time  lock_escrow  (secrets: none · 0 violations)
✓ Constant-Time  add_mod_p65537  (secrets: none · 0 violations)
✓ Constant-Time  xor_stream_mask  (secrets: msg, key · 0 violations)
✗ CT Violation   leaky_key_reduce  (3 issue(s))
  [CT003] line 32: Secret-dependent memory indexing `[idx]` leaks cache-line timing.
  [CT001] line 33: Secret-dependent control flow branch on `secret`.
  [CT002] line 34: Hardware division/modulo (`/` or `%`) on secret-derived operand `slot, secret`.

→ extract    crypto_ct.rs  (1 struct(s), 1 fn(s), mode=bitvec, lean4=ok)

def xor_stream_mask (msg : BitVec 64) (key : BitVec 64) : BitVec 64 :=
  msg ^^^ key

theorem xor_stream_mask_spec (msg : BitVec 64) (key : BitVec 64) : (xor_stream_mask msg key) ^^^ key = msg := by
  sorry
```

### 2. Plan Cross-File Dependencies & Prove (`mycelium repo` + `mycelium prove`)

```zsh
./bin/mycelium repo examples/repo_demo --dry-run
./bin/mycelium prove examples/repo_demo/Chain.lean --theorem appendCustom_nil --backend hf-job --flavor l4x1 --budget 1 --candidates 1
```

```text
→ repo plan  3 obligation(s) across 2 file(s)
1. Chain.lean::appendCustom_nil
2. Chain.lean::appendCustom_assoc
3. Derived.lean::appendCustom_nil_twice  [after: Chain.lean::appendCustom_nil, Chain.lean::appendCustom_assoc]

→ checking   lean 4.14.0 · 0 sorry · 0 axioms · 0 native_decide
✓ Proved     appendCustom_nil  (247.22s, 1 checked)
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
* **Pure Rust subset in `extract`:** `mycelium extract` targets pure, allocation-free Rust functions and value structs; imperative `while`/`for` mutation, unsafe blocks, and trait generics require manual Lean modeling.
* **Static dependency heuristics in `repo`:** Cross-file and intra-file topological ordering infers edges from `import` statements and identifier regex matches rather than full Lean environment elaboration graphs.
* **Bounded search horizon:** Deep nonlinear algebraic identities or multi-lemma induction chains requiring custom generalizations beyond `budget=3` rounds still terminate as `Stuck` with open subgoals.

---

## Quickstart & CLI Reference

```zsh
bun install
bun run typecheck
bun run build

# Audit Rust functions for constant-time side-channel violations (<1s)
./bin/mycelium ct examples/crypto_ct.rs

# Extract Lean 4 definitions and @ensures theorem stubs from Rust (<1s)
./bin/mycelium extract examples/crypto_ct.rs --fn lock_escrow --mode nat
./bin/mycelium extract examples/crypto_ct.rs --fn xor_stream_mask --mode bitvec

# Verify, refute, or inspect subgoals on Lean 4 files (<1s)
./bin/mycelium check results/verified/tree_mirror_verified.lean --theorem nodeCount_mirror
./bin/mycelium refute examples/buggy_clamp.lean --theorem buggyClamp_lt_10
./bin/mycelium next examples/repo_demo/Chain.lean --theorem appendCustom_nil

# Prove via zero-cost local OpenAI-compatible server (mlx_lm.server / llama-server / ollama)
./bin/mycelium prove examples/tree_mirror.lean --theorem nodeCount_mirror --backend local --endpoint-url http://127.0.0.1:8080/v1

# Prove via Hugging Face Jobs
./bin/mycelium prove examples/tree_mirror.lean --theorem nodeCount_mirror --backend hf-job --flavor l4x1

# Plan or prove all `sorry` obligations across a directory
./bin/mycelium repo examples/repo_demo --dry-run
./bin/mycelium repo examples/repo_demo --backend local --write

# Start the local Bun HTTP server
./bin/mycelium serve --port 8420
```

---

## Repository Structure

```text
├── src/
│   ├── cli.ts                  # `mycelium check | refute | split | next | prove | repo | extract | ct | serve`
│   ├── checker.ts              # Lean 4 sandbox runner, signature lock, forbidden-token gate
│   ├── refuter.ts              # Lean 4 `#eval` boundary & domain counterexample search
│   ├── extract.ts              # Deterministic Rust-to-Lean 4 extractor & constant-time analyzer
│   ├── prover.ts               # Plan -> Split -> Explore -> Assemble + HF Jobs / Local dispatch
│   ├── repo.ts                 # Dependency-ordered multi-file `sorry` solver & `next` inspector
│   └── server.ts               # Bun.serve() L4 HTTP API
├── scripts/
│   ├── build_lean4_dataset.py  # v1/v2 dataset synthesis and verification
│   ├── build_lean4_v3.py       # v3 multi-step curriculum generator
│   ├── train_lean4_grpo.py     # Stage 1 SFT + Stage 2 Online GRPO training on H200
│   ├── eval_mycelium_ood.py    # 24-task OOD evaluation harness
│   └── eval_crypto_state_50.py # 50-task cryptographic & state-machine OOD benchmark
├── examples/                   # Sample Lean 4 obligations, repo demo, & Rust crypto/CT suite
└── results/                    # Archived OOD evaluation traces and verified proofs
```
