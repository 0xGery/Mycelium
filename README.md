# Mycelium

Compiler-verified formal reasoning and code verification pipeline for **Lean 4 (`leanprover/lean4:v4.14.0`)**.

Mycelium pairs synthetic formal specification synthesis (`Qwen/Qwen4-35B-A3B`) and two-stage post-training (`Qwen/Qwen2.5-Coder-7B-Instruct` via LoRA SFT + Online GRPO) with deterministic Lean 4 typechecker verification—enforcing zero Mathlib dependencies, zero `sorry`/`axiom` escape hatches, and intact specification signatures.

## Artifacts on Hugging Face Hub

| Artifact | Repository | Description |
| :--- | :--- | :--- |
| Dataset v1 | `nullxgery/mycelium-lean4-v1` | `142` compiler-verified Lean 4 proofs (`72` SFT / `49` RL / `21` test) |
| Dataset v2 | `nullxgery/mycelium-lean4-v2` | `195` compiler-verified Lean 4 proofs (`96` SFT / `69` RL / `30` test) with inductive ADTs & `structure` invariants |
| SFT v1 | `nullxgery/mycelium-lean4-sft` | Stage 1 LoRA SFT adapter trained on `mycelium-lean4-v1` |
| GRPO v1 | `nullxgery/mycelium-lean4-grpo` | Stage 2 Online GRPO adapter trained on `mycelium-lean4-v1` |
| SFT v2 | `nullxgery/mycelium-lean4-sft-v2` | Stage 1 LoRA SFT adapter trained on `mycelium-lean4-v2` |
| GRPO v2 | `nullxgery/mycelium-lean4-grpo-v2` | Stage 2 Online GRPO adapter trained on `mycelium-lean4-v2` |

## Benchmark Results (`leanprover/lean4:v4.14.0`)

| Model / Stage | Curriculum | ID Test Pass@1 | OOD Pass@1 (24) | OOD Repair@3 (24) |
| :--- | :--- | :---: | :---: | :---: |
| Base (`Qwen/Qwen2.5-Coder-7B-Instruct`) | Zero-shot | `0.00%` (`0/21`) / `6.67%` (`2/30`) | `0.00%` (`0/24`) | `8.33%` (`2/24`) |
| Stage 1 SFT v1 (`nullxgery/mycelium-lean4-sft`) | `v1` (`72` SFT) | `80.95%` (`17/21`) | `4.17%` (`1/24`) | `4.17%` (`1/24`) |
| Stage 2 GRPO v1 (`nullxgery/mycelium-lean4-grpo`) | `v1` (`49` RL, `G=8`) | `100.00%` (`21/21`) | `29.17%` (`7/24`) | `41.67%` (`10/24`) |
| Stage 1 SFT v2 (`nullxgery/mycelium-lean4-sft-v2`) | `v2` (`96` SFT) | `63.33%` (`19/30`) | `12.50%` (`3/24`) | `16.67%` (`4/24`) |
| **Stage 2 GRPO v2 (`nullxgery/mycelium-lean4-grpo-v2`)** | **`v2` (`69` RL, `G=8`)** | **`90.00%` (`27/30`)** | **`58.33%` (`14/24`)** | **`58.33%` (`14/24`)** |

## Repository Layout

- `scripts/build_lean4_dataset.py` — Synthesizes core Lean 4 theorem and code-invariant obligations, filters candidates via `lean4:v4.14.0`, deduplicates against existing Hub splits, and enforces OOD anti-contamination blocklists.
- `scripts/train_lean4_grpo.py` — Runs 3-arm evaluation (Base, Stage 1 LoRA SFT, Stage 2 Online GRPO with `G=8` rollouts and shaped Lean 4 compiler rewards) and pushes adapters to Hugging Face Hub.
- `scripts/eval_mycelium_ood.py` — Evaluates Base, SFT, and GRPO adapters on 24 strictly unseen OOD Lean 4 obligations with single-shot `pass@1` and 3-round `stderr` error-feedback `repair@3`.
- `scripts/publish_hub_cards.py` — Publishes dataset and model cards to Hugging Face Hub.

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
