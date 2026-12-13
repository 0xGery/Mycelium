from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from mycelium.checker import ensure_lean_binary, parse_theorem_target, verify_lean_candidate
from mycelium.prover import SENTINEL_PREFIX, run_prove
from mycelium.refuter import refute_theorem


def cmd_check(args: argparse.Namespace) -> int:
    source = Path(args.file).read_text(encoding="utf-8")
    lean_bin = ensure_lean_binary()
    target = parse_theorem_target(source, args.theorem)
    res = verify_lean_candidate(
        lean_bin=lean_bin,
        code=source,
        expected_signature=target.signature,
        required_prefix=target.prefix_code,
    )
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    elif res.ok:
        print(f"✓ Proved     {target.name}  (0 sorry · 0 axioms · 0 native_decide)")
    else:
        print(f"✗ Rejected   {target.name}  [{res.status}]")
        print(res.diagnostics)
    return 0 if res.ok else 1


def cmd_refute(args: argparse.Namespace) -> int:
    source = Path(args.file).read_text(encoding="utf-8")
    lean_bin = ensure_lean_binary()
    target = parse_theorem_target(source, args.theorem)
    res = refute_theorem(lean_bin, target)
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    elif res.falsified:
        print(f"✗ False      {target.name}  counterexample: {res.counterexample}")
    else:
        print(f"? Unrefuted  {target.name}  ({res.reason})")
    return 2 if res.falsified else 0


def cmd_prove(args: argparse.Namespace) -> int:
    file_path = Path(args.file)
    source = file_path.read_text(encoding="utf-8")
    quiet = args.json or args.sentinel_json

    if not quiet:
        print(f"→ planning   target `{args.theorem}` in {file_path.name}")
        target_desc = f"hf-job:{args.flavor}" if args.backend == "hf-job" else args.backend
        print(f"→ exploring  {args.candidates} candidates/round · budget={args.budget} · backend={target_desc} · model={args.adapter_id}")

    outcome = run_prove(
        source_code=source,
        theorem_name=args.theorem,
        budget_rounds=args.budget,
        candidates_per_round=args.candidates,
        backend=args.backend,
        base_model_id=args.base_model_id,
        adapter_id=args.adapter_id,
        endpoint_url=args.endpoint_url,
        flavor=args.flavor,
        skip_refute=args.skip_refute,
        stream_logs=not quiet,
    )

    if args.sentinel_json:
        print(f"{SENTINEL_PREFIX}{json.dumps(asdict(outcome))}", flush=True)
    elif args.json:
        print(json.dumps(asdict(outcome), indent=2))
    elif outcome.outcome == "Proved":
        if outcome.helper_lemmas:
            print(f"→ decomposed {len(outcome.helper_lemmas)} verified helper lemma(s)")
        print("→ checking   lean 4.14.0 · 0 sorry · 0 axioms · 0 native_decide")
        print(f"✓ Proved     {outcome.theorem}  ({outcome.elapsed_s:.2f}s, {outcome.candidates_checked} checked)")
        if outcome.verified_code:
            if args.write:
                file_path.write_text(outcome.verified_code + "\n", encoding="utf-8")
                print(f"→ wrote      verified proof to {file_path}")
            elif args.out:
                Path(args.out).write_text(outcome.verified_code + "\n", encoding="utf-8")
                print(f"→ wrote      verified proof to {args.out}")
            else:
                print("\n" + outcome.verified_code)
    elif outcome.outcome == "False":
        print(f"✗ False      {outcome.theorem}  ({outcome.elapsed_s:.2f}s)")
        print(f"  counterexample: {outcome.counterexample}")
    else:
        print(f"? Stuck      {outcome.theorem}  ({outcome.elapsed_s:.2f}s, {outcome.candidates_checked} checked)")
        if outcome.helper_lemmas:
            print(f"  verified helper lemmas: {len(outcome.helper_lemmas)}")
        if outcome.open_goals:
            print("  open subgoals:")
            for g in outcome.open_goals:
                print(f"    {g}")
        print(f"  diagnostics:\n{outcome.diagnostics}")

    if outcome.outcome == "Proved":
        return 0
    if outcome.outcome == "False":
        return 2
    return 3


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mycelium",
        description="Mycelium: machine-checked formal verification engine for Lean 4",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Verify an existing Lean 4 proof against hard invariants")
    p_check.add_argument("file", help="Path to .lean file")
    p_check.add_argument("--theorem", required=True, help="Target theorem name")
    p_check.add_argument("--json", action="store_true", help="Emit JSON output")
    p_check.set_defaults(func=cmd_check)

    p_refute = sub.add_parser("refute", help="Search for a concrete counterexample via Lean 4 #eval")
    p_refute.add_argument("file", help="Path to .lean file")
    p_refute.add_argument("--theorem", required=True, help="Target theorem name")
    p_refute.add_argument("--json", action="store_true", help="Emit JSON output")
    p_refute.set_defaults(func=cmd_refute)

    p_prove = sub.add_parser("prove", help="Prove or refute a Lean 4 theorem via Hugging Face")
    p_prove.add_argument("file", help="Path to .lean file")
    p_prove.add_argument("--theorem", required=True, help="Target theorem name")
    p_prove.add_argument("--budget", type=int, default=3, help="Max explore/re-plan rounds (default: 3)")
    p_prove.add_argument("--candidates", type=int, default=4, help="Parallel candidates per round (default: 4)")
    p_prove.add_argument(
        "--backend",
        choices=["hf-job", "hf-endpoint", "local"],
        default="hf-job",
        help="Execution backend (default: hf-job on Hugging Face Jobs)",
    )
    p_prove.add_argument("--flavor", default="h200", help="HF Jobs hardware flavor (default: h200)")
    p_prove.add_argument("--base-model-id", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p_prove.add_argument("--adapter-id", default="nullxgery/mycelium-lean4-grpo-v2")
    p_prove.add_argument("--endpoint-url", default=None, help="HF Inference Endpoint or OpenAI-compatible URL")
    p_prove.add_argument("--skip-refute", action="store_true", help="Skip pre-flight #eval counterexample pass")
    p_prove.add_argument("--write", action="store_true", help="Overwrite input .lean file when Proved")
    p_prove.add_argument("--out", default=None, help="Write verified Lean 4 proof to output file")
    p_prove.add_argument("--json", action="store_true", help="Emit JSON output")
    p_prove.add_argument("--sentinel-json", action="store_true", help=argparse.SUPPRESS)
    p_prove.set_defaults(func=cmd_prove)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
