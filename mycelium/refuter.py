from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from mycelium.checker import TheoremTarget


@dataclass
class RefuteResult:
    falsified: bool
    counterexample: str | None
    reason: str


_BINDER_GROUP = re.compile(r"\(([^()]+)\)")

_SAMPLE_DOMAINS: dict[str, tuple[str, str]] = {
    "Nat": (
        "List Nat",
        "[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 31, 32, 63, 64, 100, 255, 256, 1024, 65535]",
    ),
    "Int": (
        "List Int",
        "[-256, -64, -16, -2, -1, 0, 1, 2, 16, 64, 256]",
    ),
    "Bool": (
        "List Bool",
        "[false, true]",
    ),
    "String": (
        "List String",
        '["", "a", "0", "mycelium"]',
    ),
    "List Nat": (
        "List (List Nat)",
        "[[], [0], [1], [0, 0], [0, 1], [1, 2], [2, 1], [1, 2, 3]]",
    ),
    "List Bool": (
        "List (List Bool)",
        "[[], [false], [true], [false, true], [true, false], [true, true]]",
    ),
}


def _bitvec_domain(ty: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"BitVec\s+(\d+)", ty.strip())
    if not m:
        return None
    w = int(m.group(1))
    if w <= 0 or w > 512:
        return None
    max_val = (1 << w) - 1
    mid_val = 1 << (w - 1)
    vals = sorted({0, 1, 2, 3, 7, 15, 255, mid_val, max_val})
    items = ", ".join(f"BitVec.ofNat {w} {v}" for v in vals)
    return f"List (BitVec {w})", f"[{items}]"


def _parse_binders(binders_raw: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Returns (data_vars, prop_hypotheses). Raises ValueError on unsupported types."""
    data_vars: list[tuple[str, str]] = []
    hypotheses: list[str] = []

    for grp in _BINDER_GROUP.findall(binders_raw):
        if ":" not in grp:
            raise ValueError(f"Untyped binder `({grp})` cannot be auto-enumerated.")
        names_part, ty_part = grp.split(":", 1)
        ty = ty_part.strip()
        names = [n.strip() for n in names_part.split() if n.strip()]

        if ty in _SAMPLE_DOMAINS or _bitvec_domain(ty) is not None:
            for name in names:
                data_vars.append((name, ty))
        else:
            # Treat remaining parenthesized binders as propositional hypotheses (e.g., `h : a ≤ b`)
            hypotheses.append(ty)

    return data_vars, hypotheses


def refute_theorem(lean_bin: str, target: TheoremTarget, timeout_s: int = 10) -> RefuteResult:
    try:
        data_vars, hypotheses = _parse_binders(target.binders_raw)
    except ValueError as e:
        return RefuteResult(falsified=False, counterexample=None, reason=str(e))

    if not data_vars:
        return RefuteResult(
            falsified=False,
            counterexample=None,
            reason="No enumerable scalar/list/bitvec parameters for #eval refutation.",
        )

    # Cap Cartesian product size so #eval finishes in milliseconds
    if len(data_vars) > 3:
        data_vars = data_vars[:3]

    lines: list[str] = []
    if target.prefix_code:
        lines.append(target.prefix_code)
        lines.append("")

    lines.append("#eval show IO Unit from do")
    indent = "  "
    for name, ty in data_vars:
        dom = _SAMPLE_DOMAINS.get(ty) or _bitvec_domain(ty)
        assert dom is not None
        list_ty, list_expr = dom
        lines.append(f"{indent}let domain_{name} : {list_ty} := {list_expr}")

    for name, _ in data_vars:
        lines.append(f"{indent}for {name} in domain_{name} do")
        indent += "  "

    for hyp in hypotheses:
        lines.append(f"{indent}if decide ({hyp}) then")
        indent += "  "

    witness_fmt = ", ".join(f"{name} = {{{name}}}" for name, _ in data_vars)
    lines.append(f"{indent}if !(decide ({target.return_type})) then")
    lines.append(f'{indent}  IO.println s!"MYCELIUM_COUNTEREXAMPLE: {witness_fmt}"')
    lines.append(f'{indent}  throw (IO.userError "falsified")')
    lines.append('  IO.println "MYCELIUM_REFUTE_CLEAN"')

    probe_code = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="mycelium_refute_") as tmpdir:
        probe_path = Path(tmpdir) / "Refute.lean"
        probe_path.write_text(probe_code, encoding="utf-8")
        try:
            res = subprocess.run(
                [lean_bin, str(probe_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return RefuteResult(falsified=False, counterexample=None, reason="Refutation probe timed out.")

        out = "\n".join(p for p in (res.stdout, res.stderr) if p)
        for line in out.splitlines():
            if "MYCELIUM_COUNTEREXAMPLE:" in line:
                witness = line.split("MYCELIUM_COUNTEREXAMPLE:", 1)[1].strip()
                return RefuteResult(
                    falsified=True,
                    counterexample=witness,
                    reason="Concrete counterexample verified by Lean 4 #eval.",
                )

        if "MYCELIUM_REFUTE_CLEAN" in out:
            return RefuteResult(
                falsified=False,
                counterexample=None,
                reason="No counterexample found across boundary & edge test domains.",
            )

        return RefuteResult(
            falsified=False,
            counterexample=None,
            reason="Proposition is not auto-decidable for #eval refutation; proceeding to proof search.",
        )
