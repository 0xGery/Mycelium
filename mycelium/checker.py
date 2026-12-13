from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FORBIDDEN_TOKENS = re.compile(
    r"\b(sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\b"
)
EXTRA_AXIOM_DECL = re.compile(r"^\s*(?:private\s+|protected\s+)?(?:axiom|constant)\b", re.MULTILINE)


@dataclass
class TheoremTarget:
    name: str
    signature: str
    prefix_code: str
    full_block: str
    binders_raw: str
    return_type: str


@dataclass
class CheckResult:
    ok: bool
    status: str  # "ok" | "unsolved_goals" | "forbidden_token" | "decl_modified" | "compile_error" | "timeout"
    diagnostics: str
    open_goals: list[str]
    lean_code: str


def ensure_lean_binary(toolchain: str = "leanprover/lean4:v4.14.0") -> str:
    env_bin = os.environ.get("MYCELIUM_LEAN_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin

    elan_bin = Path.home() / ".elan" / "bin" / "lean"
    if elan_bin.exists():
        return str(elan_bin)

    which_lean = shutil.which("lean")
    if which_lean:
        return which_lean

    url = "https://" + "raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
    installer = "/tmp/elan-init.sh"
    urllib.request.urlretrieve(url, installer)
    subprocess.run(["sh", installer, "-y", "--default-toolchain", toolchain], check=True)
    return str(elan_bin)


def extract_lean_block(text: str) -> str:
    m = re.search(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def _split_top_level_colon(header: str) -> tuple[str, str]:
    depth_paren = 0
    depth_brace = 0
    depth_brack = 0
    for idx, ch in enumerate(header):
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack = max(0, depth_brack - 1)
        elif ch == ":" and depth_paren == 0 and depth_brace == 0 and depth_brack == 0:
            return header[:idx].strip(), header[idx + 1 :].strip()
    raise ValueError(f"Could not find top-level ':' separating binders from proposition in: {header}")


def parse_theorem_target(source: str, theorem_name: str) -> TheoremTarget:
    pattern = re.compile(
        rf"(?m)^(?P<kw>(?:private\s+|protected\s+)?(?:theorem|lemma))\s+{re.escape(theorem_name)}\b"
    )
    m = pattern.search(source)
    if not m:
        raise ValueError(f"Theorem `{theorem_name}` not found in source file.")

    start = m.start()
    assign_idx = source.find(":=", start)
    if assign_idx == -1:
        raise ValueError(f"Theorem `{theorem_name}` is missing `:= by`.")

    signature = source[start:assign_idx].strip()
    after_kw = signature[len(m.group("kw")) :].strip()
    after_name = after_kw[len(theorem_name) :].strip()
    binders_raw, return_type = _split_top_level_colon(after_name)

    prefix_code = source[:start].rstrip()
    full_block = source[start:].strip()
    return TheoremTarget(
        name=theorem_name,
        signature=signature,
        prefix_code=prefix_code,
        full_block=full_block,
        binders_raw=binders_raw,
        return_type=return_type,
    )


def parse_open_goals(diag: str) -> list[str]:
    if "unsolved goals" not in diag:
        return []
    blocks = re.split(r"(?m)^.*error:\s*unsolved goals\s*$", diag)
    if len(blocks) < 2:
        return []
    tail = blocks[-1].strip()
    goals = [g.strip() for g in re.split(r"\n\s*\n", tail) if "⊢" in g]
    return goals if goals else [tail[:400]]


def verify_lean_candidate(
    lean_bin: str,
    code: str,
    expected_signature: str = "",
    required_prefix: str = "",
    timeout_s: int = 15,
) -> CheckResult:
    if not code or not code.strip():
        return CheckResult(
            ok=False,
            status="compile_error",
            diagnostics="Empty Lean 4 proof candidate.",
            open_goals=[],
            lean_code=code,
        )

    m_forb = FORBIDDEN_TOKENS.search(code)
    if m_forb:
        return CheckResult(
            ok=False,
            status="forbidden_token",
            diagnostics=f"Rejected escape hatch `{m_forb.group(0)}` (zero escape hatches allowed).",
            open_goals=[],
            lean_code=code,
        )

    if EXTRA_AXIOM_DECL.search(code):
        return CheckResult(
            ok=False,
            status="forbidden_token",
            diagnostics="Rejected top-level `axiom`/`constant` declaration.",
            open_goals=[],
            lean_code=code,
        )

    if expected_signature and expected_signature not in code:
        return CheckResult(
            ok=False,
            status="decl_modified",
            diagnostics=f"Immutable theorem signature altered or missing: `{expected_signature}`",
            open_goals=[],
            lean_code=code,
        )

    if required_prefix and required_prefix.strip() and required_prefix.strip() not in code:
        return CheckResult(
            ok=False,
            status="decl_modified",
            diagnostics="Context definitions/structures before the theorem were altered or omitted.",
            open_goals=[],
            lean_code=code,
        )

    with tempfile.TemporaryDirectory(prefix="mycelium_check_") as tmpdir:
        lean_path = Path(tmpdir) / "Check.lean"
        lean_path.write_text(code, encoding="utf-8")
        try:
            res = subprocess.run(
                [lean_bin, str(lean_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return CheckResult(
                ok=False,
                status="timeout",
                diagnostics=f"Lean 4 typechecker exceeded {timeout_s}s timeout.",
                open_goals=[],
                lean_code=code,
            )

        combined = "\n".join(part for part in (res.stderr, res.stdout) if part).strip()
        if res.returncode == 0 and not FORBIDDEN_TOKENS.search(combined):
            return CheckResult(
                ok=True,
                status="ok",
                diagnostics="",
                open_goals=[],
                lean_code=code,
            )

        open_goals = parse_open_goals(combined)
        status = (
            "unsolved_goals"
            if open_goals
            and "unknown identifier" not in combined.lower()
            and "type mismatch" not in combined.lower()
            and "unknown tactic" not in combined.lower()
            else "compile_error"
        )
        return CheckResult(
            ok=False,
            status=status,
            diagnostics=combined[:1200] if combined else "Unknown Lean 4 verification failure.",
            open_goals=open_goals,
            lean_code=code,
        )
