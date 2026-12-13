import { existsSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";

export const FORBIDDEN_TOKENS = /\b(sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\b/;
export const EXTRA_AXIOM_DECL = /^\s*(?:private\s+|protected\s+)?(?:axiom|constant)\b/m;

export interface TheoremTarget {
  name: string;
  signature: string;
  prefixCode: string;
  fullBlock: string;
  bindersRaw: string;
  returnType: string;
}

export interface CheckResult {
  ok: boolean;
  status: "ok" | "unsolved_goals" | "forbidden_token" | "decl_modified" | "compile_error" | "timeout";
  diagnostics: string;
  openGoals: string[];
  leanCode: string;
}

export async function ensureLeanBinary(toolchain = "leanprover/lean4:v4.14.0"): Promise<string> {
  const envBin = process.env.MYCELIUM_LEAN_BIN;
  if (envBin && existsSync(envBin)) return envBin;

  const elanBin = join(homedir(), ".elan", "bin", "lean");
  if (existsSync(elanBin)) return elanBin;

  const whichLean = Bun.which("lean");
  if (whichLean) return whichLean;

  const res = await fetch("https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh");
  if (!res.ok) throw new Error(`Failed to download elan-init.sh: HTTP ${res.status}`);
  const installer = join(tmpdir(), "elan-init.sh");
  await writeFile(installer, await res.text(), "utf8");

  const proc = Bun.spawn(["sh", installer, "-y", "--default-toolchain", toolchain], {
    stdout: "inherit",
    stderr: "inherit",
  });
  const code = await proc.exited;
  if (code !== 0) throw new Error(`elan installer exited with code ${code}`);
  return elanBin;
}

export function extractLeanBlock(text: string): string {
  const m = text.match(/```(?:lean4?|)\s*\n([\s\S]*?)```/);
  return (m ? m[1] : text).trim();
}

function splitTopLevelColon(header: string): [string, string] {
  let depthParen = 0;
  let depthBrace = 0;
  let depthBrack = 0;

  for (let i = 0; i < header.length; i++) {
    const ch = header[i];
    if (ch === "(") depthParen++;
    else if (ch === ")") depthParen = Math.max(0, depthParen - 1);
    else if (ch === "{") depthBrace++;
    else if (ch === "}") depthBrace = Math.max(0, depthBrace - 1);
    else if (ch === "[") depthBrack++;
    else if (ch === "]") depthBrack = Math.max(0, depthBrack - 1);
    else if (ch === ":" && depthParen === 0 && depthBrace === 0 && depthBrack === 0) {
      return [header.slice(0, i).trim(), header.slice(i + 1).trim()];
    }
  }
  throw new Error(`Could not find top-level ':' separating binders from proposition in: ${header}`);
}

export function parseTheoremTarget(source: string, theoremName: string): TheoremTarget {
  const escaped = theoremName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`^(?<kw>(?:private\\s+|protected\\s+)?(?:theorem|lemma))\\s+${escaped}\\b`, "m");
  const m = pattern.exec(source);
  if (!m || m.index === undefined || !m.groups) {
    throw new Error(`Theorem \`${theoremName}\` not found in source file.`);
  }

  const start = m.index;
  const assignIdx = source.indexOf(":=", start);
  if (assignIdx === -1) {
    throw new Error(`Theorem \`${theoremName}\` is missing \`:= by\`.`);
  }

  const signature = source.slice(start, assignIdx).trim();
  const afterKw = signature.slice(m.groups.kw.length).trim();
  const afterName = afterKw.slice(theoremName.length).trim();
  const [bindersRaw, returnType] = splitTopLevelColon(afterName);

  return {
    name: theoremName,
    signature,
    prefixCode: source.slice(0, start).trimEnd(),
    fullBlock: source.slice(start).trim(),
    bindersRaw,
    returnType,
  };
}

export function parseOpenGoals(diag: string): string[] {
  if (!diag.includes("unsolved goals")) return [];
  const blocks = diag.split(/^.*error:\s*unsolved goals\s*$/m);
  if (blocks.length < 2) return [];
  const tail = blocks[blocks.length - 1].trim();
  const goals = tail
    .split(/\n\s*\n/)
    .map((g) => g.trim())
    .filter((g) => g.includes("⊢"));
  return goals.length > 0 ? goals : [tail.slice(0, 400)];
}

export async function verifyLeanCandidate(
  leanBin: string,
  code: string,
  expectedSignature = "",
  requiredPrefix = "",
  timeoutMs = 15_000,
): Promise<CheckResult> {
  if (!code || !code.trim()) {
    return {
      ok: false,
      status: "compile_error",
      diagnostics: "Empty Lean 4 proof candidate.",
      openGoals: [],
      leanCode: code,
    };
  }

  const forbiddenMatch = code.match(FORBIDDEN_TOKENS);
  if (forbiddenMatch) {
    return {
      ok: false,
      status: "forbidden_token",
      diagnostics: `Rejected escape hatch \`${forbiddenMatch[0]}\` (zero escape hatches allowed).`,
      openGoals: [],
      leanCode: code,
    };
  }

  if (EXTRA_AXIOM_DECL.test(code)) {
    return {
      ok: false,
      status: "forbidden_token",
      diagnostics: "Rejected top-level `axiom`/`constant` declaration.",
      openGoals: [],
      leanCode: code,
    };
  }

  if (expectedSignature && !code.includes(expectedSignature)) {
    return {
      ok: false,
      status: "decl_modified",
      diagnostics: `Immutable theorem signature altered or missing: \`${expectedSignature}\``,
      openGoals: [],
      leanCode: code,
    };
  }

  if (requiredPrefix && requiredPrefix.trim() && !code.includes(requiredPrefix.trim())) {
    return {
      ok: false,
      status: "decl_modified",
      diagnostics: "Context definitions/structures before the theorem were altered or omitted.",
      openGoals: [],
      leanCode: code,
    };
  }

  const dir = await mkdtemp(join(tmpdir(), "mycelium_check_"));
  const leanPath = join(dir, "Check.lean");

  try {
    await writeFile(leanPath, code, "utf8");
    const proc = Bun.spawn([leanBin, leanPath], {
      cwd: dir,
      stdout: "pipe",
      stderr: "pipe",
    });

    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      proc.kill();
    }, timeoutMs);

    const [exitCode, stdout, stderr] = await Promise.all([
      proc.exited,
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
    ]);
    clearTimeout(timer);

    if (timedOut) {
      return {
        ok: false,
        status: "timeout",
        diagnostics: `Lean 4 typechecker exceeded ${timeoutMs / 1000}s timeout.`,
        openGoals: [],
        leanCode: code,
      };
    }

    const combined = [stderr, stdout].filter((s) => s.trim().length > 0).join("\n").trim();
    if (exitCode === 0 && !FORBIDDEN_TOKENS.test(combined)) {
      return {
        ok: true,
        status: "ok",
        diagnostics: "",
        openGoals: [],
        leanCode: code,
      };
    }

    const openGoals = parseOpenGoals(combined);
    const lower = combined.toLowerCase();
    const isPureUnsolved =
      openGoals.length > 0 &&
      !lower.includes("unknown identifier") &&
      !lower.includes("type mismatch") &&
      !lower.includes("unknown tactic");

    return {
      ok: false,
      status: isPureUnsolved ? "unsolved_goals" : "compile_error",
      diagnostics: combined ? combined.slice(0, 1200) : "Unknown Lean 4 verification failure.",
      openGoals,
      leanCode: code,
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function tryTacticClosers(
  leanBin: string,
  leanCode: string,
  expectedSignature: string,
  requiredPrefix: string,
  diagnostics = "",
): Promise<CheckResult | null> {
  const rawLines = leanCode.trimEnd().split("\n");
  const lines = rawLines.filter((ln) => ln.trim().length > 0);
  if (lines.length === 0) return null;

  const candidates: string[] = [];

  if (diagnostics.includes("no goals to be solved") && rawLines.length > 1) {
    candidates.push(rawLines.slice(0, -1).join("\n"));
    if (rawLines.length > 2) {
      candidates.push(rawLines.slice(0, -2).join("\n"));
    }
  }

  const lastLine = lines[lines.length - 1];
  const indent = lastLine.slice(0, lastLine.length - lastLine.trimStart().length) || "  ";
  const base = leanCode.trimEnd();

  candidates.push(
    `${base}\n${indent}all_goals omega`,
    `${base}\n${indent}all_goals (simp_all [Nat.and_assoc, Nat.or_assoc, Nat.xor_assoc]; try omega)`,
    `${base}\n${indent}all_goals (split <;> simp_all <;> try omega)`,
    `${base}\n${indent}all_goals ac_rfl`,
    `${base}; omega`,
    `${base} <;> omega`,
  );

  const results = await Promise.all(
    candidates.map((candidate) => verifyLeanCandidate(leanBin, candidate, expectedSignature, requiredPrefix)),
  );
  return results.find((r) => r.ok) ?? null;
}
