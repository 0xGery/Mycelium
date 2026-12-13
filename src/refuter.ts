import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { TheoremTarget } from "./checker";

export interface RefuteResult {
  falsified: boolean;
  counterexample: string | null;
  reason: string;
}

const SAMPLE_DOMAINS: Record<string, [string, string]> = {
  Nat: [
    "List Nat",
    "[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 31, 32, 63, 64, 100, 255, 256, 1024, 65535]",
  ],
  Int: ["List Int", "[-256, -64, -16, -2, -1, 0, 1, 2, 16, 64, 256]"],
  Bool: ["List Bool", "[false, true]"],
  String: ["List String", '["", "a", "0", "mycelium"]'],
  "List Nat": [
    "List (List Nat)",
    "[[], [0], [1], [0, 0], [0, 1], [1, 2], [2, 1], [1, 2, 3]]",
  ],
  "List Bool": [
    "List (List Bool)",
    "[[], [false], [true], [false, true], [true, false], [true, true]]",
  ],
};

function bitvecDomain(ty: string): [string, string] | null {
  const m = ty.trim().match(/^BitVec\s+(\d+)$/);
  if (!m) return null;
  const w = Number(m[1]);
  if (w <= 0 || w > 512) return null;

  const maxVal = (1n << BigInt(w)) - 1n;
  const midVal = 1n << BigInt(w - 1);
  const raw = [0n, 1n, 2n, 3n, 7n, 15n, 255n, midVal, maxVal].filter((v) => v <= maxVal);
  const unique = Array.from(new Set(raw)).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const items = unique.map((v) => `BitVec.ofNat ${w} ${v.toString()}`).join(", ");
  return [`List (BitVec ${w})`, `[${items}]`];
}

function parseBinders(bindersRaw: string): { dataVars: Array<[string, string]>; hypotheses: string[] } {
  const dataVars: Array<[string, string]> = [];
  const hypotheses: string[] = [];

  for (const m of bindersRaw.matchAll(/\(([^()]+)\)/g)) {
    const grp = m[1];
    const colonIdx = grp.indexOf(":");
    if (colonIdx === -1) {
      throw new Error(`Untyped binder \`(${grp})\` cannot be auto-enumerated.`);
    }
    const namesPart = grp.slice(0, colonIdx);
    const ty = grp.slice(colonIdx + 1).trim();
    const names = namesPart
      .split(/\s+/)
      .map((s) => s.trim())
      .filter(Boolean);

    if (SAMPLE_DOMAINS[ty] || bitvecDomain(ty)) {
      for (const name of names) {
        dataVars.push([name, ty]);
      }
    } else {
      hypotheses.push(ty);
    }
  }

  return { dataVars, hypotheses };
}

export async function refuteTheorem(
  leanBin: string,
  target: TheoremTarget,
  timeoutMs = 10_000,
): Promise<RefuteResult> {
  let parsed: { dataVars: Array<[string, string]>; hypotheses: string[] };
  try {
    parsed = parseBinders(target.bindersRaw);
  } catch (err) {
    return { falsified: false, counterexample: null, reason: (err as Error).message };
  }

  let { dataVars, hypotheses } = parsed;
  if (dataVars.length === 0) {
    return {
      falsified: false,
      counterexample: null,
      reason: "No enumerable scalar/list/bitvec parameters for #eval refutation.",
    };
  }

  if (dataVars.length > 3) {
    dataVars = dataVars.slice(0, 3);
  }

  const lines: string[] = [];
  if (target.prefixCode) {
    lines.push(target.prefixCode, "");
  }

  lines.push("#eval show IO Unit from do");
  let indent = "  ";
  for (const [name, ty] of dataVars) {
    const dom = SAMPLE_DOMAINS[ty] ?? bitvecDomain(ty)!;
    lines.push(`${indent}let domain_${name} : ${dom[0]} := ${dom[1]}`);
  }

  for (const [name] of dataVars) {
    lines.push(`${indent}for ${name} in domain_${name} do`);
    indent += "  ";
  }

  for (const hyp of hypotheses) {
    lines.push(`${indent}if decide (${hyp}) then`);
    indent += "  ";
  }

  const witnessFmt = dataVars.map(([name]) => `${name} = {${name}}`).join(", ");
  lines.push(`${indent}if !(decide (${target.returnType})) then`);
  lines.push(`${indent}  IO.println s!"MYCELIUM_COUNTEREXAMPLE: ${witnessFmt}"`);
  lines.push(`${indent}  throw (IO.userError "falsified")`);
  lines.push('  IO.println "MYCELIUM_REFUTE_CLEAN"');

  const dir = await mkdtemp(join(tmpdir(), "mycelium_refute_"));
  const probePath = join(dir, "Refute.lean");

  try {
    await writeFile(probePath, lines.join("\n") + "\n", "utf8");
    const proc = Bun.spawn([leanBin, probePath], {
      cwd: dir,
      stdout: "pipe",
      stderr: "pipe",
    });

    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      proc.kill();
    }, timeoutMs);

    const [, stdout, stderr] = await Promise.all([
      proc.exited,
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
    ]);
    clearTimeout(timer);

    if (timedOut) {
      return { falsified: false, counterexample: null, reason: "Refutation probe timed out." };
    }

    const out = [stdout, stderr].filter(Boolean).join("\n");
    for (const line of out.split("\n")) {
      if (line.includes("MYCELIUM_COUNTEREXAMPLE:")) {
        const witness = line.split("MYCELIUM_COUNTEREXAMPLE:")[1].trim();
        return {
          falsified: true,
          counterexample: witness,
          reason: "Concrete counterexample verified by Lean 4 #eval.",
        };
      }
    }

    if (out.includes("MYCELIUM_REFUTE_CLEAN")) {
      return {
        falsified: false,
        counterexample: null,
        reason: "No counterexample found across boundary & edge test domains.",
      };
    }

    return {
      falsified: false,
      counterexample: null,
      reason: "Proposition is not auto-decidable for #eval refutation; proceeding to proof search.",
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}
