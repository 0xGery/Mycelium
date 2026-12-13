import { readdir, readFile, stat, writeFile } from "node:fs/promises";
import { basename, dirname, join, relative, resolve } from "node:path";
import {
  type CheckResult,
  ensureLeanBinary,
  parseTheoremTarget,
  verifyLeanCandidate,
} from "./checker";
import { type ProveOptions, liftOpenGoalToLemma, runProve } from "./prover";

export interface NextSubgoalResult {
  theorem: string;
  signature: string;
  status: CheckResult["status"];
  openGoals: string[];
  liftedSubgoals: string[];
  diagnostics: string;
}

export interface RepoObligation {
  id: string;
  filePath: string;
  relPath: string;
  moduleName: string;
  name: string;
  signature: string;
  startOffset: number;
  endOffset: number;
  dependsOn: string[];
}

export interface RepoObligationOutcome {
  id: string;
  relPath: string;
  name: string;
  dependsOn: string[];
  status: "Proved" | "False" | "Stuck" | "Skipped" | "Planned";
  elapsed_s: number;
  rounds_used: number;
  candidates_checked: number;
  counterexample?: string | null;
  open_goals?: string[] | null;
  blocked_by?: string[];
  diagnostics?: string;
}

export interface RepoRunResult {
  rootPath: string;
  filesScanned: number;
  totalObligations: number;
  proved: number;
  falsified: number;
  stuck: number;
  skipped: number;
  elapsed_s: number;
  items: RepoObligationOutcome[];
}

const IGNORED_DIRS = new Set([
  ".git",
  ".lake",
  "lake-packages",
  "node_modules",
  "bin",
  "build",
  "dist",
  "tmp",
  ".venv",
  ".uv",
]);

const TOP_LEVEL_DECL_RE =
  /^(?:private\s+|protected\s+)?(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|constant|namespace|section|end|variable|open|#eval|#check|#print)\b/gm;

function escapeRegExp(str: string): string {
  const specials = new Set(["\\", "^", String.fromCharCode(36), ".", "|", "?", "*", "+", "(", ")", "[", "]", "{", "}"]);
  return str
    .split("")
    .map((ch) => (specials.has(ch) ? "\\" + ch : ch))
    .join("");
}

function stripLineComments(code: string): string {
  return code
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("--");
      return idx === -1 ? line : line.slice(0, idx);
    })
    .join("\n");
}

export async function inspectNextSubgoal(sourceCode: string, theoremName: string): Promise<NextSubgoalResult> {
  const leanBin = await ensureLeanBinary();
  const target = parseTheoremTarget(sourceCode, theoremName);

  const afterStart = sourceCode.slice(sourceCode.indexOf(target.signature));
  const restAfterHeader = afterStart.slice(target.signature.length);
  TOP_LEVEL_DECL_RE.lastIndex = 0;
  const nextMatch = TOP_LEVEL_DECL_RE.exec(restAfterHeader);
  const isolatedBlock = nextMatch
    ? afterStart.slice(0, target.signature.length + nextMatch.index).trimEnd()
    : afterStart.trimEnd();

  const normalizedBlock = isolatedBlock
    .replace(/:=\s*sorry\b/g, ":= by\n  skip")
    .replace(/\bsorry\b/g, "skip");

  const probeSource = target.prefixCode.trim()
    ? target.prefixCode + "\n\n" + normalizedBlock + "\n"
    : normalizedBlock + "\n";

  const chk = await verifyLeanCandidate(leanBin, probeSource, target.signature, target.prefixCode);
  const lifted: string[] = [];
  for (let i = 0; i < chk.openGoals.length; i++) {
    const sig = await liftOpenGoalToLemma(leanBin, target.prefixCode, chk.openGoals[i], i + 1);
    if (sig) lifted.push(sig);
  }

  return {
    theorem: target.name,
    signature: target.signature,
    status: chk.status,
    openGoals: chk.openGoals,
    liftedSubgoals: lifted,
    diagnostics: chk.diagnostics,
  };
}

async function collectLeanFiles(rootPath: string): Promise<string[]> {
  const st = await stat(rootPath);
  if (st.isFile()) {
    return rootPath.endsWith(".lean") ? [resolve(rootPath)] : [];
  }

  const out: string[] = [];
  async function walk(dir: string) {
    const entries = await readdir(dir, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (entry.name.startsWith(".") || IGNORED_DIRS.has(entry.name)) continue;
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(full);
      } else if (entry.isFile() && entry.name.endsWith(".lean")) {
        out.push(resolve(full));
      }
    }
  }
  await walk(resolve(rootPath));
  return out;
}

interface ParsedDeclSpan {
  kind: string;
  name: string;
  startOffset: number;
  endOffset: number;
  text: string;
  hasSorry: boolean;
}

function scanDeclarations(source: string): ParsedDeclSpan[] {
  const matches: Array<{ kind: string; name: string; startOffset: number }> = [];
  const declRe =
    /^(?:private\s+|protected\s+)?(theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|constant|namespace|section|end|variable|open|#eval|#check|#print)(?:\s+([^\s:({[\n]+))?/gm;

  let m: RegExpExecArray | null;
  while ((m = declRe.exec(source)) !== null) {
    matches.push({
      kind: m[1],
      name: m[2] ?? "",
      startOffset: m.index,
    });
  }

  const spans: ParsedDeclSpan[] = [];
  for (let i = 0; i < matches.length; i++) {
    const cur = matches[i];
    const endOffset = i + 1 < matches.length ? matches[i + 1].startOffset : source.length;
    const text = source.slice(cur.startOffset, endOffset);
    const hasSorry = /\bsorry\b/.test(stripLineComments(text));
    spans.push({
      kind: cur.kind,
      name: cur.name,
      startOffset: cur.startOffset,
      endOffset,
      text,
      hasSorry,
    });
  }
  return spans;
}

function inferModuleName(rootDir: string, filePath: string): string {
  const rel = relative(rootDir, filePath).replace(/\.lean$/, "");
  return rel.split(/[\\/]/).filter(Boolean).join(".");
}

function parseImports(source: string): string[] {
  const imports: string[] = [];
  for (const line of stripLineComments(source).split("\n")) {
    const m = line.trim().match(/^import\s+([A-Za-z0-9_.]+)/);
    if (m) imports.push(m[1]);
  }
  return imports;
}

function buildDependencyOrder(obligations: RepoObligation[], fileImports: Map<string, string[]>): RepoObligation[] {
  const byId = new Map<string, RepoObligation>();
  const byName = new Map<string, RepoObligation[]>();
  const byModule = new Map<string, RepoObligation[]>();

  for (const ob of obligations) {
    byId.set(ob.id, ob);
    const nameList = byName.get(ob.name) ?? [];
    nameList.push(ob);
    byName.set(ob.name, nameList);

    const modList = byModule.get(ob.moduleName) ?? [];
    modList.push(ob);
    byModule.set(ob.moduleName, modList);
  }

  const inDegree = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  for (const ob of obligations) {
    inDegree.set(ob.id, 0);
    dependents.set(ob.id, []);
  }

  for (const ob of obligations) {
    const deps = new Set<string>();
    for (const imp of fileImports.get(ob.filePath) ?? []) {
      for (const upstream of byModule.get(imp) ?? []) {
        if (upstream.id !== ob.id) deps.add(upstream.id);
      }
    }

    const cleanText = stripLineComments(ob.signature);
    for (const [otherName, candidates] of byName.entries()) {
      if (otherName === ob.name) continue;
      const symRe = new RegExp("\\b" + escapeRegExp(otherName) + "\\b");
      if (symRe.test(cleanText)) {
        for (const upstream of candidates) {
          if (upstream.id !== ob.id) deps.add(upstream.id);
        }
      }
    }

    ob.dependsOn = Array.from(deps);
    inDegree.set(ob.id, ob.dependsOn.length);
    for (const depId of ob.dependsOn) {
      dependents.get(depId)!.push(ob.id);
    }
  }

  const sortObs = (a: RepoObligation, b: RepoObligation) =>
    a.relPath.localeCompare(b.relPath) || a.startOffset - b.startOffset;

  const ready: RepoObligation[] = obligations
    .filter((ob) => (inDegree.get(ob.id) ?? 0) === 0)
    .sort(sortObs);

  const ordered: RepoObligation[] = [];
  const visited = new Set<string>();

  while (ready.length > 0) {
    const cur = ready.shift()!;
    if (visited.has(cur.id)) continue;
    visited.add(cur.id);
    ordered.push(cur);

    for (const nextId of dependents.get(cur.id) ?? []) {
      const nextDeg = (inDegree.get(nextId) ?? 1) - 1;
      inDegree.set(nextId, nextDeg);
      if (nextDeg === 0 && !visited.has(nextId)) {
        ready.push(byId.get(nextId)!);
        ready.sort(sortObs);
      }
    }
  }

  for (const ob of obligations) {
    if (!visited.has(ob.id)) ordered.push(ob);
  }
  return ordered;
}

export interface RepoProveOptions extends Omit<ProveOptions, "sourceCode" | "theoremName"> {
  targetPath: string;
  dryRun?: boolean;
  write?: boolean;
  onProgress?: (msg: string) => void;
}

export async function runRepoProve(opts: RepoProveOptions): Promise<RepoRunResult> {
  const t0 = Date.now();
  const absTarget = resolve(opts.targetPath);
  const st = await stat(absTarget);
  const rootDir = st.isDirectory() ? absTarget : dirname(absTarget);
  const files = await collectLeanFiles(absTarget);

  const rawObligations: RepoObligation[] = [];
  const fileImports = new Map<string, string[]>();

  for (const filePath of files) {
    const src = await readFile(filePath, "utf8");
    const relPath = st.isFile() ? basename(filePath) : relative(rootDir, filePath);
    const moduleName = inferModuleName(rootDir, filePath);
    fileImports.set(filePath, parseImports(src));

    const spans = scanDeclarations(src);
    for (const sp of spans) {
      if ((sp.kind === "theorem" || sp.kind === "lemma") && sp.hasSorry && sp.name) {
        const target = parseTheoremTarget(src, sp.name);
        rawObligations.push({
          id: relPath + "::" + sp.name,
          filePath,
          relPath,
          moduleName,
          name: sp.name,
          signature: target.signature,
          startOffset: sp.startOffset,
          endOffset: sp.endOffset,
          dependsOn: [],
        });
      }
    }
  }

  const ordered = buildDependencyOrder(rawObligations, fileImports);
  const items: RepoObligationOutcome[] = [];

  if (opts.dryRun) {
    for (const ob of ordered) {
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "Planned",
        elapsed_s: 0,
        rounds_used: 0,
        candidates_checked: 0,
      });
    }
    return {
      rootPath: absTarget,
      filesScanned: files.length,
      totalObligations: ordered.length,
      proved: 0,
      falsified: 0,
      stuck: 0,
      skipped: 0,
      elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
      items,
    };
  }

  const unresolvedIds = new Set<string>();
  let proved = 0;
  let falsified = 0;
  let stuck = 0;
  let skipped = 0;

  for (let idx = 0; idx < ordered.length; idx++) {
    const ob = ordered[idx];
    const blockedBy = ob.dependsOn.filter((depId) => unresolvedIds.has(depId));
    if (blockedBy.length > 0) {
      skipped++;
      unresolvedIds.add(ob.id);
      opts.onProgress?.("- Skipped    " + ob.id + "  (blocked by: " + blockedBy.join(", ") + ")");
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "Skipped",
        elapsed_s: 0,
        rounds_used: 0,
        candidates_checked: 0,
        blocked_by: blockedBy,
      });
      continue;
    }

    opts.onProgress?.("[" + (idx + 1) + "/" + ordered.length + "] proving " + ob.id);
    const latestFileSrc = await readFile(ob.filePath, "utf8");
    const spans = scanDeclarations(latestFileSrc);
    const targetSpan = spans.find((s) => (s.kind === "theorem" || s.kind === "lemma") && s.name === ob.name);
    if (!targetSpan) {
      stuck++;
      unresolvedIds.add(ob.id);
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "Stuck",
        elapsed_s: 0,
        rounds_used: 0,
        candidates_checked: 0,
        diagnostics: "Could not re-locate declaration `" + ob.name + "` in " + ob.relPath + ".",
      });
      continue;
    }

    const priorPrefix = latestFileSrc.slice(0, targetSpan.startOffset);
    const trailingTail = latestFileSrc.slice(targetSpan.endOffset);
    const priorSpans = scanDeclarations(priorPrefix);
    const cleanedPrefixParts: string[] = [];
    let cursor = 0;
    for (const ps of priorSpans) {
      if ((ps.kind === "theorem" || ps.kind === "lemma") && ps.hasSorry) {
        cleanedPrefixParts.push(priorPrefix.slice(cursor, ps.startOffset));
        cursor = ps.endOffset;
      }
    }
    cleanedPrefixParts.push(priorPrefix.slice(cursor));
    const cleanPrefix = cleanedPrefixParts.join("").trimEnd();

    const unitSource = cleanPrefix
      ? cleanPrefix + "\n\n" + targetSpan.text.trimEnd() + "\n"
      : targetSpan.text.trimEnd() + "\n";

    const outcome = await runProve({
      ...opts,
      sourceCode: unitSource,
      theoremName: ob.name,
    });

    if (outcome.outcome === "Proved" && outcome.verified_code) {
      proved++;
      if (opts.write) {
        const verifiedTail =
          cleanPrefix && outcome.verified_code.startsWith(cleanPrefix)
            ? outcome.verified_code.slice(cleanPrefix.length).trim()
            : outcome.verified_code.trim();
        const updatedFile =
          (priorPrefix.trimEnd() + "\n\n" + verifiedTail + "\n\n" + trailingTail.trimStart()).trimEnd() + "\n";
        await writeFile(ob.filePath, updatedFile, "utf8");
      }
      opts.onProgress?.(
        "✓ Proved     " + ob.id + "  (" + outcome.elapsed_s.toFixed(2) + "s, " + outcome.candidates_checked + " checked)",
      );
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "Proved",
        elapsed_s: outcome.elapsed_s,
        rounds_used: outcome.rounds_used,
        candidates_checked: outcome.candidates_checked,
      });
    } else if (outcome.outcome === "False") {
      falsified++;
      unresolvedIds.add(ob.id);
      opts.onProgress?.("✗ False      " + ob.id + "  counterexample: " + outcome.counterexample);
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "False",
        elapsed_s: outcome.elapsed_s,
        rounds_used: outcome.rounds_used,
        candidates_checked: outcome.candidates_checked,
        counterexample: outcome.counterexample,
        diagnostics: outcome.diagnostics,
      });
    } else {
      stuck++;
      unresolvedIds.add(ob.id);
      opts.onProgress?.(
        "? Stuck      " + ob.id + "  (" + outcome.elapsed_s.toFixed(2) + "s, " + outcome.candidates_checked + " checked)",
      );
      items.push({
        id: ob.id,
        relPath: ob.relPath,
        name: ob.name,
        dependsOn: ob.dependsOn,
        status: "Stuck",
        elapsed_s: outcome.elapsed_s,
        rounds_used: outcome.rounds_used,
        candidates_checked: outcome.candidates_checked,
        open_goals: outcome.open_goals,
        diagnostics: outcome.diagnostics,
      });
    }
  }

  return {
    rootPath: absTarget,
    filesScanned: files.length,
    totalObligations: ordered.length,
    proved,
    falsified,
    stuck,
    skipped,
    elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
    items,
  };
}
