import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ensureLeanBinary } from "./checker";

export interface ExtractedFunction {
  name: string;
  params: Array<{ name: string; rustType: string; leanType: string }>;
  returnRustType: string;
  returnLeanType: string;
  ensures: string[];
  leanDef: string;
  leanTheoremStub: string;
}

export interface ExtractResult {
  mode: "nat" | "bitvec";
  structsCount: number;
  functionsCount: number;
  leanCode: string;
  typechecked: boolean;
  diagnostics: string;
  functions: ExtractedFunction[];
}

export interface CtViolation {
  rule: "CT001" | "CT002" | "CT003" | "CT004";
  functionName: string;
  line: number;
  snippet: string;
  taintedVars: string[];
  message: string;
  remediation: string;
}

export interface CtFunctionReport {
  name: string;
  secrets: string[];
  taintedBindings: Record<string, string[]>;
  ok: boolean;
  violations: CtViolation[];
}

export interface CtCheckResult {
  ok: boolean;
  totalFunctions: number;
  totalViolations: number;
  reports: CtFunctionReport[];
}

const DEFAULT_SECRET_NAMES = new Set([
  "secret",
  "key",
  "sk",
  "priv_key",
  "private_key",
  "seed",
  "nonce",
  "scalar",
  "share",
  "mask",
  "plaintext",
  "msg",
]);

function stripCommentsPreserveLines(src: string): string {
  let out = "";
  let i = 0;
  let inBlock = false;
  while (i < src.length) {
    if (inBlock) {
      if (src[i] === "*" && src[i + 1] === "/") {
        inBlock = false;
        out += "  ";
        i += 2;
      } else {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
    } else if (src[i] === "/" && src[i + 1] === "*") {
      inBlock = true;
      out += "  ";
      i += 2;
    } else if (src[i] === "/" && src[i + 1] === "/" && src[i + 2] !== "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else {
      out += src[i];
      i++;
    }
  }
  return out;
}

function mapRustTypeToLean(rustType: string, mode: "nat" | "bitvec"): string {
  const t = rustType.replace(/^&(?:mut\s+)?/, "").trim();
  if (t === "bool") return "Bool";
  if (t === "()") return "Unit";
  const tupleMatch = t.match(/^\((.+),(.+)\)$/);
  if (tupleMatch) {
    return (
      mapRustTypeToLean(tupleMatch[1].trim(), mode) +
      " × " +
      mapRustTypeToLean(tupleMatch[2].trim(), mode)
    );
  }
  const intMatch = t.match(/^[ui](8|16|32|64|128|256|size)$/);
  if (intMatch) {
    if (mode === "bitvec" && intMatch[1] !== "size") {
      return "BitVec " + intMatch[1];
    }
    return "Nat";
  }
  return t;
}

function findMatchingBrace(src: string, openIdx: number): number {
  let depth = 0;
  for (let i = openIdx; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function splitTopLevelParams(paramStr: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let cur = "";
  for (const ch of paramStr) {
    if (ch === "(" || ch === "[" || ch === "<") depth++;
    else if (ch === ")" || ch === "]" || ch === ">") depth--;
    if (ch === "," && depth === 0) {
      if (cur.trim()) parts.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

function translateRustExpr(rawExpr: string, mode: "nat" | "bitvec", knownStructs: Set<string>): string {
  let e = rawExpr.trim().replace(/;$/, "").trim();

  // Translate top-level if / else blocks
  if (e.startsWith("if ")) {
    const braceStart = e.indexOf("{");
    if (braceStart !== -1) {
      const cond = translateRustExpr(e.slice(3, braceStart).trim(), mode, knownStructs);
      const braceEnd = findMatchingBrace(e, braceStart);
      if (braceEnd !== -1) {
        const thenBody = translateRustBlock(e.slice(braceStart + 1, braceEnd), mode, knownStructs);
        const rest = e.slice(braceEnd + 1).trim();
        if (rest.startsWith("else")) {
          const afterElse = rest.slice(4).trim();
          if (afterElse.startsWith("if ")) {
            const elseIfExpr = translateRustExpr(afterElse, mode, knownStructs);
            return "if " + cond + " then (" + thenBody + ") else (" + elseIfExpr + ")";
          }
          if (afterElse.startsWith("{")) {
            const elseEnd = findMatchingBrace(afterElse, 0);
            if (elseEnd !== -1) {
              const elseBody = translateRustBlock(afterElse.slice(1, elseEnd), mode, knownStructs);
              return "if " + cond + " then (" + thenBody + ") else (" + elseBody + ")";
            }
          }
        }
      }
    }
  }

  // Translate struct literal: StructName { f1: v1, f2: v2 }
  const structLitMatch = e.match(/^([A-Z][A-Za-z0-9_]*)\s*\{([\s\S]*)\}$/);
  if (structLitMatch && knownStructs.has(structLitMatch[1])) {
    const fields = splitTopLevelParams(structLitMatch[2]).map((entry) => {
      const colonIdx = entry.indexOf(":");
      if (colonIdx === -1) return entry + " := " + entry;
      const fname = entry.slice(0, colonIdx).trim();
      const fval = translateRustExpr(entry.slice(colonIdx + 1).trim(), mode, knownStructs);
      return fname + " := " + fval;
    });
    return "{ " + fields.join(", ") + " }";
  }

  // Method helpers & type casts
  e = e.replace(/\.wrapping_add\(([^()]+)\)/g, " + $1");
  e = e.replace(/\.wrapping_sub\(([^()]+)\)/g, " - $1");
  e = e.replace(/\.wrapping_mul\(([^()]+)\)/g, " * $1");
  e = e.replace(/\bas\s+[ui](?:8|16|32|64|128|256|size)\b/g, "");
  e = e.replace(/\b(\d+)_[ui](?:8|16|32|64|128|256|size)\b/g, "$1");

  // Comparison & logical operators
  e = e.replace(/==/g, "=");
  e = e.replace(/!=/g, "≠");
  e = e.replace(/<=/g, "≤");
  e = e.replace(/>=/g, "≥");
  e = e.replace(/&&/g, "∧");
  e = e.replace(/\|\|/g, "∨");

  if (mode === "bitvec") {
    e = e.replace(/\^/g, "^^^");
    e = e.replace(/(?<!&)&(?!&)/g, "&&&");
    e = e.replace(/(?<!\|)\|(?!\|)/g, "|||");
  }

  return e.trim();
}

function translateRustBlock(body: string, mode: "nat" | "bitvec", knownStructs: Set<string>): string {
  const stmts: string[] = [];
  let cur = "";
  let braceDepth = 0;
  let parenDepth = 0;

  for (const ch of body) {
    if (ch === "{") braceDepth++;
    else if (ch === "}") braceDepth--;
    else if (ch === "(") parenDepth++;
    else if (ch === ")") parenDepth--;

    if (ch === ";" && braceDepth === 0 && parenDepth === 0) {
      if (cur.trim()) stmts.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) stmts.push(cur.trim());

  const outLines: string[] = [];
  for (let i = 0; i < stmts.length; i++) {
    let st = stmts[i];
    if (st.startsWith("return ")) st = st.slice(7).trim();
    const letMatch = st.match(/^let\s+(?:mut\s+)?([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*:\s*[^=]+)?\s*=\s*([\s\S]+)$/);
    if (letMatch && i < stmts.length - 1) {
      const rhs = translateRustExpr(letMatch[2], mode, knownStructs);
      outLines.push("let " + letMatch[1] + " := " + rhs);
    } else {
      outLines.push(translateRustExpr(st, mode, knownStructs));
    }
  }
  return outLines.join("\n  ");
}

export async function extractRustToLean(
  rustSource: string,
  opts: { fnFilter?: string; mode?: "nat" | "bitvec"; verifyTypecheck?: boolean } = {},
): Promise<ExtractResult> {
  const mode = opts.mode ?? "nat";
  const clean = stripCommentsPreserveLines(rustSource);
  const knownStructs = new Set<string>();
  const leanBlocks: string[] = [];

  // 1. Extract Rust structs
  const structRe = /(?:pub\s+)?struct\s+([A-Z][A-Za-z0-9_]*)\s*\{/g;
  let sm: RegExpExecArray | null;
  while ((sm = structRe.exec(clean)) !== null) {
    const name = sm[1];
    const openIdx = clean.indexOf("{", sm.index);
    const closeIdx = findMatchingBrace(clean, openIdx);
    if (closeIdx === -1) continue;
    knownStructs.add(name);
    const body = clean.slice(openIdx + 1, closeIdx);
    const fields = splitTopLevelParams(body)
      .map((line) => line.replace(/^pub\s+/, "").trim())
      .filter((line) => line.includes(":"))
      .map((line) => {
        const idx = line.indexOf(":");
        const fname = line.slice(0, idx).trim();
        const ftype = mapRustTypeToLean(line.slice(idx + 1).trim(), mode);
        return "  " + fname + " : " + ftype;
      });
    leanBlocks.push("structure " + name + " where\n" + fields.join("\n"));
  }

  // 2. Extract pure Rust functions + `/// @ensures <prop>` doc comments
  const extractedFns: ExtractedFunction[] = [];
  const fnRe = /(?:pub\s+)?(?:const\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^{]+))?\{/g;
  let fm: RegExpExecArray | null;
  while ((fm = fnRe.exec(clean)) !== null) {
    const fnName = fm[1];
    if (opts.fnFilter && fnName !== opts.fnFilter) continue;
    const rawParams = fm[2].trim();
    const rawRet = (fm[3] ?? "()").trim();
    const openIdx = clean.indexOf("{", fm.index);
    const closeIdx = findMatchingBrace(clean, openIdx);
    if (closeIdx === -1) continue;

    // Collect preceding `/// @ensures ...` lines from original source
    const precedingLines = rustSource.slice(0, fm.index).split("\n").slice(-8);
    const ensures: string[] = [];
    for (const ln of precedingLines) {
      const em = ln.trim().match(/^\/\/\/\s*@ensures\s+(.+)$/);
      if (em) ensures.push(em[1].trim());
    }

    const params = splitTopLevelParams(rawParams)
      .filter((p) => p.includes(":"))
      .map((p) => {
        const idx = p.indexOf(":");
        const pname = p.slice(0, idx).replace(/^mut\s+/, "").trim();
        const rtype = p.slice(idx + 1).trim();
        return { name: pname, rustType: rtype, leanType: mapRustTypeToLean(rtype, mode) };
      });

    const retLeanType = mapRustTypeToLean(rawRet, mode);
    const binderStr = params.map((p) => "(" + p.name + " : " + p.leanType + ")").join(" ");
    const bodyText = translateRustBlock(clean.slice(openIdx + 1, closeIdx), mode, knownStructs);

    const defHeader = "def " + fnName + (binderStr ? " " + binderStr : "") + " : " + retLeanType + " :=";
    const leanDef = defHeader + "\n  " + bodyText;

    const callArgs = params.map((p) => p.name).join(" ");
    const callExpr = callArgs ? "(" + fnName + " " + callArgs + ")" : fnName;
    const specGoal =
      ensures.length > 0
        ? ensures
            .map((prop) => translateRustExpr(prop, mode, knownStructs).replace(/\bresult\b/g, callExpr))
            .join(" ∧ ")
        : callExpr + " = " + callExpr;

    const leanTheoremStub =
      "theorem " + fnName + "_spec" + (binderStr ? " " + binderStr : "") + " : " + specGoal + " := by\n  sorry";

    extractedFns.push({
      name: fnName,
      params,
      returnRustType: rawRet,
      returnLeanType: retLeanType,
      ensures,
      leanDef,
      leanTheoremStub,
    });
    leanBlocks.push(leanDef);
    leanBlocks.push(leanTheoremStub);
  }

  const leanCode = leanBlocks.join("\n\n") + "\n";
  let typechecked = false;
  let diagnostics = "";

  if (opts.verifyTypecheck !== false && extractedFns.length > 0) {
    const leanBin = await ensureLeanBinary();
    const dir = await mkdtemp(join(tmpdir(), "mycelium_extract_"));
    const p = join(dir, "Extracted.lean");
    try {
      await writeFile(p, leanCode, "utf8");
      const proc = Bun.spawn([leanBin, p], { cwd: dir, stdout: "pipe", stderr: "pipe" });
      const stderr = await new Response(proc.stderr).text();
      const rc = await proc.exited;
      typechecked = rc === 0;
      diagnostics = stderr.trim();
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }

  return {
    mode,
    structsCount: knownStructs.size,
    functionsCount: extractedFns.length,
    leanCode,
    typechecked,
    diagnostics,
    functions: extractedFns,
  };
}

function findTaintedInExpr(expr: string, taintMap: Map<string, string[]>): string[] {
  const found = new Set<string>();
  const tokens = expr.match(/[a-zA-Z_][a-zA-Z0-9_]*/g) ?? [];
  for (const tok of tokens) {
    if (taintMap.has(tok)) found.add(tok);
  }
  return Array.from(found);
}

export function analyzeConstantTime(
  rustSource: string,
  opts: { fnFilter?: string; secretVars?: string[] } = {},
): CtCheckResult {
  const clean = stripCommentsPreserveLines(rustSource);
  const reports: CtFunctionReport[] = [];
  let totalViolations = 0;

  const fnRe = /(?:pub\s+)?(?:const\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^{]+))?\{/g;
  let fm: RegExpExecArray | null;

  while ((fm = fnRe.exec(clean)) !== null) {
    const fnName = fm[1];
    if (opts.fnFilter && fnName !== opts.fnFilter) continue;
    const rawParams = fm[2].trim();
    const openIdx = clean.indexOf("{", fm.index);
    const closeIdx = findMatchingBrace(clean, openIdx);
    if (closeIdx === -1) continue;

    const paramNames = splitTopLevelParams(rawParams)
      .filter((p) => p.includes(":"))
      .map((p) => p.slice(0, p.indexOf(":")).replace(/^mut\s+/, "").trim());

    const taintMap = new Map<string, string[]>();
    const explicitSecrets = new Set(opts.secretVars ?? []);
    for (const p of paramNames) {
      if (explicitSecrets.size > 0) {
        if (explicitSecrets.has(p)) taintMap.set(p, [p]);
      } else if (DEFAULT_SECRET_NAMES.has(p.toLowerCase())) {
        taintMap.set(p, [p]);
      }
    }

    const violations: CtViolation[] = [];
    const bodyPrefixLines = clean.slice(0, openIdx + 1).split("\n").length;
    const bodyLines = clean.slice(openIdx + 1, closeIdx).split("\n");

    for (let idx = 0; idx < bodyLines.length; idx++) {
      const lineNum = bodyPrefixLines + idx;
      const line = bodyLines[idx].trim();
      if (!line) continue;

      // Track taint propagation through `let` bindings
      const letMatch = line.match(/^let\s+(?:mut\s+)?([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*:[^=]+)?\s*=\s*(.+);?$/);
      if (letMatch) {
        const lhs = letMatch[1];
        const rhs = letMatch[2];
        const taintedInputs = findTaintedInExpr(rhs, taintMap);
        if (taintedInputs.length > 0) {
          const chain = Array.from(new Set([...taintedInputs.flatMap((v) => taintMap.get(v) ?? [v]), lhs]));
          taintMap.set(lhs, chain);
        }
      }

      // CT001: Secret-dependent branch (`if` / `match`)
      const branchMatch = line.match(/^(?:else\s+)?(?:if|match)\s+([^{]+)/);
      if (branchMatch) {
        const tainted = findTaintedInExpr(branchMatch[1], taintMap);
        if (tainted.length > 0) {
          violations.push({
            rule: "CT001",
            functionName: fnName,
            line: lineNum,
            snippet: line,
            taintedVars: tainted,
            message: "Secret-dependent control flow branch on `" + tainted.join(", ") + "`.",
            remediation: "Replace branch with arithmetic bitmasking or constant-time `ct_select`.",
          });
        }
      }

      // CT002: Variable-time integer division or modulo involving secret data
      const divModMatch = line.match(/([a-zA-Z0-9_().]+)\s*[/%]\s*([a-zA-Z0-9_().]+)/);
      if (divModMatch) {
        const tainted = findTaintedInExpr(divModMatch[0], taintMap);
        if (tainted.length > 0) {
          violations.push({
            rule: "CT002",
            functionName: fnName,
            line: lineNum,
            snippet: line,
            taintedVars: tainted,
            message: "Hardware division/modulo (`/` or `%`) on secret-derived operand `" + tainted.join(", ") + "`.",
            remediation: "Use Barrett/Montgomery reduction or constant-time bit shifts instead of `/` or `%`.",
          });
        }
      }

      // CT003: Secret-indexed array/slice lookup
      const indexRe = /[a-zA-Z_][a-zA-Z0-9_]*\s*\[([^\]]+)\]/g;
      let im: RegExpExecArray | null;
      while ((im = indexRe.exec(line)) !== null) {
        const tainted = findTaintedInExpr(im[1], taintMap);
        if (tainted.length > 0) {
          violations.push({
            rule: "CT003",
            functionName: fnName,
            line: lineNum,
            snippet: line,
            taintedVars: tainted,
            message: "Secret-dependent memory indexing `[" + im[1].trim() + "]` leaks cache-line timing.",
            remediation: "Scan the entire table with constant-time masking (`ct_lookup`) instead of direct indexing.",
          });
        }
      }

      // CT004: Variable-time loop bound
      const loopMatch = line.match(/^(?:while\s+([^{]+)|for\s+[a-zA-Z_][a-zA-Z0-9_]*\s+in\s+([^{]+))/);
      if (loopMatch) {
        const cond = loopMatch[1] ?? loopMatch[2] ?? "";
        const tainted = findTaintedInExpr(cond, taintMap);
        if (tainted.length > 0) {
          violations.push({
            rule: "CT004",
            functionName: fnName,
            line: lineNum,
            snippet: line,
            taintedVars: tainted,
            message: "Loop trip count depends on secret variable `" + tainted.join(", ") + "`.",
            remediation: "Bound loops by a public compile-time constant and conditionally mask updates inside.",
          });
        }
      }
    }

    totalViolations += violations.length;
    const bindingsObj: Record<string, string[]> = {};
    for (const [k, v] of taintMap.entries()) {
      bindingsObj[k] = v;
    }

    reports.push({
      name: fnName,
      secrets: paramNames.filter((p) => taintMap.has(p)),
      taintedBindings: bindingsObj,
      ok: violations.length === 0,
      violations,
    });
  }

  return {
    ok: totalViolations === 0,
    totalFunctions: reports.length,
    totalViolations,
    reports,
  };
}
