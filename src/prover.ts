import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  type CheckResult,
  type TheoremTarget,
  ensureLeanBinary,
  extractLeanBlock,
  parseTheoremTarget,
  tryTacticClosers,
  verifyLeanCandidate,
} from "./checker";
import { refuteTheorem } from "./refuter";

export interface ProveOptions {
  sourceCode: string;
  theoremName: string;
  budgetRounds?: number;
  candidatesPerRound?: number;
  backend?: "hf-job" | "hf-endpoint" | "local";
  baseModelId?: string;
  adapterId?: string;
  localModel?: string;
  endpointUrl?: string;
  flavor?: string;
  skipRefute?: boolean;
  streamLogs?: boolean;
}

export interface ProveOutcome {
  outcome: "Proved" | "False" | "Stuck";
  theorem: string;
  elapsed_s: number;
  rounds_used: number;
  candidates_checked: number;
  verified_code: string | null;
  counterexample: string | null;
  partial_code: string | null;
  open_goals: string[] | null;
  helper_lemmas: string[] | null;
  diagnostics: string;
}

function buildTheoremPrompt(prefixCode: string, signature: string, extraHint = ""): string {
  const skeleton = prefixCode.trim()
    ? `${prefixCode}\n\n${signature} := by\n`
    : `${signature} := by\n`;
  const hintBlock = extraHint.trim() ? `\n${extraHint.trim()}\n` : "";

  if (prefixCode.trim()) {
    return (
      "Prove the Lean 4 specification theorem for the given code using only core Lean 4 " +
      "(no Mathlib imports, no `sorry`, no `axiom`, no `native_decide`). Keep all definitions, " +
      "helper theorems, and the target theorem declaration intact. Output only a ```lean4 code block.\n" +
      `${hintBlock}\n` +
      `\`\`\`lean4\n${skeleton}\`\`\``
    );
  }
  return (
    "Complete the Lean 4 proof using only core Lean 4 (no Mathlib imports, " +
    "no `sorry`, no `axiom`, no `native_decide`). Output only a ```lean4 code block.\n" +
    `${hintBlock}\n` +
    `\`\`\`lean4\n${skeleton}\`\`\``
  );
}

function scoreProgress(res: CheckResult): [number, number] {
  if (res.ok) return [100, 0];
  if (res.status === "unsolved_goals") return [50, -res.openGoals.length];
  if (res.status === "compile_error") return [20, -res.diagnostics.length];
  if (res.status === "decl_modified") return [5, 0];
  return [0, 0];
}

function betterProgress(a: CheckResult, b: CheckResult): boolean {
  const [a0, a1] = scoreProgress(a);
  const [b0, b1] = scoreProgress(b);
  return a0 > b0 || (a0 === b0 && a1 > b1);
}

export async function validateHelperSignature(
  leanBin: string,
  prefixCode: string,
  lemmaSig: string,
): Promise<boolean> {
  if (!lemmaSig.startsWith("private theorem ")) return false;
  const probe = prefixCode.trim()
    ? `${prefixCode.trim()}\n\n${lemmaSig} := by\n  sorry\n`
    : `${lemmaSig} := by\n  sorry\n`;

  const dir = await mkdtemp(join(tmpdir(), "mycelium_sig_"));
  const p = join(dir, "SigCheck.lean");
  try {
    await writeFile(p, probe, "utf8");
    const proc = Bun.spawn([leanBin, p], { cwd: dir, stdout: "pipe", stderr: "pipe" });
    const code = await proc.exited;
    return code === 0;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function liftOpenGoalToLemma(
  leanBin: string,
  prefixCode: string,
  openGoal: string,
  idx: number,
): Promise<string | null> {
  if (!openGoal.includes("⊢")) return null;
  const [ctxPart, targetPart] = openGoal.split("⊢", 2);
  const sanitize = (s: string) =>
    s
      .replace(/✝/g, "_ctx")
      .replace(/\bType\s+u_\d+\b/g, "Type")
      .replace(/\bSort\s+u_\d+\b/g, "Type");

  const goalType = sanitize(
    targetPart
      .trim()
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean)
      .join(" "),
  );
  if (!goalType) return null;

  const identPat = /^[^\W\d][\w']*$/u;
  const tokenScan = /[^\W\d][\w']*/gu;
  const rawBinders: Array<[string[], string]> = [];

  for (const rawLine of ctxPart.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("case ") || !line.includes(":")) continue;
    const colonIdx = line.indexOf(":");
    const lhsClean = sanitize(line.slice(0, colonIdx).trim());
    const rhsClean = sanitize(line.slice(colonIdx + 1).trim());
    if (!lhsClean || !rhsClean) continue;
    const names = lhsClean.split(/\s+/);
    if (names.length === 0 || !names.every((n) => identPat.test(n))) continue;
    rawBinders.push([names, rhsClean]);
  }

  const neededTokens = new Set<string>(goalType.match(tokenScan) ?? []);
  const keptBinders: string[] = [];
  for (let i = rawBinders.length - 1; i >= 0; i--) {
    const [names, rhsClean] = rawBinders[i];
    const usedNames = names.filter((n) => neededTokens.has(n));
    if (usedNames.length > 0) {
      keptBinders.push(`(${usedNames.join(" ")} : ${rhsClean})`);
      for (const tok of rhsClean.match(tokenScan) ?? []) {
        neededTokens.add(tok);
      }
    }
  }
  keptBinders.reverse();

  const binderStr = keptBinders.length > 0 ? ` ${keptBinders.join(" ")}` : "";
  const lemmaSig = `private theorem mycelium_subgoal_${idx}${binderStr} : ${goalType}`;
  return (await validateHelperSignature(leanBin, prefixCode, lemmaSig)) ? lemmaSig : null;
}

async function generateEndpointCandidates(
  endpointUrl: string,
  modelId: string,
  messages: Array<{ role: string; content: string }>,
  numCandidates: number,
  maxTokens = 448,
  isLocal = false,
): Promise<string[]> {
  const token = isLocal ? process.env.MYCELIUM_LOCAL_API_KEY : process.env.HF_TOKEN;
  const cleanRoot = endpointUrl.replace(/\/$/, "").replace(/\/v1$/, "");
  const completionsUrl = `${cleanRoot}/v1/chat/completions`;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;

  const tasks = Array.from({ length: numCandidates }, (_, idx) =>
    fetch(completionsUrl, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: modelId,
        messages,
        max_tokens: maxTokens,
        temperature: idx === 0 ? 0.0 : 0.65,
        top_p: 0.95,
      }),
    })
      .catch((err) => {
        if (isLocal) {
          throw new Error(
            `Local inference server unreachable at ${completionsUrl} (${(err as Error).message}). ` +
              "Start mlx_lm.server, llama-server, or ollama first.",
          );
        }
        throw err;
      })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Endpoint HTTP ${res.status}: ${await res.text()}`);
        const json = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
        return json.choices?.[0]?.message?.content ?? "";
      }),
  );

  return Promise.all(tasks);
}

function buildRemoteGpuWorkerScript(
  sourceCode: string,
  theoremName: string,
  budgetRounds: number,
  candidatesPerRound: number,
  baseModelId: string,
  adapterId: string,
): string {
  const cfgJson = JSON.stringify({
    source_code: sourceCode,
    theorem_name: theoremName,
    budget_rounds: budgetRounds,
    candidates_per_round: candidatesPerRound,
    base_model_id: baseModelId,
    adapter_id: adapterId,
  });
  const cfgB64 = Buffer.from(cfgJson, "utf8").toString("base64");

  return `# /// script
# dependencies = [
#   "huggingface_hub>=0.26.0",
#   "torch",
#   "transformers>=4.46.0",
#   "peft>=0.14.0",
#   "accelerate>=1.0.0",
#   "tiktoken",
#   "sentencepiece",
#   "protobuf",
# ]
# ///
import base64, json, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG = json.loads(base64.b64decode("${cfgB64}").decode("utf-8"))
FORBIDDEN = re.compile(r"\\b(sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\\b")
EXTRA_AXIOM = re.compile(r"^\\s*(?:private\\s+|protected\\s+)?(?:axiom|constant)\\b", re.MULTILINE)

def ensure_lean():
    elan = Path.home() / ".elan" / "bin" / "lean"
    if elan.exists():
        return str(elan)
    w = shutil.which("lean")
    if w:
        return w
    urllib.request.urlretrieve("https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh", "/tmp/elan-init.sh")
    subprocess.run(["sh", "/tmp/elan-init.sh", "-y", "--default-toolchain", "leanprover/lean4:v4.14.0"], check=True)
    return str(elan)

def extract_block(txt):
    m = re.search(r"\`\`\`(?:lean4?|)\\s*\\n(.*?)\`\`\`", txt, flags=re.DOTALL)
    return (m.group(1) if m else txt).strip()

def parse_goals(diag):
    if "unsolved goals" not in diag:
        return []
    parts = re.split(r"(?m)^.*error:\\s*unsolved goals\\s*$", diag)
    if len(parts) < 2:
        return []
    tail = parts[-1].strip()
    gs = [g.strip() for g in re.split(r"\\n\\s*\\n", tail) if "⊢" in g]
    return gs if gs else [tail[:400]]

def verify_code(lean_bin, code, sig, prefix):
    if not code.strip():
        return False, "compile_error", "Empty proof.", []
    m = FORBIDDEN.search(code)
    if m:
        return False, "forbidden_token", f"Rejected {m.group(0)}", []
    if EXTRA_AXIOM.search(code):
        return False, "forbidden_token", "Rejected axiom declaration", []
    if sig and sig not in code:
        return False, "decl_modified", f"Signature altered: {sig}", []
    if prefix.strip() and prefix.strip() not in code:
        return False, "decl_modified", "Prefix altered.", []
    with tempfile.TemporaryDirectory(prefix="myc_") as d:
        p = Path(d) / "Check.lean"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([lean_bin, str(p)], cwd=d, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "timeout", "Timeout", []
        out = "\\n".join(x for x in (r.stderr, r.stdout) if x).strip()
        if r.returncode == 0 and not FORBIDDEN.search(out):
            return True, "ok", "", []
        gs = parse_goals(out)
        st = "unsolved_goals" if gs and "unknown identifier" not in out.lower() and "type mismatch" not in out.lower() and "unknown tactic" not in out.lower() else "compile_error"
        return False, st, out[:1200], gs

def try_closers(lean_bin, code, sig, prefix, diag=""):
    raw_lines = code.rstrip().splitlines()
    if "no goals to be solved" in diag and len(raw_lines) > 1:
        for trim in (1, 2):
            if len(raw_lines) > trim:
                ok, _, _, _ = verify_code(lean_bin, "\\n".join(raw_lines[:-trim]), sig, prefix)
                if ok:
                    return "\\n".join(raw_lines[:-trim])
    lines = [ln for ln in raw_lines if ln.strip()]
    if not lines:
        return None
    indent = lines[-1][:len(lines[-1]) - len(lines[-1].lstrip())] or "  "
    base = code.rstrip()
    for cand in [
        f"{base}\\n{indent}all_goals omega",
        f"{base}\\n{indent}all_goals (simp_all; try omega)",
        f"{base}\\n{indent}all_goals ac_rfl",
        f"{base}; omega",
        f"{base} <;> omega",
    ]:
        ok, st, diag, gs = verify_code(lean_bin, cand, sig, prefix)
        if ok:
            return cand
    return None

def validate_sig(lean_bin, prefix, sig):
    if not sig.startswith("private theorem "):
        return False
    probe = f"{prefix.strip()}\\n\\n{sig} := by\\n  sorry\\n" if prefix.strip() else f"{sig} := by\\n  sorry\\n"
    with tempfile.TemporaryDirectory(prefix="myc_sig_") as d:
        p = Path(d) / "Sig.lean"
        p.write_text(probe, encoding="utf-8")
        return subprocess.run([lean_bin, str(p)], cwd=d, capture_output=True, text=True, timeout=10).returncode == 0

def lift_goal(lean_bin, prefix, goal, idx):
    if "⊢" not in goal:
        return None
    ctx, tgt = goal.split("⊢", 1)
    san = lambda s: re.sub(r"\\b(?:Type|Sort)\\s+u_\\d+\\b", "Type", s.replace("✝", "_ctx"))
    gtype = san(" ".join(x.strip() for x in tgt.strip().splitlines() if x.strip()))
    if not gtype:
        return None
    ident = re.compile(r"[^\\W\\d][\\w']*")
    raw = []
    for ln in ctx.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("case ") or ":" not in ln:
            continue
        lhs, rhs = ln.split(":", 1)
        lc, rc = san(lhs.strip()), san(rhs.strip())
        ns = lc.split()
        if ns and rc and all(ident.fullmatch(n) for n in ns):
            raw.append((ns, rc))
    need = set(ident.findall(gtype))
    kept = []
    for ns, rc in reversed(raw):
        used = [n for n in ns if n in need]
        if used:
            kept.append(f"({' '.join(used)} : {rc})")
            need.update(ident.findall(rc))
    kept.reverse()
    bs = (" " + " ".join(kept)) if kept else ""
    sig = f"private theorem mycelium_subgoal_{idx}{bs} : {gtype}"
    return sig if validate_sig(lean_bin, prefix, sig) else None

def main():
    t0 = time.time()
    lean_bin = ensure_lean()
    src = CFG["source_code"]
    thm = CFG["theorem_name"]
    m = re.search(rf"(?m)^(?:private\\s+|protected\\s+)?(?:theorem|lemma)\\s+{re.escape(thm)}\\b", src)
    start = m.start()
    assign = src.find(":=", start)
    sig = src[start:assign].strip()
    prefix = src[:start].rstrip()

    tok = AutoTokenizer.from_pretrained(CFG["base_model_id"])
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(CFG["base_model_id"], torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, CFG["adapter_id"])
    model.eval()

    def gen(msgs, k, max_tok=448):
        pt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok([pt], return_tensors="pt").to(model.device)
        plen = inp["input_ids"].shape[1]
        out_list = []
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
        out_list.append(tok.decode(g[0][plen:], skip_special_tokens=True))
        if k > 1:
            with torch.no_grad():
                s = model.generate(**inp, max_new_tokens=max_tok, do_sample=True, temperature=0.65, top_p=0.95, num_return_sequences=k-1, pad_token_id=tok.pad_token_id)
            for seq in s:
                out_list.append(tok.decode(seq[plen:], skip_special_tokens=True))
        return out_list

    def make_prompt(pfx, s, hint=""):
        skel = f"{pfx}\\n\\n{s} := by\\n" if pfx.strip() else f"{s} := by\\n"
        hb = f"\\n{hint.strip()}\\n" if hint.strip() else ""
        return (
            "Prove the Lean 4 specification theorem for the given code using only core Lean 4 "
            "(no Mathlib imports, no \`sorry\`, no \`axiom\`, no \`native_decide\`). Keep all definitions, "
            f"helper theorems, and the target theorem declaration intact. Output only a \`\`\`lean4 code block.\\n{hb}\\n\`\`\`lean4\\n{skel}\`\`\`"
        )

    checked = 0
    best = None
    helpers = []
    helper_sigs = []

    for r in range(1, CFG["budget_rounds"] + 1):
        cur_pfx = f"{prefix}\\n\\n" + "\\n\\n".join(helpers) if helpers else prefix
        if r == 1:
            msgs = [{"role": "user", "content": make_prompt(cur_pfx, sig)}]
        elif r == 2 and best is not None:
            print("→ splitting  decomposing stuck obligation into helper theorems", flush=True)
            _, _, b_code, b_st, b_diag, b_gs = best
            cands = []
            for gi, gt in enumerate(b_gs[:2], 1):
                ls = lift_goal(lean_bin, cur_pfx, gt, gi)
                if ls and ls not in cands:
                    cands.append(ls)
            plan_p = (
                "Propose 1 or 2 small standalone \`private theorem\` signatures (ending with \`:= by sorry\`) "
                f"needed to prove the theorem below in core Lean 4. Output only a \`\`\`lean4 block.\\n\\nDiagnostics:\\n\`\`\`\\n{b_diag[:700]}\\n\`\`\`\\n\\n\`\`\`lean4\\n{cur_pfx}\\n\\n{sig} := by\\n\`\`\`"
            )
            for pr in gen([{"role": "user", "content": plan_p}], 2, 256):
                for pm in re.finditer(r"(?m)^(?:private\\s+|protected\\s+)?(?:lemma|theorem)\\s+([^\\n:]+:\\s*[^\\n]+?)\\s*:=", extract_block(pr)):
                    db = pm.group(1).strip()
                    if db.split()[0] != thm:
                        psig = f"private theorem {db}"
                        if psig not in cands and validate_sig(lean_bin, cur_pfx, psig):
                            cands.append(psig)
            for hsig in cands[:3]:
                print(f"→ sublemma   exploring \`{hsig}\`", flush=True)
                sbody = hsig[len("private theorem "):].strip()
                for srep in gen([{"role": "user", "content": make_prompt(cur_pfx, hsig, "Use core Lean 4 tactics like omega, simp, cases, or induction.")}], CFG["candidates_per_round"]):
                    checked += 1
                    scode = extract_block(srep)
                    sok, sst, sdiag, sgs = verify_code(lean_bin, scode, sbody, cur_pfx)
                    if not sok and (sst == "unsolved_goals" or "no goals to be solved" in sdiag):
                        closed = try_closers(lean_bin, scode, sbody, cur_pfx, sdiag)
                        if closed:
                            sok, scode = True, closed
                    if sok:
                        hm = re.search(rf"(?m)^(?:private\\s+|protected\\s+)?(?:lemma|theorem)\\s+({re.escape(sbody)}\\s*:=.*)", scode, flags=re.DOTALL)
                        if hm:
                            hblk = f"private theorem {hm.group(1).strip()}"
                            helpers.append(hblk)
                            helper_sigs.append(hsig)
                            cur_pfx = f"{cur_pfx}\\n\\n{hblk}".strip()
                            print(f"✓ sublemma   proved \`{hsig.split(':')[0].strip()}\`", flush=True)
                            break
            if helpers:
                print(f"→ assembling combining {len(helpers)} verified helper theorem(s) into \`{thm}\`", flush=True)
                hnames = ", ".join(s.split("(")[0].split(":")[0].replace("private theorem ", "").strip() for s in helper_sigs)
                msgs = [{"role": "user", "content": make_prompt(cur_pfx, sig, f"Use verified helper theorem(s) \`{hnames}\` in scope above \`{thm}\` to complete the proof.")}]
            else:
                msgs = [
                    {"role": "user", "content": make_prompt(cur_pfx, sig)},
                    {"role": "assistant", "content": best[0]},
                    {"role": "user", "content": f"Lean 4 failed (\`{b_st}\`):\\n\`\`\`\\n{b_diag}\\n\`\`\`\\nFix the Lean 4 proof keeping \`{sig}\` intact. Output only a \`\`\`lean4 block."},
                ]
        else:
            b_rep, _, _, b_st, b_diag, _ = best
            msgs = [
                {"role": "user", "content": make_prompt(cur_pfx, sig)},
                {"role": "assistant", "content": b_rep},
                {"role": "user", "content": f"Lean 4 failed (\`{b_st}\`):\\n\`\`\`\\n{b_diag}\\n\`\`\`\\nFix the Lean 4 proof keeping all helper theorems and \`{sig}\` intact. Output only a \`\`\`lean4 block."},
            ]

        for rep in gen(msgs, CFG["candidates_per_round"]):
            checked += 1
            code = extract_block(rep)
            ok, st, diag, gs = verify_code(lean_bin, code, sig, prefix)
            if not ok and (st == "unsolved_goals" or "no goals to be solved" in diag):
                closed = try_closers(lean_bin, code, sig, prefix, diag)
                if closed:
                    ok, code = True, closed
            if ok:
                res = {
                    "outcome": "Proved",
                    "theorem": thm,
                    "elapsed_s": round(time.time() - t0, 2),
                    "rounds_used": r,
                    "candidates_checked": checked,
                    "verified_code": code,
                    "counterexample": None,
                    "partial_code": None,
                    "open_goals": None,
                    "helper_lemmas": helper_sigs or None,
                    "diagnostics": "",
                }
                print("MYCELIUM_OUTCOME_JSON:" + json.dumps(res), flush=True)
                return
            sc = (50 if st == "unsolved_goals" else 20, -len(gs) if st == "unsolved_goals" else -len(diag))
            if best is None or sc > best[1]:
                best = (rep, sc, code, st, diag, gs)

    res = {
        "outcome": "Stuck",
        "theorem": thm,
        "elapsed_s": round(time.time() - t0, 2),
        "rounds_used": CFG["budget_rounds"],
        "candidates_checked": checked,
        "verified_code": None,
        "counterexample": None,
        "partial_code": best[2] if best else None,
        "open_goals": best[5] if best else [],
        "helper_lemmas": helper_sigs or None,
        "diagnostics": best[4] if best else "No candidates generated.",
    }
    print("MYCELIUM_OUTCOME_JSON:" + json.dumps(res), flush=True)

if __name__ == "__main__":
    main()
`;
}

async function runProveHfJob(
  target: TheoremTarget,
  opts: Required<Omit<ProveOptions, "endpointUrl">> & { endpointUrl?: string },
  t0: number,
): Promise<ProveOutcome> {
  const hfBin = Bun.which("hf");
  if (!hfBin) {
    throw new Error("`hf` CLI not found in PATH. Install `huggingface_hub[cli]` first.");
  }

  const dir = await mkdtemp(join(tmpdir(), "mycelium_hfjob_"));
  const workerPath = join(dir, "mycelium_worker.py");
  const scriptBody = buildRemoteGpuWorkerScript(
    opts.sourceCode,
    opts.theoremName,
    opts.budgetRounds,
    opts.candidatesPerRound,
    opts.baseModelId,
    opts.adapterId,
  );

  try {
    await writeFile(workerPath, scriptBody, "utf8");
    const proc = Bun.spawn(
      [hfBin, "jobs", "uv", "run", "--flavor", opts.flavor, "--secrets", "HF_TOKEN", workerPath],
      { stdout: "pipe", stderr: "pipe" },
    );

    const tailLines: string[] = [];
    let payload: ProveOutcome | null = null;

    const consumeStream = async (stream: ReadableStream<Uint8Array> | null) => {
      if (!stream) return;
      const reader = stream.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nlIdx: number;
        while ((nlIdx = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nlIdx).replace(/\r$/, "");
          buf = buf.slice(nlIdx + 1);
          if (line.includes("MYCELIUM_OUTCOME_JSON:")) {
            const raw = line.split("MYCELIUM_OUTCOME_JSON:")[1].trim();
            payload = JSON.parse(raw) as ProveOutcome;
            continue;
          }
          tailLines.push(line);
          if (tailLines.length > 40) tailLines.shift();
          if (
            opts.streamLogs &&
            (line.includes("url:") ||
              line.includes("id:") ||
              line.includes("Loading weights:") ||
              line.includes("→ ") ||
              line.includes("✓ ") ||
              line.includes("✗ ") ||
              line.includes("? "))
          ) {
            process.stderr.write(`  [hf-job] ${line.trim()}\n`);
          }
        }
      }
    };

    await Promise.all([consumeStream(proc.stdout), consumeStream(proc.stderr)]);
    const rc = await proc.exited;

    const resolved = payload as ProveOutcome | null;
    if (!resolved) {
      return {
        outcome: "Stuck",
        theorem: target.name,
        elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
        rounds_used: 0,
        candidates_checked: 0,
        verified_code: null,
        counterexample: null,
        partial_code: null,
        open_goals: [],
        helper_lemmas: null,
        diagnostics: `HF Job exited with code ${rc} without sentinel payload:\n${tailLines.join("\n")}`,
      };
    }

    return {
      ...resolved,
      elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function runProve(rawOpts: ProveOptions): Promise<ProveOutcome> {
  const t0 = Date.now();
  const backend = rawOpts.backend ?? "hf-job";
  const isLocal = backend === "local";
  const defaultUrl = isLocal
    ? (process.env.MYCELIUM_LOCAL_URL ?? process.env.MYCELIUM_ENDPOINT_URL ?? "http://127.0.0.1:8080/v1")
    : process.env.MYCELIUM_ENDPOINT_URL;

  const opts = {
    sourceCode: rawOpts.sourceCode,
    theoremName: rawOpts.theoremName,
    budgetRounds: rawOpts.budgetRounds ?? 3,
    candidatesPerRound: rawOpts.candidatesPerRound ?? 4,
    backend,
    baseModelId: rawOpts.baseModelId ?? "Qwen/Qwen2.5-Coder-7B-Instruct",
    adapterId: rawOpts.adapterId ?? "nullxgery/mycelium-lean4-grpo-v3",
    localModel: rawOpts.localModel ?? process.env.MYCELIUM_LOCAL_MODEL ?? (rawOpts.adapterId ?? "nullxgery/mycelium-lean4-grpo-v3"),
    endpointUrl: rawOpts.endpointUrl ?? defaultUrl,
    flavor: rawOpts.flavor ?? "h200",
    skipRefute: rawOpts.skipRefute ?? false,
    streamLogs: rawOpts.streamLogs ?? true,
  };

  const target = parseTheoremTarget(opts.sourceCode, opts.theoremName);
  const leanBin = await ensureLeanBinary();

  if (!opts.skipRefute) {
    const ref = await refuteTheorem(leanBin, target);
    if (ref.falsified) {
      return {
        outcome: "False",
        theorem: target.name,
        elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
        rounds_used: 0,
        candidates_checked: 0,
        verified_code: null,
        counterexample: ref.counterexample,
        partial_code: null,
        open_goals: null,
        helper_lemmas: null,
        diagnostics: ref.reason,
      };
    }
  }

  if (opts.backend === "hf-job") {
    return runProveHfJob(target, opts, t0);
  }

  if (!opts.endpointUrl) {
    throw new Error("No inference endpoint URL configured. Set `MYCELIUM_ENDPOINT_URL` or pass `--endpoint-url`.");
  }

  let bestAttempt: { reply: string; check: CheckResult } | null = null;
  let totalChecked = 0;
  const verifiedHelperBlocks: string[] = [];
  const verifiedHelperSigs: string[] = [];

  for (let roundIdx = 1; roundIdx <= opts.budgetRounds; roundIdx++) {
    const currentPrefix =
      verifiedHelperBlocks.length > 0
        ? `${target.prefixCode}\n\n${verifiedHelperBlocks.join("\n\n")}`.trim()
        : target.prefixCode;

    let messages: Array<{ role: string; content: string }>;

    if (roundIdx === 1) {
      messages = [{ role: "user", content: buildTheoremPrompt(currentPrefix, target.signature) }];
    } else if (roundIdx === 2 && bestAttempt) {
      if (opts.streamLogs) {
        process.stderr.write("→ splitting  decomposing stuck obligation into helper theorems\n");
      }
      const candidateSigs: string[] = [];
      for (let i = 0; i < Math.min(2, bestAttempt.check.openGoals.length); i++) {
        const lifted = await liftOpenGoalToLemma(leanBin, currentPrefix, bestAttempt.check.openGoals[i], i + 1);
        if (lifted && !candidateSigs.includes(lifted)) candidateSigs.push(lifted);
      }

      for (const sig of candidateSigs.slice(0, 3)) {
        if (opts.streamLogs) {
          process.stderr.write(`→ sublemma   exploring \`${sig}\`\n`);
        }
        const sigBody = sig.replace(/^private theorem\s+/, "").trim();
        const subReplies = await generateEndpointCandidates(
          opts.endpointUrl,
          isLocal ? opts.localModel : opts.adapterId,
          [
            {
              role: "user",
              content: buildTheoremPrompt(
                currentPrefix,
                sig,
                "Use core Lean 4 tactics such as `omega`, `simp`, `cases`, or `induction`.",
              ),
            },
          ],
          opts.candidatesPerRound,
          448,
          isLocal,
        );

        for (const rawSub of subReplies) {
          totalChecked++;
          const subCode = extractLeanBlock(rawSub);
          let chk = await verifyLeanCandidate(leanBin, subCode, sigBody, currentPrefix);
          if (!chk.ok && (chk.status === "unsolved_goals" || chk.diagnostics.includes("no goals to be solved"))) {
            const closed = await tryTacticClosers(leanBin, subCode, sigBody, currentPrefix, chk.diagnostics);
            if (closed) chk = closed;
          }
          if (chk.ok) {
            const escapedBody = sigBody.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            const m = chk.leanCode.match(
              new RegExp(`^(?:private\\s+|protected\\s+)?(?:lemma|theorem)\\s+(${escapedBody}\\s*:=[\\s\\S]*)`, "m"),
            );
            if (m) {
              const block = `private theorem ${m[1].trim()}`;
              verifiedHelperBlocks.push(block);
              verifiedHelperSigs.push(sig);
              if (opts.streamLogs) {
                process.stderr.write(`✓ sublemma   proved \`${sig.split(":")[0].trim()}\`\n`);
              }
              break;
            }
          }
        }
      }

      const updatedPrefix =
        verifiedHelperBlocks.length > 0
          ? `${target.prefixCode}\n\n${verifiedHelperBlocks.join("\n\n")}`.trim()
          : target.prefixCode;

      if (verifiedHelperBlocks.length > 0) {
        const helperNames = verifiedHelperSigs
          .map((s) => s.split("(")[0].split(":")[0].replace("private theorem ", "").trim())
          .join(", ");
        messages = [
          {
            role: "user",
            content: buildTheoremPrompt(
              updatedPrefix,
              target.signature,
              `Use verified helper theorem(s) \`${helperNames}\` in scope above \`${target.name}\` to complete the proof.`,
            ),
          },
        ];
      } else {
        messages = [
          { role: "user", content: buildTheoremPrompt(updatedPrefix, target.signature) },
          { role: "assistant", content: bestAttempt.reply },
          {
            role: "user",
            content: `Lean 4 verification failed (\`${bestAttempt.check.status}\`):\n\`\`\`\n${bestAttempt.check.diagnostics}\n\`\`\`\nFix the Lean 4 proof keeping \`${target.signature}\` intact. Output only a \`\`\`lean4 code block.`,
          },
        ];
      }
    } else {
      assert(bestAttempt !== null);
      messages = [
        { role: "user", content: buildTheoremPrompt(currentPrefix, target.signature) },
        { role: "assistant", content: bestAttempt.reply },
        {
          role: "user",
          content: `Lean 4 verification failed (\`${bestAttempt.check.status}\`):\n\`\`\`\n${bestAttempt.check.diagnostics}\n\`\`\`\nFix the Lean 4 proof keeping all helper theorems and \`${target.signature}\` intact. Output only a \`\`\`lean4 code block.`,
        },
      ];
    }

    const replies = await generateEndpointCandidates(
      opts.endpointUrl,
      isLocal ? opts.localModel : opts.adapterId,
      messages,
      opts.candidatesPerRound,
      448,
      isLocal,
    );

    for (const rawReply of replies) {
      totalChecked++;
      const leanCode = extractLeanBlock(rawReply);
      let chk = await verifyLeanCandidate(leanBin, leanCode, target.signature, target.prefixCode);
      if (!chk.ok && (chk.status === "unsolved_goals" || chk.diagnostics.includes("no goals to be solved"))) {
        const closed = await tryTacticClosers(leanBin, leanCode, target.signature, target.prefixCode, chk.diagnostics);
        if (closed) chk = closed;
      }
      if (chk.ok) {
        return {
          outcome: "Proved",
          theorem: target.name,
          elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
          rounds_used: roundIdx,
          candidates_checked: totalChecked,
          verified_code: chk.leanCode,
          counterexample: null,
          partial_code: null,
          open_goals: null,
          helper_lemmas: verifiedHelperSigs.length > 0 ? verifiedHelperSigs : null,
          diagnostics: "",
        };
      }
      if (!bestAttempt || betterProgress(chk, bestAttempt.check)) {
        bestAttempt = { reply: rawReply, check: chk };
      }
    }
  }

  return {
    outcome: "Stuck",
    theorem: target.name,
    elapsed_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
    rounds_used: opts.budgetRounds,
    candidates_checked: totalChecked,
    verified_code: null,
    counterexample: null,
    partial_code: bestAttempt?.check.leanCode ?? null,
    open_goals: bestAttempt?.check.openGoals ?? [],
    helper_lemmas: verifiedHelperSigs.length > 0 ? verifiedHelperSigs : null,
    diagnostics: bestAttempt?.check.diagnostics ?? "No candidates generated.",
  };
}

function assert(cond: unknown): asserts cond {
  if (!cond) throw new Error("Invariant assertion failed in prover.");
}
