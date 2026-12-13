import { ensureLeanBinary, parseTheoremTarget, verifyLeanCandidate } from "./checker";
import { analyzeConstantTime, extractRustToLean } from "./extract";
import { liftOpenGoalToLemma, runProve } from "./prover";
import { refuteTheorem } from "./refuter";
import { inspectNextSubgoal, runRepoProve } from "./repo";

export function startServer(port = 8420) {
  return Bun.serve({
    port,
    async fetch(req) {
      const url = new URL(req.url);
      if (req.method === "GET" && url.pathname === "/health") {
        return Response.json({ ok: true, service: "mycelium-lean4", runtime: "bun-" + Bun.version });
      }

      if (req.method !== "POST") {
        return Response.json({ error: "Method not allowed" }, { status: 405 });
      }

      try {
        const body = (await req.json()) as Record<string, unknown>;
        const code = String(body.code ?? "");
        const theorem = String(body.theorem ?? "");

        if (url.pathname === "/extract") {
          const mode = body.mode === "bitvec" ? "bitvec" : "nat";
          const res = await extractRustToLean(code, {
            fnFilter: body.fn ? String(body.fn) : undefined,
            mode,
            verifyTypecheck: body.verifyTypecheck !== false,
          });
          return Response.json(res, { status: res.typechecked ? 200 : 422 });
        }

        if (url.pathname === "/ct") {
          const secretVars = Array.isArray(body.secrets)
            ? body.secrets.map((s) => String(s))
            : undefined;
          const res = analyzeConstantTime(code, {
            fnFilter: body.fn ? String(body.fn) : undefined,
            secretVars,
          });
          return Response.json(res, { status: res.ok ? 200 : 422 });
        }

        const leanBin = await ensureLeanBinary();

        if (url.pathname === "/check") {
          const target = parseTheoremTarget(code, theorem);
          const res = await verifyLeanCandidate(leanBin, code, target.signature, target.prefixCode);
          return Response.json(res, { status: res.ok ? 200 : 422 });
        }

        if (url.pathname === "/refute") {
          const target = parseTheoremTarget(code, theorem);
          const res = await refuteTheorem(leanBin, target);
          return Response.json(res);
        }

        if (url.pathname === "/split") {
          const target = parseTheoremTarget(code, theorem);
          const check = await verifyLeanCandidate(leanBin, code, target.signature, target.prefixCode);
          const lifted: string[] = [];
          for (let i = 0; i < check.openGoals.length; i++) {
            const sig = await liftOpenGoalToLemma(leanBin, target.prefixCode, check.openGoals[i], i + 1);
            if (sig) lifted.push(sig);
          }
          return Response.json({ theorem, openGoals: check.openGoals, liftedSubgoals: lifted });
        }

        if (url.pathname === "/next") {
          const res = await inspectNextSubgoal(code, theorem);
          return Response.json(res);
        }

        if (url.pathname === "/prove") {
          const outcome = await runProve({
            sourceCode: code,
            theoremName: theorem,
            budgetRounds: Number(body.budget ?? 3),
            candidatesPerRound: Number(body.candidates ?? 4),
            backend: (body.backend as "hf-job" | "hf-endpoint" | "local") ?? "hf-job",
            baseModelId: String(body.baseModelId ?? "Qwen/Qwen2.5-Coder-7B-Instruct"),
            adapterId: String(body.adapterId ?? "nullxgery/mycelium-lean4-grpo-v3"),
            endpointUrl: body.endpointUrl ? String(body.endpointUrl) : undefined,
            flavor: String(body.flavor ?? "h200"),
            skipRefute: Boolean(body.skipRefute ?? false),
            streamLogs: false,
          });
          return Response.json(outcome);
        }

        if (url.pathname === "/repo") {
          const res = await runRepoProve({
            targetPath: String(body.path ?? "."),
            budgetRounds: Number(body.budget ?? 3),
            candidatesPerRound: Number(body.candidates ?? 4),
            backend: (body.backend as "hf-job" | "hf-endpoint" | "local") ?? "hf-job",
            baseModelId: String(body.baseModelId ?? "Qwen/Qwen2.5-Coder-7B-Instruct"),
            adapterId: String(body.adapterId ?? "nullxgery/mycelium-lean4-grpo-v3"),
            endpointUrl: body.endpointUrl ? String(body.endpointUrl) : undefined,
            flavor: String(body.flavor ?? "h200"),
            skipRefute: Boolean(body.skipRefute ?? false),
            dryRun: Boolean(body.dryRun ?? false),
            write: Boolean(body.write ?? false),
            streamLogs: false,
          });
          return Response.json(res);
        }

        return Response.json({ error: "Unknown route " + url.pathname }, { status: 404 });
      } catch (err) {
        return Response.json({ error: (err as Error).message }, { status: 400 });
      }
    },
  });
}
