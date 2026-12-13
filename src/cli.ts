#!/usr/bin/env bun
import { readFile, writeFile } from "node:fs/promises";
import { basename } from "node:path";
import { parseArgs } from "node:util";
import { ensureLeanBinary, parseTheoremTarget, verifyLeanCandidate } from "./checker";
import { analyzeConstantTime, extractRustToLean } from "./extract";
import { liftOpenGoalToLemma, runProve } from "./prover";
import { refuteTheorem } from "./refuter";
import { inspectNextSubgoal, runRepoProve } from "./repo";
import { startServer } from "./server";

function parseBackend(raw?: string): "hf-job" | "hf-endpoint" | "local" {
  if (raw === "local") return "local";
  if (raw === "hf-endpoint") return "hf-endpoint";
  return "hf-job";
}

function usage(): never {
  console.error([
    "Usage:",
    "  mycelium check   <file.lean> --theorem <name> [--json]",
    "  mycelium refute  <file.lean> --theorem <name> [--json]",
    "  mycelium split   <file.lean> --theorem <name> [--json]",
    "  mycelium next    <file.lean> --theorem <name> [--json]",
    "  mycelium prove   <file.lean> --theorem <name> [--budget 3] [--candidates 4] [--backend hf-job|hf-endpoint|local] [--flavor h200] [--local-model <id>] [--endpoint-url <url>] [--write] [--out <file>] [--json]",
    "  mycelium repo    <dir-or-file> [--budget 3] [--candidates 4] [--backend hf-job|hf-endpoint|local] [--flavor h200] [--local-model <id>] [--endpoint-url <url>] [--dry-run] [--write] [--json]",
    "  mycelium extract <file.rs> [--fn <name>] [--mode nat|bitvec] [--out <file.lean>] [--json]",
    "  mycelium ct      <file.rs> [--fn <name>] [--secret <v1,v2>] [--json]",
    "  mycelium serve   [--port 8420]",
  ].join("\n"));
  process.exit(1);
}

async function main() {
  const args = process.argv.slice(2);
  const command = args[0];
  if (!command || command === "-h" || command === "--help") usage();

  if (command === "serve") {
    const { values } = parseArgs({
      args: args.slice(1),
      options: { port: { type: "string", default: "8420" } },
    });
    const srv = startServer(Number(values.port));
    console.log("✓ Mycelium L4 HTTP server listening on http://localhost:" + srv.port);
    return;
  }

  const { values, positionals } = parseArgs({
    args: args.slice(1),
    allowPositionals: true,
    options: {
      theorem: { type: "string" },
      fn: { type: "string" },
      secret: { type: "string" },
      mode: { type: "string", default: "nat" },
      budget: { type: "string", default: "3" },
      candidates: { type: "string", default: "4" },
      backend: { type: "string", default: "hf-job" },
      flavor: { type: "string", default: "h200" },
      "base-model-id": { type: "string", default: "Qwen/Qwen2.5-Coder-7B-Instruct" },
      "adapter-id": { type: "string", default: "nullxgery/mycelium-lean4-grpo-v3" },
      "local-model": { type: "string" },
      "endpoint-url": { type: "string" },
      "skip-refute": { type: "boolean", default: false },
      "dry-run": { type: "boolean", default: false },
      write: { type: "boolean", default: false },
      out: { type: "string" },
      json: { type: "boolean", default: false },
    },
  });

  const targetPath = positionals[0];
  if (!targetPath) usage();

  if (command === "extract") {
    const rustSrc = await readFile(targetPath, "utf8");
    const mode = values.mode === "bitvec" ? "bitvec" : "nat";
    const res = await extractRustToLean(rustSrc, {
      fnFilter: values.fn,
      mode,
      verifyTypecheck: true,
    });

    if (values.out) {
      await writeFile(values.out, res.leanCode, "utf8");
    }

    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.log(
        "→ extract    " + basename(targetPath) + "  (" + res.structsCount + " struct(s), " +
          res.functionsCount + " fn(s), mode=" + res.mode +
          ", lean4=" + (res.typechecked ? "ok" : "error") + ")",
      );
      if (values.out) {
        console.log("→ wrote      Lean 4 spec to " + values.out);
      } else {
        console.log("\n" + res.leanCode.trimEnd());
      }
      if (!res.typechecked && res.diagnostics) {
        console.error("\nLean 4 diagnostics:\n" + res.diagnostics);
      }
    }
    process.exit(res.typechecked ? 0 : 1);
  }

  if (command === "ct") {
    const rustSrc = await readFile(targetPath, "utf8");
    const secretVars = values.secret
      ? values.secret.split(",").map((s) => s.trim()).filter(Boolean)
      : undefined;
    const res = analyzeConstantTime(rustSrc, {
      fnFilter: values.fn,
      secretVars,
    });

    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      for (const rep of res.reports) {
        if (rep.ok) {
          const secLabel = rep.secrets.length > 0 ? rep.secrets.join(", ") : "none";
          console.log("✓ Constant-Time  " + rep.name + "  (secrets: " + secLabel + " · 0 violations)");
        } else {
          console.log("✗ CT Violation   " + rep.name + "  (" + rep.violations.length + " issue(s))");
          for (const v of rep.violations) {
            console.log("  [" + v.rule + "] line " + v.line + ": " + v.message);
            console.log("         code: " + v.snippet);
            console.log("         fix : " + v.remediation);
          }
        }
      }
    }
    process.exit(res.ok ? 0 : 2);
  }

  if (command === "repo") {
    const backend = parseBackend(values.backend);
    const res = await runRepoProve({
      targetPath,
      budgetRounds: Number(values.budget),
      candidatesPerRound: Number(values.candidates),
      backend,
      baseModelId: values["base-model-id"],
      adapterId: values["local-model"] ?? values["adapter-id"],
      endpointUrl: values["endpoint-url"],
      flavor: values.flavor,
      skipRefute: values["skip-refute"],
      dryRun: values["dry-run"],
      write: values.write,
      streamLogs: !values.json,
      onProgress: values.json ? undefined : (msg) => console.log(msg),
    });

    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else if (values["dry-run"]) {
      console.log("→ repo plan  " + res.totalObligations + " obligation(s) across " + res.filesScanned + " file(s)");
      res.items.forEach((item, idx) => {
        const deps = item.dependsOn.length > 0 ? "  [after: " + item.dependsOn.join(", ") + "]" : "";
        console.log("  " + (idx + 1) + ". " + item.id + deps);
      });
    } else {
      console.log(
        "\n=== REPO SUMMARY (" + res.elapsed_s.toFixed(2) + "s) ===\n" +
          "  Proved: " + res.proved + "/" + res.totalObligations +
          " | False: " + res.falsified +
          " | Stuck: " + res.stuck +
          " | Skipped: " + res.skipped,
      );
    }

    if (res.falsified > 0) process.exit(2);
    if (!values["dry-run"] && (res.stuck > 0 || res.skipped > 0)) process.exit(3);
    process.exit(0);
  }

  if (!values.theorem) usage();
  const source = await readFile(targetPath, "utf8");

  if (command === "check") {
    const leanBin = await ensureLeanBinary();
    const target = parseTheoremTarget(source, values.theorem);
    const res = await verifyLeanCandidate(leanBin, source, target.signature, target.prefixCode);
    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else if (res.ok) {
      console.log("✓ Proved     " + target.name + "  (0 sorry · 0 axioms · 0 native_decide)");
    } else {
      console.log("✗ Rejected   " + target.name + "  [" + res.status + "]");
      console.log(res.diagnostics);
    }
    process.exit(res.ok ? 0 : 1);
  }

  if (command === "refute") {
    const leanBin = await ensureLeanBinary();
    const target = parseTheoremTarget(source, values.theorem);
    const res = await refuteTheorem(leanBin, target);
    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else if (res.falsified) {
      console.log("✗ False      " + target.name + "  counterexample: " + res.counterexample);
    } else {
      console.log("? Unrefuted  " + target.name + "  (" + res.reason + ")");
    }
    process.exit(res.falsified ? 2 : 0);
  }

  if (command === "split") {
    const leanBin = await ensureLeanBinary();
    const target = parseTheoremTarget(source, values.theorem);
    const stripped = source.replace(/\bsorry\b/g, "skip");
    const chk = await verifyLeanCandidate(leanBin, stripped, target.signature, target.prefixCode);
    const lifted: string[] = [];
    for (let i = 0; i < chk.openGoals.length; i++) {
      const sig = await liftOpenGoalToLemma(leanBin, target.prefixCode, chk.openGoals[i], i + 1);
      if (sig) lifted.push(sig);
    }
    if (values.json) {
      console.log(JSON.stringify({ theorem: target.name, openGoals: chk.openGoals, liftedSubgoals: lifted }, null, 2));
    } else {
      console.log("→ split      " + target.name + " (" + chk.openGoals.length + " open goal(s), " + lifted.length + " lifted)");
      for (const sig of lifted) {
        console.log("  + " + sig);
      }
    }
    process.exit(0);
  }

  if (command === "next") {
    const res = await inspectNextSubgoal(source, values.theorem);
    if (values.json) {
      console.log(JSON.stringify(res, null, 2));
    } else if (res.status === "ok") {
      console.log("✓ Complete   " + res.theorem + "  (0 remaining subgoals)");
    } else {
      console.log("→ next       " + res.theorem + "  [" + res.status + "] (" + res.openGoals.length + " open subgoal(s))");
      for (const g of res.openGoals) {
        console.log("\n" + g);
      }
      if (res.liftedSubgoals.length > 0) {
        console.log("\n→ lifted subgoal signatures:");
        for (const sig of res.liftedSubgoals) {
          console.log("  + " + sig);
        }
      }
    }
    process.exit(res.status === "ok" ? 0 : 1);
  }

  if (command === "prove") {
    const backend = parseBackend(values.backend);
    const modelLabel = values["local-model"] ?? values["adapter-id"];
    if (!values.json) {
      console.log("→ planning   target `" + values.theorem + "` in " + basename(targetPath));
      const targetDesc =
        backend === "hf-job"
          ? "hf-job:" + values.flavor
          : backend === "local"
            ? "local:" + (values["endpoint-url"] ?? process.env.MYCELIUM_LOCAL_URL ?? "http://127.0.0.1:8080/v1")
            : backend;
      console.log(
        "→ exploring  " + values.candidates + " candidates/round · budget=" + values.budget +
          " · backend=" + targetDesc + " · model=" + modelLabel,
      );
    }

    const outcome = await runProve({
      sourceCode: source,
      theoremName: values.theorem,
      budgetRounds: Number(values.budget),
      candidatesPerRound: Number(values.candidates),
      backend,
      baseModelId: values["base-model-id"],
      adapterId: values["adapter-id"],
      localModel: values["local-model"],
      endpointUrl: values["endpoint-url"],
      flavor: values.flavor,
      skipRefute: values["skip-refute"],
      streamLogs: !values.json,
    });

    if (values.json) {
      console.log(JSON.stringify(outcome, null, 2));
    } else if (outcome.outcome === "Proved") {
      if (outcome.helper_lemmas && outcome.helper_lemmas.length > 0) {
        console.log("→ decomposed " + outcome.helper_lemmas.length + " verified helper theorem(s)");
      }
      console.log("→ checking   lean 4.14.0 · 0 sorry · 0 axioms · 0 native_decide");
      console.log(
        "✓ Proved     " + outcome.theorem + "  (" + outcome.elapsed_s.toFixed(2) + "s, " + outcome.candidates_checked + " checked)",
      );
      if (outcome.verified_code) {
        if (values.write) {
          await writeFile(targetPath, outcome.verified_code + "\n", "utf8");
          console.log("→ wrote      verified proof to " + targetPath);
        } else if (values.out) {
          await writeFile(values.out, outcome.verified_code + "\n", "utf8");
          console.log("→ wrote      verified proof to " + values.out);
        } else {
          console.log("\n" + outcome.verified_code);
        }
      }
    } else if (outcome.outcome === "False") {
      console.log("✗ False      " + outcome.theorem + "  (" + outcome.elapsed_s.toFixed(2) + "s)");
      console.log("  counterexample: " + outcome.counterexample);
    } else {
      console.log(
        "? Stuck      " + outcome.theorem + "  (" + outcome.elapsed_s.toFixed(2) + "s, " + outcome.candidates_checked + " checked)",
      );
      if (outcome.open_goals && outcome.open_goals.length > 0) {
        console.log("  open subgoals:");
        for (const g of outcome.open_goals) {
          console.log("    " + g);
        }
      }
      console.log("  diagnostics:\n" + outcome.diagnostics);
    }

    if (outcome.outcome === "Proved") process.exit(0);
    if (outcome.outcome === "False") process.exit(2);
    process.exit(3);
  }

  usage();
}

main().catch((err) => {
  console.error("Error: " + (err as Error).message);
  process.exit(1);
});
