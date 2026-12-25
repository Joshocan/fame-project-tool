import { NextResponse } from "next/server";
import { defaultPromptsForPipeline, PipelineError, runner, runWorkspaceDir } from "@/lib/python-runner";
import { getPipelinePreset } from "@/lib/pipelines";
import { checkRunPreflight } from "@/lib/preflight";
import { appendLlmCallLog, appendPreflightBlockedLog } from "@/lib/run-logger";
import {
  claimRunForExecution,
  getBundle,
  getRun,
  getSystem,
  getSystemFilesDir,
  updateRun
} from "@/lib/storage";
import { getVocabularyById } from "@/lib/vocabularies";
import { getDomain } from "@/lib/domains";
import { createCandidate } from "@/lib/candidates";
import type { RunRecord, WorkflowStep } from "@/lib/models";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

function initialSteps(): WorkflowStep[] {
  return [
    {
      key: "preprocessing",
      title: "Prepare run",
      status: "active",
      details: ["Preflight passed; preparing prompt, artefact registry, and vocabulary snapshot."]
    },
    {
      key: "construction",
      title: "Construct candidate models",
      status: "pending",
      details: []
    }
  ];
}

function withStep(
  steps: WorkflowStep[],
  key: WorkflowStep["key"],
  patch: Partial<WorkflowStep>
): WorkflowStep[] {
  return steps.map((step) => step.key === key ? { ...step, ...patch } : step);
}

function userSafeError(error: unknown): { message: string; exitCode?: number } {
  if (error instanceof PipelineError) {
    return { message: error.message, exitCode: error.context.exitCode };
  }
  return { message: "Pipeline execution failed. See the run logs for details." };
}

async function executeClaimedRun(run: RunRecord): Promise<void> {
  const bundle = await getBundle(run.bundleId);
  const systemId = bundle?.sourceType === "system" ? bundle.sourceId : undefined;
  const system = systemId ? await getSystem(systemId) : undefined;
  const preset = getPipelinePreset(run.pipelineId);

  // The route validates all of these before claiming the run. This guard keeps
  // the background task safe if storage changes between requests.
  if (!bundle || !system || !preset) {
    await updateRun(run.id, {
      status: "failed",
      errorMessage: "Run inputs are no longer available.",
      steps: withStep(run.steps, "preprocessing", { status: "failed", details: ["Run inputs are no longer available."] })
    });
    return;
  }

  const vocabulary = system.vocabularyId
    ? await getVocabularyById(system.vocabularyId)
    : undefined;

  const runningSteps = withStep(
    withStep(run.steps, "preprocessing", { status: "completed", details: ["Input snapshots prepared."] }),
    "construction",
    { status: "active", details: ["Python pipeline started."] }
  );
  await updateRun(run.id, { status: "running", steps: runningSteps });
  await appendLlmCallLog({
    runId: run.id,
    systemId: system.id,
    pipelineId: run.pipelineId,
    vocabularyId: system.vocabularyId,
    event: "started",
    at: new Date().toISOString()
  });

  try {
    const prompts = defaultPromptsForPipeline(run.pipelineId);
    const result = await runner.run({
      run,
      bundle,
      system,
      systemFilesDir: getSystemFilesDir(system.id),
      workspaceDir: runWorkspaceDir(run.id),
      promptPath: prompts.initial,
      iterPromptPath: prompts.iter,
      domain: getDomain(system.domainId)?.promptValue ?? vocabulary?.domain ?? "generic",
      onCandidateCompleted: async (completedCandidates) => {
        const totalCandidates = run.runCount;
        const now = new Date();
        const startedAt = run.progress?.startedAt ?? now.toISOString();
        const elapsedSeconds = Math.max(0, (now.getTime() - new Date(startedAt).getTime()) / 1000);
        const estimatedRemainingSeconds = completedCandidates > 0
          ? Math.ceil((elapsedSeconds / completedCandidates) * Math.max(0, totalCandidates - completedCandidates))
          : undefined;
        await updateRun(run.id, {
          progress: { totalCandidates, completedCandidates, startedAt, lastCandidateAt: now.toISOString(), estimatedRemainingSeconds },
          steps: withStep(runningSteps, "construction", {
            status: "active",
            details: [`Candidate output ${completedCandidates} of ${totalCandidates} completed.`]
          })
        });
      }
    });
    const candidates = await Promise.all(result.candidateOutputs.map((output, index) => createCandidate({
      runId: run.id,
      systemId: system.id,
      ordinal: index + 1,
      modelJson: output.modelJson,
      exitCode: result.exitCode,
      producer: {
        pipelinePresetId: run.pipelineId,
        llmProvider: output.llmProvider,
        llmModel: output.llmModel
      }
    })));

    await updateRun(run.id, {
      status: "completed",
      steps: withStep(runningSteps, "construction", {
        status: "completed",
        details: [`Python pipeline completed successfully; ${candidates.length} candidate model(s) stored.`]
      }),
      output: result.output,
      outputPath: result.outputPath,
      workspaceDir: result.workspaceDir,
      logsPath: `${result.workspaceDir}/logs.jsonl`,
      cliCommand: result.cliCommand,
      exitCode: result.exitCode,
      candidateCount: candidates.length,
      progress: {
        totalCandidates: run.runCount,
        completedCandidates: candidates.length,
        startedAt: run.progress?.startedAt ?? new Date().toISOString(),
        lastCandidateAt: new Date().toISOString(),
        estimatedRemainingSeconds: 0
      }
    });
    await appendLlmCallLog({
      runId: run.id,
      systemId: system.id,
      pipelineId: run.pipelineId,
      vocabularyId: system.vocabularyId,
      event: "completed",
      at: new Date().toISOString(),
      exitCode: result.exitCode
    });
  } catch (error) {
    const safeError = userSafeError(error);
    await updateRun(run.id, {
      status: "failed",
      steps: withStep(runningSteps, "construction", {
        status: "failed",
        details: [safeError.message]
      }),
      exitCode: safeError.exitCode,
      errorMessage: safeError.message,
      workspaceDir: runWorkspaceDir(run.id),
      logsPath: `${runWorkspaceDir(run.id)}/logs.jsonl`
    });
    await appendLlmCallLog({
      runId: run.id,
      systemId: system.id,
      pipelineId: run.pipelineId,
      vocabularyId: system.vocabularyId,
      event: "failed",
      at: new Date().toISOString(),
      exitCode: safeError.exitCode
    });
  }
}

export async function POST(
  _request: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const { id } = await params;
  const run = await getRun(id);
  if (!run) return NextResponse.json({ error: "Run not found." }, { status: 404 });

  const bundle = await getBundle(run.bundleId);
  if (!bundle) return NextResponse.json({ error: "Bundle not found." }, { status: 404 });
  if (bundle.sourceType !== "system" || !bundle.sourceId) {
    return NextResponse.json({ error: "Run bundle is not linked to a system." }, { status: 422 });
  }
  const system = await getSystem(bundle.sourceId);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) {
    return NextResponse.json({ error: "Restore this system before executing a run." }, { status: 409 });
  }
  if (system.files.length === 0) {
    return NextResponse.json({ error: "Upload at least one artefact before running." }, { status: 422 });
  }
  const preset = getPipelinePreset(run.pipelineId);
  if (!preset) return NextResponse.json({ error: "Pipeline preset not found." }, { status: 422 });
  if (system.vocabularyId) {
    const vocabulary = await getVocabularyById(system.vocabularyId);
    if (!vocabulary) {
      return NextResponse.json({ error: "Selected domain vocabulary was not found." }, { status: 422 });
    }
    if (vocabulary.domainId !== (system.domainId ?? "healthcare")) {
      return NextResponse.json({ error: "Selected vocabulary does not match the system domain." }, { status: 422 });
    }
  }

  const preflight = await checkRunPreflight(preset, run.llm);
  if (!preflight.ok) {
    await appendPreflightBlockedLog({
      runId: run.id,
      pipelineId: run.pipelineId,
      event: "preflight.blocked",
      at: new Date().toISOString(),
      failedChecks: preflight.failedChecks.map((check) => ({ name: check.name, detail: check.detail }))
    });
    return NextResponse.json({
      error: "Run preflight failed.",
      failedChecks: preflight.failedChecks,
      diagnosticsUrl: "/diagnostics"
    }, { status: 503 });
  }

  const claimed = await claimRunForExecution(id, initialSteps());
  if (claimed === undefined) return NextResponse.json({ error: "Run not found." }, { status: 404 });
  if (claimed === "busy") {
    return NextResponse.json({ error: "Run has already been started." }, { status: 409 });
  }

  // Local Phase 2 execution: start the durable subprocess work after returning
  // the response. Hosted deployments should move this function to a job worker.
  void executeClaimedRun(claimed).catch(async () => {
    await updateRun(claimed.id, {
      status: "failed",
      steps: withStep(claimed.steps, "preprocessing", {
        status: "failed",
        details: ["Unable to initialise pipeline execution."]
      }),
      errorMessage: "Unable to initialise pipeline execution."
    });
  });
  return NextResponse.json({ ok: true, runId: claimed.id, status: claimed.status });
}
