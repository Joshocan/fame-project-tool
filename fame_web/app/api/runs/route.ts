import { NextRequest, NextResponse } from "next/server";
import { getPipelinePreset } from "@/lib/pipelines";
import { createRun, getBundle } from "@/lib/storage";
import type { LlmRunConfig } from "@/lib/models";

export async function POST(request: NextRequest) {
  const body = (await request.json()) as {
    bundleId?: string;
    pipelineId?: string;
    runCount?: number;
    llm?: Partial<LlmRunConfig>;
  };

  if (!body.bundleId || !body.pipelineId) {
    return NextResponse.json(
      { error: "bundleId and pipelineId are required." },
      { status: 400 }
    );
  }

  const bundle = await getBundle(body.bundleId);
  if (!bundle) {
    return NextResponse.json({ error: "Bundle not found." }, { status: 404 });
  }

  if (!getPipelinePreset(body.pipelineId)) {
    return NextResponse.json({ error: "Pipeline preset not found." }, { status: 404 });
  }

  const provider = body.llm?.provider ?? "anthropic";
  const model = body.llm?.model?.trim() ?? (provider === "anthropic" ? "claude-sonnet-4-6" : "");
  const temperature = body.llm?.temperature ?? 0.2;
  const SUPPORTED_PROVIDERS = new Set(["ollama", "openai", "anthropic", "gemini"]);
  if (!SUPPORTED_PROVIDERS.has(provider) || !model || !Number.isFinite(temperature) || temperature < 0 || temperature > 2) {
    return NextResponse.json({ error: "Choose a supported provider, model, and temperature." }, { status: 400 });
  }

  // Runs are created with no workflow steps and status "created".
  // Phase 2 wires the execute route that populates status/steps as the
  // spawned Python pipeline progresses. Until then the run is a passive
  // record.
  const run = await createRun({
    bundleId: bundle.id,
    pipelineId: body.pipelineId,
    runCount: body.runCount ?? 3,
    llm: { provider, model, temperature },
    status: "created",
    steps: [],
  });

  return NextResponse.json({ id: run.id });
}
