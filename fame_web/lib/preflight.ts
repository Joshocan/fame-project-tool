import { getHealthReport, type Check } from "./health";
import type { LlmRunConfig, PipelinePreset } from "./models";

export type PreflightResult = {
  ok: boolean;
  failedChecks: Check[];
  reportFetchedAt: string;
};

/**
 * Applies the six generic health checks to the selected pipeline. Neo4j is
 * intentionally informational in Phase 2.1 because the runner does not write
 * to it yet.
 */
export async function checkRunPreflight(preset: PipelinePreset, llm?: LlmRunConfig): Promise<PreflightResult> {
  const report = await getHealthReport();
  const byName = new Map(report.checks.map((check) => [check.name, check]));
  const selected = llm ?? {
    provider: "anthropic" as const,
    model: "claude-sonnet-4-6",
    temperature: 0.2
  };
  const failures: Check[] = [];

  if (!selected.model.trim()) {
    failures.push({ name: "LLM model", ok: false, detail: "Select a model before starting the run." });
  }

  if (selected.provider === "ollama") {
    const ollama = byName.get("Ollama");
    if (!ollama?.ok) {
      failures.push(ollama ?? {
        name: "Ollama",
        ok: false,
        detail: "Ollama health check is unavailable."
      });
    }
  } else {
    const providerName = selected.provider === "anthropic" ? "Anthropic API key"
      : selected.provider === "gemini" ? "Gemini API key" : "OpenAI API key";
    const providerCheck = byName.get(providerName);
    if (!providerCheck?.ok) {
      failures.push(providerCheck ?? {
        name: providerName,
        ok: false,
        detail: `${providerName} health check is unavailable.`
      });
    }
  }

  if (preset.retrievalMode === "rag") {
    const chroma = byName.get("Chroma");
    if (!chroma?.ok) {
      failures.push(chroma ?? {
        name: "Chroma",
        ok: false,
        detail: "Chroma health check is unavailable."
      });
    }
  }

  return { ok: failures.length === 0, failedChecks: failures, reportFetchedAt: report.fetched_at };
}
