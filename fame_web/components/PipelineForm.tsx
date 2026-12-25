"use client";

import Link from "next/link";
import type { Route } from "next";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { LlmRunConfig, PipelinePreset } from "@/lib/models";
import { PromptInspector, type PromptInspection } from "@/components/PromptInspector";
import { RegistryInspector } from "@/components/RegistryInspector";

type Props = {
  bundleId: string;
  presets: PipelinePreset[];
  promptTemplates: Record<string, PromptInspection>;
  registryPreview?: string;
  backHref?: string;
  backLabel?: string;
};

export function PipelineForm({ bundleId, presets, promptTemplates, registryPreview, backHref, backLabel }: Props) {
  const router = useRouter();
  const [pipelineId, setPipelineId] = useState<string>("rag-single");
  const [runCount, setRunCount] = useState(3);
  const [provider, setProvider] = useState<LlmRunConfig["provider"]>("anthropic");
  const [model, setModel] = useState("claude-sonnet-4-6");

  const modelOptionsForProvider: Record<LlmRunConfig["provider"], string[]> = {
    ollama:    ["gpt-oss:120b-cloud", "deepseek-v3.2:cloud", "deepseek-r1:cloud"],
    openai:    ["gpt-4.1", "gpt-4.1-mini", "gpt-4o"],
    anthropic: ["claude-opus-4-7", "claude-sonnet-4-6"],
    gemini:    ["gemini-2.5-pro", "gemini-2.5-flash"],
  };
  const [temperature, setTemperature] = useState(0.2);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function onSubmit(event: { preventDefault(): void }) {
    event.preventDefault();
    setSubmitting(true);
    setError("");

    const response = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bundleId,
        pipelineId,
        runCount,
        llm: { provider, model, temperature }
      })
    });

    if (!response.ok) {
      setSubmitting(false);
      setError("Failed to create run.");
      return;
    }

    const payload = (await response.json()) as { id: string };
    router.push(`/runs/${payload.id}`);
  }

  return (
    <form onSubmit={onSubmit} className="stack">
      <div className="grid">
        {presets.map((preset) => (
          <label key={preset.id} className={`card selectable ${pipelineId === preset.id ? "selected" : ""}`}>
            <div className="row">
              <input
                type="radio"
                name="pipeline"
                value={preset.id}
                checked={pipelineId === preset.id}
                onChange={() => setPipelineId(preset.id)}
              />
              <div>
                <strong>{preset.name}</strong>
                <p className="muted">{preset.description}</p>
              </div>
            </div>
          </label>
        ))}
      </div>

      <div className="panel">
        <PromptInspector inspection={promptTemplates[pipelineId]} />
      </div>

      <div className="panel">
        <RegistryInspector content={registryPreview} source="preview" />
      </div>

      <div className="panel stack">
        <div>
          <h3>Construction model</h3>
          <p className="muted">This choice is captured with the run and each candidate for provenance and reproducibility. API keys remain server-side.</p>
        </div>
        <div className="grid twoColumns">
          <label className="label" htmlFor="llm-provider">
            Provider
            <select
              id="llm-provider"
              className="input"
              value={provider}
              onChange={(event) => {
                const next = event.target.value as LlmRunConfig["provider"];
                setProvider(next);
                setModel(modelOptionsForProvider[next][0]);
              }}
            >
              <option value="ollama">Ollama — local or cloud</option>
              <option value="openai">OpenAI</option>
              <option value="anthropic">Anthropic</option>
              <option value="gemini">Google Gemini</option>
            </select>
          </label>
          <label className="label" htmlFor="llm-model">
            Model
            <select
              id="llm-model"
              className="input"
              value={model}
              onChange={(event) => setModel(event.target.value)}
              required
            >
              {modelOptionsForProvider[provider].map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
        </div>
        <label className="label" htmlFor="llm-temperature">
          Temperature ({temperature.toFixed(1)})
          <input
            id="llm-temperature"
            min={0}
            max={2}
            step={0.1}
            type="range"
            value={temperature}
            onChange={(event) => setTemperature(Number(event.target.value))}
          />
        </label>
      </div>

      <label className="label" htmlFor="run-count">
        Number of repeated runs
      </label>
      <input
        id="run-count"
        className="input small"
        min={1}
        max={10}
        type="number"
        value={runCount}
        onChange={(event) => setRunCount(Number(event.target.value))}
      />

      <div className="row spaceBetween" style={{ alignItems: "center" }}>
        {backHref ? (
          <Link href={backHref as Route} className="button secondary">
            {backLabel ?? "Back"}
          </Link>
        ) : <span />}
        <button type="submit" className="button primary" disabled={submitting}>
          {submitting ? "Preparing run..." : "Prepare data and create run"}
        </button>
      </div>
      {error ? <p className="error">{error}</p> : null}
    </form>
  );
}
