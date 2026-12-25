"use client";

import { useEffect, useState } from "react";
import { RunRecord } from "@/lib/models";
import { PromptInspector, type PromptInspection } from "@/components/PromptInspector";
import { RunLogViewer } from "@/components/RunLogViewer";
import { RegistryInspector } from "@/components/RegistryInspector";

const tabs = ["summary", "prompt", "registry", "logs", "raw", "validation", "graph"] as const;
type Tab = (typeof tabs)[number];

export function RunTabs({ run, promptSnapshot, registrySnapshot }: { run: RunRecord; promptSnapshot?: PromptInspection; registrySnapshot?: string }) {
  const [active, setActive] = useState<Tab>("summary");

  useEffect(() => {
    const selectLogTab = () => { if (window.location.hash === "#run-logs") setActive("logs"); };
    selectLogTab();
    window.addEventListener("hashchange", selectLogTab);
    return () => window.removeEventListener("hashchange", selectLogTab);
  }, []);

  return (
    <div className="stack">
      <div className="row tabs">
        {tabs.map((tab) => (
          <button
            key={tab}
            type="button"
            className={`tab ${active === tab ? "active" : ""}`}
            onClick={() => setActive(tab)}
            id={tab === "logs" ? "run-logs-tab" : undefined}
          >
            {tab}
          </button>
        ))}
      </div>

      {active === "summary" ? (
        <div className="panel">
          <h3>Run summary</h3>
          <ul className="list">
            <li>Status: {run.status}</li>
            <li>Pipeline preset: {run.pipelineId}</li>
            <li>LLM: {run.llm ? `${run.llm.provider} / ${run.llm.model} (temperature ${run.llm.temperature})` : "Ollama / legacy run"}</li>
            <li>Repeated runs requested: {run.runCount}</li>
            <li>Candidate models created: {run.candidateCount ?? 0}</li>
            <li>Created: {new Date(run.createdAt).toLocaleString()}</li>
          </ul>
        </div>
      ) : null}

      {active === "prompt" ? (
        <div className="panel">
          <PromptInspector inspection={promptSnapshot} />
        </div>
      ) : null}

      {active === "registry" ? <div className="panel"><RegistryInspector content={registrySnapshot} source="snapshot" /></div> : null}

      {active === "logs" ? <div className="panel"><RunLogViewer runId={run.id} /></div> : null}

      {active === "raw" ? (
        <div className="panel">
          <h3>Raw JSON model</h3>
          <pre className="codeBlock">
            {JSON.stringify(run.output ?? { message: "No output yet." }, null, 2)}
          </pre>
        </div>
      ) : null}

      {active === "validation" ? (
        <div className="panel">
          <h3>Validation</h3>
          <pre className="codeBlock">
            {JSON.stringify(run.validation ?? { message: "No validation result yet." }, null, 2)}
          </pre>
        </div>
      ) : null}

      {active === "graph" ? (
        <div className="panel">
          <h3>Run graph preview</h3>
          <p className="muted">
            {run.graphExport?.note ?? "This is a run-level preview. Neo4j projection is planned for Phase 3."}
          </p>
          <div className="graphPlaceholder">
            {run.output?.nodes.map((node) => (
              <div key={node.id} className="graphNode">
                <strong>{node.name}</strong>
                <span>{node.type}</span>
              </div>
            )) ?? "No run graph data is available yet."}
          </div>
        </div>
      ) : null}
    </div>
  );
}
