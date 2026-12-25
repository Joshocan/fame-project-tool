"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import type { RunRecord } from "@/lib/models";

const activeStatuses = new Set<RunRecord["status"]>(["preprocessing", "running", "validating"]);

function formatDuration(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  return remainder ? `${minutes}m ${remainder}s` : `${minutes}m`;
}

export function RunExecutor({ initialRun }: { initialRun: RunRecord }) {
  const router = useRouter();
  const [run, setRun] = useState(initialRun);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [diagnosticsUrl, setDiagnosticsUrl] = useState<string | null>(null);
  const [rootCause, setRootCause] = useState<string | null>(null);

  useEffect(() => setRun(initialRun), [initialRun]);

  useEffect(() => {
    if (!activeStatuses.has(run.status)) return;
    const poll = async () => {
      const response = await fetch(`/api/runs/${run.id}`, { cache: "no-store" });
      if (!response.ok) return;
      const next = await response.json() as RunRecord;
      setRun(next);
      router.refresh();
    };
    const timer = window.setInterval(() => void poll(), 1500);
    return () => window.clearInterval(timer);
  }, [router, run.id, run.status]);

  useEffect(() => {
    if (run.status !== "failed") return;
    let cancelled = false;
    fetch(`/api/runs/${run.id}/logs`, { cache: "no-store" })
      .then(async (response) => response.ok ? (await response.json()) as { entries: Array<{ s: string; line: string }> } : { entries: [] })
      .then(({ entries }) => {
        const errorLines = entries.flatMap((entry) => entry.s === "stderr" || /\bERROR\b/i.test(entry.line)
          ? entry.line.split("\n").filter((line) => /\bERROR\b|No chunks\.json|Traceback|Exception:/i.test(line))
          : []);
        const actionable = errorLines.find((line) => /No chunks\.json|unstructured is required/i.test(line)) ?? errorLines[0];
        if (!cancelled && actionable) setRootCause(actionable.trim());
      })
      .catch(() => { /* Full logs remain available when the endpoint recovers. */ });
    return () => { cancelled = true; };
  }, [run.id, run.status]);

  async function execute() {
    setSubmitting(true);
    setError(null);
    setDiagnosticsUrl(null);
    const response = await fetch(`/api/runs/${run.id}/execute`, { method: "POST" });
    const payload = await response.json().catch(() => ({ error: "Unable to start run." })) as {
      error?: string;
      diagnosticsUrl?: string;
      failedChecks?: Array<{ name: string; detail: string }>;
    };
    if (!response.ok) {
      const details = payload.failedChecks?.map((check) => `${check.name}: ${check.detail}`).join(" ");
      setError([payload.error ?? "Unable to start run.", details].filter(Boolean).join(" "));
      setDiagnosticsUrl(payload.diagnosticsUrl ?? null);
      setSubmitting(false);
      return;
    }
    setRun((current) => ({ ...current, status: "preprocessing" }));
    setSubmitting(false);
    router.refresh();
  }

  const isActive = activeStatuses.has(run.status);

  return (
    <section className="panel stack">
      <div className="row" style={{ justifyContent: "space-between", gap: "1rem" }}>
        <div>
          <p className="eyebrow">Pipeline execution</p>
          <h3>{isActive ? "Pipeline is running" : "Ready to execute"}</h3>
        </div>
        {run.status === "created" ? (
          <button className="button primary" type="button" disabled={submitting} onClick={() => void execute()}>
            {submitting ? "Starting…" : "Run pipeline"}
          </button>
        ) : null}
      </div>

      <p className="muted">Current status: {run.status}</p>
      {run.progress ? (
        <div className="stack" aria-live="polite" style={{ gap: "0.4rem" }}>
          <div className="row spaceBetween" style={{ alignItems: "center" }}>
            <strong>Candidate outputs: {run.progress.completedCandidates} / {run.progress.totalCandidates}</strong>
            {run.status !== "completed" && run.progress.completedCandidates > 0 && run.progress.completedCandidates < run.progress.totalCandidates && run.progress.estimatedRemainingSeconds !== undefined ? (
              <span className="muted">Estimated remaining: ~{formatDuration(run.progress.estimatedRemainingSeconds)}</span>
            ) : null}
          </div>
          <progress
            value={run.progress.completedCandidates}
            max={run.progress.totalCandidates}
            style={{ width: "100%", height: "0.8rem" }}
            aria-label={`${run.progress.completedCandidates} of ${run.progress.totalCandidates} candidate outputs completed`}
          />
          <p className="muted" style={{ fontSize: "0.82rem" }}>
            Progress is recorded when a candidate output is written. The remaining time is a rolling estimate and may vary with model response time or retries.
          </p>
        </div>
      ) : null}
      {run.steps.length > 0 ? (
        <ul className="list">
          {run.steps.map((step) => (
            <li key={step.key}>
              <strong>{step.title}</strong>: {step.status}
              {step.details.map((detail) => <div className="muted" key={detail}>{detail}</div>)}
            </li>
          ))}
        </ul>
      ) : null}
      {run.errorMessage ? <p className="error">{run.errorMessage}</p> : null}
      {run.status === "failed" ? (
        <div className="panel stack" style={{ borderColor: "var(--error)" }}>
          <div>
            <strong>Why this run failed</strong>
            <p className="error">{rootCause ?? "Reading the subprocess log for the underlying failure…"}</p>
          </div>
          <a className="button secondary" href="#run-logs">View full log</a>
        </div>
      ) : null}
      {error ? <p className="error">{error}</p> : null}
      {diagnosticsUrl ? <a className="button ghost" href={diagnosticsUrl}>Open diagnostics</a> : null}
    </section>
  );
}
