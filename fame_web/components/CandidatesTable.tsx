"use client";

import Link from "next/link";
import type { Route } from "next";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { CandidateStatus, CandidateSummary } from "@/lib/models";
import { CandidateStatusBadge } from "@/components/CandidateStatusBadge";

const statuses: Array<CandidateStatus | "all"> = ["all", "produced", "shortlisted", "validated", "needs_repair", "rejected", "trusted"];

export function CandidatesTable({
  systemId,
  selectedIds,
  onSelectionChange,
  refreshToken,
  onCandidatesChanged
}: {
  systemId: string;
  selectedIds: string[];
  onSelectionChange: (ids: string[]) => void;
  refreshToken: number;
  onCandidatesChanged: () => void;
}) {
  const [candidates, setCandidates] = useState<CandidateSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<CandidateStatus | "all">("all");
  const [query, setQuery] = useState("");
  const [validating, setValidating] = useState(false);
  const [actionMessage, setActionMessage] = useState("");

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`/api/systems/${systemId}/candidates`, { cache: "no-store" });
      const payload = await response.json().catch(() => ({ error: "Unable to load candidates." })) as {
        candidates?: CandidateSummary[];
        error?: string;
      };
      if (!response.ok) throw new Error(payload.error ?? "Unable to load candidates.");
      setCandidates(payload.candidates ?? []);
      setError("");
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setLoading(false);
    }
  }, [systemId]);

  useEffect(() => { void refresh(); }, [refresh, refreshToken]);
  useEffect(() => {
    const timer = window.setInterval(() => void refresh(), 2500);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const visible = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    return candidates.filter((candidate) => {
      if (status !== "all" && candidate.status !== status) return false;
      if (!normalized) return true;
      return [candidate.displayName, candidate.runId, candidate.producer.llmModel, candidate.producer.pipelinePresetId]
        .some((value) => value.toLowerCase().includes(normalized));
    });
  }, [candidates, query, status]);

  const visibleIds = visible.map((candidate) => candidate.id);
  const allVisibleSelected = visibleIds.length > 0 && visibleIds.every((id) => selectedIds.includes(id));
  const validatableSelected = candidates.filter((candidate) => selectedIds.includes(candidate.id) && candidate.status !== "trusted" && candidate.status !== "rejected");
  const toggle = (id: string, checked: boolean) => onSelectionChange(checked ? [...new Set([...selectedIds, id])] : selectedIds.filter((current) => current !== id));
  const toggleVisible = (checked: boolean) => onSelectionChange(checked ? [...new Set([...selectedIds, ...visibleIds])] : selectedIds.filter((id) => !visibleIds.includes(id)));
  const validateSelected = async () => {
    setValidating(true); setActionMessage("");
    try {
      const response = await fetch(`/api/systems/${systemId}/candidates/validate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ candidateIds: validatableSelected.map((candidate) => candidate.id) }) });
      const payload = await response.json().catch(() => ({ error: "Unable to validate candidates." })) as { processed?: string[]; skipped?: Array<{ reason: string }>; error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to validate candidates.");
      setActionMessage(`${payload.processed?.length ?? 0} candidate${payload.processed?.length === 1 ? "" : "s"} validated.${payload.skipped?.length ? ` ${payload.skipped.length} skipped.` : ""}`);
      onSelectionChange([]);
      onCandidatesChanged();
      await refresh();
    } catch (reason) { setError((reason as Error).message); } finally { setValidating(false); }
  };

  if (loading) return <div className="panel"><p className="muted">Loading candidates…</p></div>;

  return (
    <div className="panel stack">
      <div className="row spaceBetween">
        <div>
          <p className="eyebrow">Candidate models</p>
          <h3>{candidates.length} candidate{candidates.length === 1 ? "" : "s"}</h3>
        </div>
        <button className="button ghost" type="button" onClick={() => void refresh()}>Refresh</button>
      </div>
      <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
        <input className="input" style={{ minWidth: "16rem", flex: 1 }} placeholder="Search candidate, model, pipeline, or run" value={query} onChange={(event) => setQuery(event.target.value)} />
        <select className="input" value={status} onChange={(event) => setStatus(event.target.value as CandidateStatus | "all") }>
          {statuses.map((value) => <option key={value} value={value}>{value === "all" ? "All statuses" : value.replace("_", " ")}</option>)}
        </select>
      </div>
      <div className="row spaceBetween" style={{ alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
        <label className="row muted" style={{ gap: "0.4rem" }}>
          <input type="checkbox" checked={allVisibleSelected} onChange={(event) => toggleVisible(event.target.checked)} />
          Select visible
        </label>
        <div className="row" style={{ gap: "0.5rem", alignItems: "center" }}>
          <span className="muted">{selectedIds.length} selected</span>
          <button className="button secondary" type="button" disabled={!validatableSelected.length || validating} onClick={() => void validateSelected()}>
            {validating ? "Validating…" : `Validate selected${validatableSelected.length ? ` (${validatableSelected.length})` : ""}`}
          </button>
          {selectedIds.length ? <button className="button ghost" type="button" onClick={() => onSelectionChange([])}>Clear</button> : null}
        </div>
      </div>
      {error ? <p className="error">{error}</p> : null}
      {actionMessage ? <p className="notice success">{actionMessage}</p> : null}
      {visible.length === 0 ? (
        <p className="muted">{candidates.length === 0 ? "No candidates yet. Run a pipeline to generate candidate SystemModels." : "No candidates match these filters."}</p>
      ) : (
        <div style={{ overflowX: "auto" }}>
          <table className="candidatesTable">
            <thead><tr><th>Select</th><th>Candidate</th><th>Run</th><th>LLM model</th><th>Pipeline</th><th>Produced</th><th>Exit</th><th>Proxy score</th><th>Rank</th><th>Status</th><th /></tr></thead>
            <tbody>{visible.map((candidate) => (
              <tr key={candidate.id}>
                <td><input type="checkbox" aria-label={`Select ${candidate.displayName}`} checked={selectedIds.includes(candidate.id)} onChange={(event) => toggle(candidate.id, event.target.checked)} /></td>
                <td><strong>{candidate.displayName}</strong></td>
                <td><Link href={`/runs/${candidate.runId}`}>{candidate.runId.slice(0, 8)}</Link></td>
                <td>{candidate.producer.llmModel}</td>
                <td>{candidate.producer.pipelinePresetId}</td>
                <td>{new Date(candidate.producedAt).toLocaleString()}</td>
                <td style={{ color: candidate.exitCode === 0 ? "var(--success)" : "var(--error)" }}>{candidate.exitCode}</td>
                <td>{candidate.proxyScore === undefined ? "—" : candidate.proxyScore.toFixed(3)}</td>
                <td>{candidate.shortlistRank ?? "—"}</td>
                <td><CandidateStatusBadge status={candidate.status} /></td>
                <td><div className="row" style={{ gap: "0.4rem" }}><StatusActionMenu candidate={candidate} onChanged={async () => { onCandidatesChanged(); await refresh(); }} /><Link className="button ghost" href={`/candidates/${candidate.id}` as Route}>View details</Link></div></td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}

const statusActions: Partial<Record<CandidateStatus, Array<{ status: CandidateStatus; label: string }>>> = {
  produced: [{ status: "shortlisted", label: "Shortlist" }, { status: "rejected", label: "Reject" }],
  shortlisted: [{ status: "produced", label: "Return to produced" }, { status: "rejected", label: "Reject" }],
  validated: [{ status: "rejected", label: "Reject" }],
  needs_repair: [{ status: "rejected", label: "Reject" }],
  rejected: [{ status: "produced", label: "Restore to produced" }]
};

function StatusActionMenu({ candidate, onChanged }: { candidate: CandidateSummary; onChanged: () => Promise<void> }) {
  const actions = statusActions[candidate.status] ?? [];
  const [nextStatus, setNextStatus] = useState<CandidateStatus | "">("");
  const [rationale, setRationale] = useState("");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  if (!actions.length) return <span className="muted">Locked</span>;
  const needsRationale = nextStatus === "rejected" || candidate.status === "rejected";
  const apply = async () => {
    if (!nextStatus) return;
    setWorking(true); setError("");
    try {
      const response = await fetch(`/api/candidates/${candidate.id}/status`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: nextStatus, rationale })
      });
      const payload = await response.json().catch(() => ({ error: "Unable to update candidate status." })) as { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to update candidate status.");
      setNextStatus(""); setRationale("");
      await onChanged();
    } catch (reason) { setError((reason as Error).message); } finally { setWorking(false); }
  };
  return <details className="statusActions">
    <summary>Change status</summary>
    <div className="stack" style={{ minWidth: "15rem", marginTop: "0.5rem" }}>
      <select className="input" value={nextStatus} onChange={(event) => setNextStatus(event.target.value as CandidateStatus | "") }>
        <option value="">Choose action…</option>
        {actions.map((action) => <option key={action.status} value={action.status}>{action.label}</option>)}
      </select>
      {needsRationale ? <textarea className="input" value={rationale} placeholder="Reason (required)" rows={2} onChange={(event) => setRationale(event.target.value)} /> : null}
      <button className="button secondary" type="button" disabled={!nextStatus || working || (needsRationale && !rationale.trim())} onClick={() => void apply()}>{working ? "Updating…" : "Confirm"}</button>
      {error ? <p className="error">{error}</p> : null}
    </div>
  </details>;
}
