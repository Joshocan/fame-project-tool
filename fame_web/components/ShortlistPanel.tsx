"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { CandidateSummary, ShortlistStrategy } from "@/lib/models";

const strategies: Array<{ value: Extract<ShortlistStrategy, "first" | "top_by_proxy" | "manual">; label: string; help: string }> = [
  { value: "top_by_proxy", label: "Top by proxy", help: "Rank Core Metamodel candidates by frozen artefact evidence and agreement with peer candidates." },
  { value: "first", label: "First produced", help: "Use deterministic generator order; useful as a transparent baseline or fallback." },
  { value: "manual", label: "Manual", help: "Choose the candidates to send to validation." }
];

export function ShortlistPanel({
  systemId,
  selectedCandidateIds,
  onApplied
}: {
  systemId: string;
  selectedCandidateIds: string[];
  onApplied: () => void;
}) {
  const [candidates, setCandidates] = useState<CandidateSummary[]>([]);
  const [strategy, setStrategy] = useState<Extract<ShortlistStrategy, "first" | "top_by_proxy" | "manual">>("top_by_proxy");
  const [topK, setTopK] = useState(1);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    const response = await fetch(`/api/systems/${systemId}/candidates`, { cache: "no-store" });
    const payload = await response.json().catch(() => ({ candidates: [] })) as { candidates?: CandidateSummary[] };
    if (response.ok) setCandidates(payload.candidates ?? []);
  }, [systemId]);
  useEffect(() => { void load(); }, [load]);
  const eligible = useMemo(() => candidates.filter((candidate) => candidate.exitCode === 0 && (candidate.status === "produced" || candidate.status === "shortlisted")), [candidates]);
  const selectedEligible = useMemo(() => eligible.filter((candidate) => selectedCandidateIds.includes(candidate.id)), [eligible, selectedCandidateIds]);
  const scope = selectedEligible.length ? selectedEligible : eligible;
  useEffect(() => { setTopK((current) => Math.max(1, Math.min(current, Math.max(scope.length, 1)))); }, [scope.length]);
  const apply = async () => {
    setWorking(true); setError(""); setMessage("");
    try {
      const candidateIds = selectedEligible.map((candidate) => candidate.id);
      const response = await fetch(`/api/systems/${systemId}/shortlist`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ strategy, topK, candidateIds: candidateIds.length ? candidateIds : undefined }) });
      const payload = await response.json().catch(() => ({ error: "Unable to apply shortlist." })) as { shortlisted?: number; error?: string; strategy?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to apply shortlist.");
      setMessage(`${payload.shortlisted ?? 0} candidate${payload.shortlisted === 1 ? "" : "s"} shortlisted using ${payload.strategy?.replaceAll("_", " ") ?? strategy}.`);
      await load();
      onApplied();
    } catch (reason) { setError((reason as Error).message); } finally { setWorking(false); }
  };
  const strategyInfo = strategies.find((item) => item.value === strategy)!;
  return <section className="panel stack shortlistPanel">
    <div><p className="eyebrow">Step 2.8 · Triage before validation</p><h3>Shortlist candidates</h3><p className="muted">Shortlisting prioritizes review; it is not a validity or trust decision.</p></div>
    {!eligible.length ? <p className="notice">No produced candidates are available. Candidates already validated, repaired, rejected, or trusted are not re-shortlisted.</p> : <>
      <label className="field"><span>Strategy</span><select className="input" value={strategy} onChange={(event) => setStrategy(event.target.value as typeof strategy)}>{strategies.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}</select></label>
      <p className="muted">{strategyInfo.help}</p>
      {strategy !== "manual" ? <label className="field"><span>Keep top candidates</span><input className="input shortlistCount" type="number" min="1" max={scope.length} value={topK} onChange={(event) => setTopK(Math.max(1, Math.min(scope.length, Number(event.target.value) || 1)))} /></label> : <p className="muted">Use the checkboxes in the candidate table to choose the manual shortlist.</p>}
      <div className="row"><button className="button" type="button" disabled={working || (strategy === "manual" && !selectedEligible.length)} onClick={() => void apply()}>{working ? "Applying shortlist…" : selectedEligible.length ? `Shortlist selected (${selectedEligible.length})` : "Apply shortlist"}</button><span className="muted">{selectedEligible.length ? `${selectedEligible.length} selected candidate${selectedEligible.length === 1 ? "" : "s"} in scope` : `${eligible.length} eligible candidate${eligible.length === 1 ? "" : "s"}`}</span></div>
    </>}
    {error ? <p className="error">{error}</p> : null}{message ? <p className="notice success">{message}</p> : null}
  </section>;
}
