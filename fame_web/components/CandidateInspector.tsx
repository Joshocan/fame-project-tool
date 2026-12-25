"use client";

import Ajv from "ajv";
import { Background, Controls, MiniMap, ReactFlow } from "@xyflow/react";
import { useMemo, useState } from "react";
import type { CandidateRecord, ValidationFinding } from "@/lib/models";
import { CodeEditor } from "@/components/CodeEditor";
import { CodeDiffEditor } from "@/components/CodeDiffEditor";
import { collectProvenance, modelToGraph, prepareForDiff, type DiffOptions, type ProvenanceRow } from "@/lib/model-inspector";
import { systemModelSchema } from "@/lib/system-model-schema";

type InspectorTab = "json" | "graph" | "provenance" | "diff";

const inspectorTabs: Array<{ id: InspectorTab; label: string }> = [
  { id: "json", label: "JSON" }, { id: "graph", label: "Graph" }, { id: "provenance", label: "Provenance" }, { id: "diff", label: "Diff" }
];

const defaultDiffOptions: DiffOptions = { descriptions: true, scope: true, attributes: true, interfaces: true, constraints: true, provenance: true };

function pretty(value: unknown) { return JSON.stringify(value, null, 2); }
export type ComparisonTarget = { id: string; displayName: string; subtitle: string; source: "candidate" | "trusted" };
type ComparisonModel = { modelJson: Record<string, unknown>; displayName: string };

type ArtefactEntry = { id: string; filename: string; fileId?: string };

export function CandidateInspector({ candidate: initialCandidate, comparisons, artefacts, systemId, canValidate = true }: { candidate: CandidateRecord; comparisons: ComparisonTarget[]; artefacts: ArtefactEntry[]; systemId: string; canValidate?: boolean }) {
  const [candidate, setCandidate] = useState(initialCandidate);
  const [tab, setTab] = useState<InspectorTab>("json");
  const [comparisonId, setComparisonId] = useState("");
  const [comparison, setComparison] = useState<ComparisonModel | undefined>();
  const [comparisonError, setComparisonError] = useState("");
  const [options, setOptions] = useState<DiffOptions>(defaultDiffOptions);

  const json = useMemo(() => pretty(candidate.modelJson), [candidate.modelJson]);
  const schemaResult = useMemo(() => {
    const validate = new Ajv({ allErrors: true }).compile(systemModelSchema);
    const valid = validate(candidate.modelJson);
    return { valid: Boolean(valid), errors: (validate.errors ?? []).map((error) => `${error.instancePath || "document"} ${error.message ?? "is invalid"}`) };
  }, [candidate.modelJson]);
  const graph = useMemo(() => modelToGraph(candidate.modelJson), [candidate.modelJson]);
  const provenance = useMemo(() => collectProvenance(candidate.modelJson), [candidate.modelJson]);
  const artefactMap = useMemo(() => new Map(artefacts.map((artefact) => [artefact.id, artefact])), [artefacts]);
  // Bucket the persisted provenance findings by (elementId, artefactId) so each
  // row can render its own status chip and error/warning list. Findings without
  // an artefactId (e.g. missing-locator on an unknown artefact) become row-less
  // and are shown in the general validation panel above.
  const findingsByRow = useMemo(() => {
    const byRow = new Map<string, ValidationFinding[]>();
    const provenanceCheck = candidate.validation?.checks.find((item) => item.key === "provenance");
    for (const finding of provenanceCheck?.findings ?? []) {
      if (!finding.elementId || !finding.artefactId) continue;
      const key = `${finding.elementId}::${finding.artefactId}`;
      const list = byRow.get(key) ?? [];
      list.push(finding);
      byRow.set(key, list);
    }
    return byRow;
  }, [candidate.validation]);

  const chooseComparison = async (id: string) => {
    setComparisonId(id);
    setComparison(undefined);
    setComparisonError("");
    if (!id) return;
    try {
      const target = comparisons.find((item) => item.id === id);
      const response = await fetch(target?.source === "trusted" ? `/api/trusted-models/${id}` : `/api/candidates/${id}`, { cache: "no-store" });
      const payload = await response.json().catch(() => ({ error: "Unable to load comparison model." })) as ComparisonModel & { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to load comparison model.");
      setComparison(payload);
    } catch (error) { setComparisonError((error as Error).message); }
  };

  const leftDiff = useMemo(() => pretty(prepareForDiff(comparison?.modelJson ?? {}, options)), [comparison, options]);
  const rightDiff = useMemo(() => pretty(prepareForDiff(candidate.modelJson, options)), [candidate.modelJson, options]);

  return <section className="panel stack candidateInspector">
    <div className="row spaceBetween" style={{ alignItems: "end" }}>
      <div>
        <p className="eyebrow">Read-only model inspector</p>
        <h3>{candidate.displayName}</h3>
      </div>
      <p className="muted">{canValidate ? "Candidate source is immutable" : "Trusted snapshot is immutable"}</p>
    </div>
    <CandidateValidationPanel candidate={candidate} onUpdated={setCandidate} canValidate={canValidate} />
    {canValidate ? <PromotionPanel candidate={candidate} onPromoted={() => setCandidate((current) => ({ ...current, status: "trusted" }))} /> : null}
    <ShortlistEvidencePanel candidate={candidate} />
    <div className="tabs" role="tablist" aria-label="Candidate inspector views">
      {inspectorTabs.map((item) => <button key={item.id} className={`tab ${tab === item.id ? "active" : ""}`} role="tab" aria-selected={tab === item.id} type="button" onClick={() => setTab(item.id)}>{item.label}</button>)}
    </div>

    {tab === "json" ? <div className="stack">
      <div className={schemaResult.valid ? "notice success" : "notice warning"}>
        {schemaResult.valid ? "Passes the structural inspector schema." : `Schema preflight found ${schemaResult.errors.length} issue${schemaResult.errors.length === 1 ? "" : "s"}. Full semantic validation is delivered in Phase 2.5.`}
      </div>
      {!schemaResult.valid ? <ul className="list schemaErrors">{schemaResult.errors.slice(0, 12).map((error) => <li key={error}>{error}</li>)}</ul> : null}
      <CodeEditor value={json} language="json" height="36rem" readOnly />
    </div> : null}

    {tab === "graph" ? <div className="stack">
      <p className="muted">Containment, exposed interfaces, interface exchanges, constraints, and explicit relationships are rendered from the model JSON. Use the controls to fit, zoom, and pan.</p>
      {graph.warning ? <p className="notice warning">{graph.warning}</p> : null}
      <div className="modelGraph">
        <ReactFlow nodes={graph.nodes} edges={graph.edges} fitView nodesDraggable={false} nodesConnectable={false} elementsSelectable>
          <MiniMap /><Controls /><Background gap={16} />
        </ReactFlow>
      </div>
    </div> : null}

    {tab === "provenance" ? <div className="stack">
      <p className="muted">Each row is evidence cited by a model element. Chip colour reflects the last validation run: <span className="chip passed">green</span> = resolvable and excerpt matched; <span className="chip warning">amber</span> = resolved with warnings (e.g., locator hint mismatch); <span className="chip failed">red</span> = validation error (e.g., excerpt not found at the cited locator). Grey means no validation has been run yet — use the Validate button above.</p>
      {provenance.length === 0
        ? <p className="notice warning">No provenance links were found in this candidate.</p>
        : <div className="provenanceList">
          {provenance.map((row) => {
            const artefact = artefactMap.get(row.artefact);
            const findings = findingsByRow.get(`${row.elementId}::${row.artefact}`) ?? [];
            const hasValidation = Boolean(candidate.validation);
            return <ProvenanceRowCard
              key={`${row.elementId}-${row.artefact}-${row.linkIndex}`}
              row={row}
              artefact={artefact}
              systemId={systemId}
              findings={findings}
              hasValidation={hasValidation}
            />;
          })}
        </div>}
    </div> : null}

    {tab === "diff" ? <div className="stack">
      <p className="muted">Compare this immutable model with a candidate or trusted snapshot from the same system.</p>
      <label className="field"><span>Compare against</span><select className="input" value={comparisonId} onChange={(event) => void chooseComparison(event.target.value)}><option value="">Choose a model…</option>{comparisons.map((item) => <option value={item.id} key={`${item.source}-${item.id}`}>{item.displayName} · {item.subtitle}</option>)}</select></label>
      <fieldset className="diffOptions"><legend>Optional elements to include</legend>{(Object.keys(options) as Array<keyof DiffOptions>).map((key) => <label key={key}><input type="checkbox" checked={options[key]} onChange={(event) => setOptions((current) => ({ ...current, [key]: event.target.checked }))} /> {key.replace(/([A-Z])/g, " $1")}</label>)}</fieldset>
      {comparisonError ? <p className="error">{comparisonError}</p> : null}
      {comparison ? <div className="stack"><p className="muted">Left: {comparison.displayName}. Right: {candidate.displayName}.</p><CodeDiffEditor original={leftDiff} modified={rightDiff} /></div> : <p className="notice">Select a comparison candidate to open the side-by-side diff.</p>}
    </div> : null}
  </section>;
}

function rowStatus(findings: ValidationFinding[], hasValidation: boolean): "passed" | "warning" | "failed" | "pending" {
  if (!hasValidation) return "pending";
  if (findings.some((finding) => finding.severity === "error")) return "failed";
  if (findings.some((finding) => finding.severity === "warning")) return "warning";
  return "passed";
}

function ProvenanceRowCard({ row, artefact, systemId, findings, hasValidation }: {
  row: ProvenanceRow;
  artefact: ArtefactEntry | undefined;
  systemId: string;
  findings: ValidationFinding[];
  hasValidation: boolean;
}) {
  const [showRegion, setShowRegion] = useState(false);
  const [regionState, setRegionState] = useState<{ loading: boolean; ok?: boolean; region?: string; reason?: string }>({ loading: false });
  const status = rowStatus(findings, hasValidation);
  const canViewRegion = Boolean(artefact?.fileId && row.locatorKind && row.locatorValue !== undefined);

  const toggleRegion = async () => {
    const next = !showRegion;
    setShowRegion(next);
    if (!next || regionState.region !== undefined || regionState.reason !== undefined || !canViewRegion) return;
    setRegionState({ loading: true });
    try {
      const params = new URLSearchParams({ locatorKind: row.locatorKind!, locatorValue: row.locatorValue ?? "" });
      const response = await fetch(`/api/systems/${systemId}/files/${artefact!.fileId}/content?${params.toString()}`, { cache: "no-store" });
      const payload = await response.json() as { ok?: boolean; region?: string; reason?: string; error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Failed to fetch region.");
      setRegionState({ loading: false, ok: payload.ok !== false, region: payload.region, reason: payload.reason });
    } catch (error) {
      setRegionState({ loading: false, ok: false, reason: (error as Error).message });
    }
  };

  return <article className="provenanceRow">
    <div className="row spaceBetween" style={{ alignItems: "center" }}>
      <div><strong>{row.elementName}</strong><span className={`provenanceRole ${row.role}`}>{row.role}</span></div>
      <span className={`chip ${status}`} title={findings.map((finding) => `${finding.code}: ${finding.message}`).join("\n") || (hasValidation ? "No issues found for this link." : "Not yet validated.")}>{status === "pending" ? "not validated" : status}</span>
    </div>
    <p>
      <code>{row.artefact}</code>
      {artefact ? ` · ${artefact.filename}` : " · artefact not present in the current registry"}
      {row.locatorKind ? ` · ${row.locatorKind}: ${row.locatorValue}` : " · locator missing"}
    </p>
    <blockquote>{row.excerpt}</blockquote>
    {findings.length > 0 ? <ul className="list validationFindings">
      {findings.map((finding, index) => <li key={`${finding.code}-${index}`} className={finding.severity}><code>{finding.code}</code>: {finding.message}</li>)}
    </ul> : null}
    {canViewRegion ? <div className="stack" style={{ marginTop: "0.5rem" }}>
      <button className="button ghost" type="button" onClick={() => void toggleRegion()}>{showRegion ? "Hide region" : "View region in artefact"}</button>
      {showRegion ? <div className="regionPanel">
        {regionState.loading ? <p className="muted">Resolving region…</p> : null}
        {!regionState.loading && regionState.ok === false ? <p className="notice warning">Could not resolve the locator: {regionState.reason ?? "unknown reason"}.</p> : null}
        {!regionState.loading && regionState.ok !== false && typeof regionState.region === "string" ? <RegionView region={regionState.region} excerpt={row.excerpt} /> : null}
      </div> : null}
    </div> : null}
  </article>;
}

function RegionView({ region, excerpt }: { region: string; excerpt: string }) {
  // Highlight the first occurrence of the excerpt inside the resolved region,
  // matching the same whitespace-normalised comparison the validator uses.
  const normalize = (value: string) => value.replace(/\s+/g, " ").trim();
  const needle = normalize(excerpt);
  const haystack = normalize(region);
  const hit = needle && haystack.includes(needle);
  const rawHit = excerpt && region.includes(excerpt) ? region.indexOf(excerpt) : -1;
  if (rawHit >= 0) {
    return <pre className="regionText">{region.slice(0, rawHit)}<mark>{excerpt}</mark>{region.slice(rawHit + excerpt.length)}</pre>;
  }
  return <div className="stack">
    {!hit ? <p className="notice warning">The excerpt does not appear verbatim in the resolved region (whitespace normalised).</p> : <p className="muted">Excerpt matches the region after whitespace normalisation, but character positions differ.</p>}
    <pre className="regionText">{region}</pre>
  </div>;
}

function CandidateValidationPanel({ candidate, onUpdated, canValidate }: { candidate: CandidateRecord; onUpdated: (candidate: CandidateRecord) => void; canValidate: boolean }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const validation = candidate.validation;
  const validate = async () => {
    setWorking(true); setError("");
    try {
      const response = await fetch(`/api/candidates/${candidate.id}/validate`, { method: "POST" });
      const payload = await response.json().catch(() => ({ error: "Unable to validate candidate." })) as CandidateRecord & { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to validate candidate.");
      onUpdated(payload);
    } catch (reason) { setError((reason as Error).message); } finally { setWorking(false); }
  };
  return <div className="validationPanel stack">
    <div className="row spaceBetween" style={{ alignItems: "center" }}>
      <div><strong>Authoritative validation</strong><p className="muted">Runs deterministic structural, provenance, and corroboration checks against the immutable run evidence.</p></div>
      {canValidate ? <button className="button" type="button" disabled={working || candidate.status === "trusted" || candidate.status === "rejected"} onClick={() => void validate()}>{working ? "Validating…" : validation ? "Revalidate" : "Validate candidate"}</button> : null}
    </div>
    {error ? <p className="error">{error}</p> : null}
    {validation ? <div className="stack">
      <p className={`notice ${validation.status === "failed" ? "warning" : validation.status === "passed" ? "success" : ""}`}><strong>{validation.status === "passed" ? "Validation passed" : validation.status === "warning" ? "Validation passed with warnings" : "Validation failed"}.</strong> {validation.errorCount} error{validation.errorCount === 1 ? "" : "s"}, {validation.warningCount} warning{validation.warningCount === 1 ? "" : "s"}. Validated {new Date(validation.validatedAt).toLocaleString()}.</p>
      <div className="validationChecks">{validation.checks.map((item) => <details key={item.key} open={item.status === "failed"}><summary><span className={`checkStatus ${item.status}`}>{item.status.replace("_", " ")}</span> <strong>{item.label}</strong> — {item.summary}</summary>{item.findings.length ? <ul className="list validationFindings">{item.findings.map((finding, index) => <li key={`${finding.code}-${index}`} className={finding.severity}><code>{finding.code}</code>: {finding.message}{finding.elementId ? ` (${finding.elementId})` : ""}</li>)}</ul> : null}</details>)}</div>
    </div> : <p className="muted">No persisted validation report yet. The JSON tab’s schema preflight is informational only.</p>}
  </div>;
}

function PromotionPanel({ candidate, onPromoted }: { candidate: CandidateRecord; onPromoted: () => void }) {
  const eligible = candidate.status === "validated" && candidate.validation && candidate.validation.status !== "failed";
  const [reviewer, setReviewer] = useState("");
  const [rationale, setRationale] = useState("");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const [trustedUrl, setTrustedUrl] = useState("");
  if (!eligible && candidate.status !== "trusted") return null;
  const promote = async () => {
    setWorking(true); setError("");
    try {
      const response = await fetch(`/api/candidates/${candidate.id}/promote`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ promotedBy: reviewer, rationale }) });
      const payload = await response.json().catch(() => ({ error: "Unable to promote candidate." })) as { id?: string; error?: string };
      if (!response.ok || !payload.id) throw new Error(payload.error ?? "Unable to promote candidate.");
      setTrustedUrl(`/trusted-models/${payload.id}`); onPromoted();
    } catch (reason) { setError((reason as Error).message); } finally { setWorking(false); }
  };
  return <div className="promotionPanel stack">
    <div><strong>Human adoption</strong><p className="muted">Promotion creates a separate, immutable trusted snapshot with the validation result and run evidence.</p></div>
    {candidate.status === "trusted" ? <p className="notice success">This candidate has been promoted to a trusted model. {trustedUrl ? <a href={trustedUrl}>Open trusted snapshot.</a> : null}</p> : <>
      <label className="field"><span>Reviewer identity</span><input className="input" value={reviewer} onChange={(event) => setReviewer(event.target.value)} placeholder="Your name or review identity" /></label>
      <label className="field"><span>Promotion rationale</span><textarea className="input promotionRationale" value={rationale} onChange={(event) => setRationale(event.target.value)} placeholder="Why is this validated candidate appropriate to adopt as trusted?" /></label>
      <div className="row"><button className="button" type="button" disabled={working || !reviewer.trim() || !rationale.trim()} onClick={() => void promote()}>{working ? "Creating trusted snapshot…" : "Promote to trusted"}</button><span className="muted">The trusted snapshot is write-once.</span></div>
      {error ? <p className="error">{error}</p> : null}
    </>}
  </div>;
}

function ShortlistEvidencePanel({ candidate }: { candidate: CandidateRecord }) {
  const decision = candidate.shortlistDecision;
  if (!decision) return null;
  const score = candidate.proxyScoreDetails;
  return <div className="shortlistEvidence stack">
    <div><strong>Shortlist decision</strong><p className="muted">{decision.selected ? "Selected" : "Not selected"} using {decision.strategy.replaceAll("_", " ")} on {new Date(decision.appliedAt).toLocaleString()}. {candidate.shortlistRank ? `Rank ${candidate.shortlistRank} of ${decision.candidatePoolSize}.` : ""}</p></div>
    {score ? <div className="scoreBreakdown"><span>Proxy <strong>{candidate.proxyScore?.toFixed(3) ?? "—"}</strong></span><span>Evidence <strong>{score.evidence.evidenceScore.toFixed(3)}</strong></span><span>Consensus <strong>{score.consensus.applicable ? score.consensus.consensusScore.toFixed(3) : "N/A"}</strong></span><span>Trace coverage <strong>{(score.evidence.tracePresentRate * 100).toFixed(0)}%</strong></span></div> : <p className="muted">This strategy uses generator order or a manual reviewer selection; no proxy score was calculated.</p>}
  </div>;
}
