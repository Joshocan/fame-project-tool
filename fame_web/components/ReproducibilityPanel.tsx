"use client";

import { useCallback, useEffect, useState } from "react";
import type { ManifestVerification, ReproducibilityManifest } from "@/lib/models";
import { CodeEditor } from "@/components/CodeEditor";

export function ReproducibilityPanel({ trustedModelId }: { trustedModelId: string }) {
  const [manifest, setManifest] = useState<ReproducibilityManifest>();
  const [verification, setVerification] = useState<ManifestVerification>();
  const [loading, setLoading] = useState(true);
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    setLoading(true);
    try {
      const response = await fetch(`/api/trusted-models/${trustedModelId}/manifest`, { cache: "no-store" });
      const payload = await response.json().catch(() => ({ error: "Unable to load manifest." })) as ReproducibilityManifest & { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to load manifest.");
      setManifest(payload); setError("");
    } catch (reason) { setError((reason as Error).message); } finally { setLoading(false); }
  }, [trustedModelId]);
  useEffect(() => { void load(); }, [load]);
  const verify = async () => {
    setVerifying(true); setError("");
    try {
      const response = await fetch(`/api/trusted-models/${trustedModelId}/verify`, { method: "POST" });
      const payload = await response.json().catch(() => ({ error: "Unable to verify snapshot." })) as ManifestVerification & { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to verify snapshot.");
      setVerification(payload);
    } catch (reason) { setError((reason as Error).message); } finally { setVerifying(false); }
  };
  return <section className="panel stack reproducibilityPanel">
    <div className="row spaceBetween" style={{ alignItems: "center" }}><div><p className="eyebrow">Reproducibility</p><h3>Evidence manifest</h3></div><div className="row"><button className="button ghost" type="button" onClick={() => void load()} disabled={loading}>Reload</button>{manifest ? <a className="button ghost" href={`/api/trusted-models/${trustedModelId}/manifest/download`}>Download manifest</a> : null}<button className="button" type="button" onClick={() => void verify()} disabled={verifying || !manifest}>{verifying ? "Verifying…" : "Verify snapshot"}</button></div></div>
    <p className="muted">Verifies saved model, validation, prompt, vocabulary, registry, and artefact snapshot hashes. It does not claim an LLM rerun will produce byte-identical output.</p>
    {error ? <p className="error">{error}</p> : null}
    {verification ? <div className={`notice ${verification.status === "intact" ? "success" : "warning"}`}><strong>{verification.status === "intact" ? "Snapshot intact" : verification.status === "changed" ? "Snapshot changed" : "Snapshot incomplete"}.</strong> Verified {new Date(verification.verifiedAt).toLocaleString()}.{verification.findings.length ? <ul className="list verificationFindings">{verification.findings.map((finding, index) => <li key={`${finding.path}-${index}`}><code>{finding.path}</code>: {finding.message}</li>)}</ul> : null}</div> : null}
    {loading ? <p className="muted">Loading manifest…</p> : manifest ? <div className="stack"><div className="manifestStats"><span>{manifest.evidence.artefacts.length} artefact snapshot{manifest.evidence.artefacts.length === 1 ? "" : "s"}</span><span>Validator v{manifest.validation.validatorVersion}</span><span>SHA-256 integrity records</span></div><CodeEditor value={JSON.stringify(manifest, null, 2)} language="json" height="30rem" readOnly /></div> : null}
  </section>;
}
