"use client";

import { useState } from "react";
import type { CandidateValidationCheck } from "@/lib/models";

export function InstanceConformancePanel({ trustedModelId }: { trustedModelId: string }) {
  const [check, setCheck] = useState<CandidateValidationCheck>();
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const run = async () => {
    setWorking(true); setError("");
    try {
      const response = await fetch(`/api/trusted-models/${trustedModelId}/instance-conformance`, { method: "POST" });
      const payload = await response.json().catch(() => ({ error: "Unable to run instance conformance." })) as { check?: CandidateValidationCheck; error?: string };
      if (!response.ok || !payload.check) throw new Error(payload.error ?? "Unable to run instance conformance.");
      setCheck(payload.check);
    } catch (reason) { setError((reason as Error).message); } finally { setWorking(false); }
  };
  return <section className="panel stack"><div className="row spaceBetween" style={{ alignItems: "center" }}><div><p className="eyebrow">Ongoing assurance</p><h3>Trusted-model instance conformance</h3></div><button className="button" type="button" disabled={working} onClick={() => void run()}>{working ? "Checking…" : "Check current instance sets"}</button></div><p className="muted">This checks current enabled instance sets against the immutable trusted snapshot. It records no trust-status change; failures require human review and a new candidate version.</p>{error ? <p className="error">{error}</p> : null}{check ? <div className={`notice ${check.status === "failed" ? "warning" : check.status === "passed" ? "success" : ""}`}><strong>{check.label}: {check.status.replace("_", " ")}.</strong> {check.summary}{check.findings.length ? <ul className="list verificationFindings">{check.findings.map((finding, index) => <li key={`${finding.code}-${index}`}><code>{finding.code}</code>: {finding.message}</li>)}</ul> : null}</div> : null}</section>;
}
