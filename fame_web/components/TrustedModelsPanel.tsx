"use client";

import Link from "next/link";
import type { Route } from "next";
import { useCallback, useEffect, useState } from "react";
import type { TrustedModelSummary } from "@/lib/models";

export function TrustedModelsPanel({ systemId }: { systemId: string }) {
  const [models, setModels] = useState<TrustedModelSummary[]>([]);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    try {
      const response = await fetch(`/api/systems/${systemId}/trusted-models`, { cache: "no-store" });
      const payload = await response.json().catch(() => ({ error: "Unable to load trusted models." })) as { trustedModels?: TrustedModelSummary[]; error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to load trusted models.");
      setModels(payload.trustedModels ?? []); setError("");
    } catch (reason) { setError((reason as Error).message); }
  }, [systemId]);
  useEffect(() => { void load(); }, [load]);
  return <section className="panel stack">
    <div className="row spaceBetween"><div><p className="eyebrow">Adopted snapshots</p><h3>Trusted models</h3></div><button className="button ghost" type="button" onClick={() => void load()}>Refresh</button></div>
    {error ? <p className="error">{error}</p> : null}
    {models.length === 0 ? <p className="muted">No trusted model yet. Validate a candidate, then promote it with a reviewer identity and rationale.</p> : <div className="trustedList">{models.map((model) => <article className="trustedCard" key={model.id}><div><strong>{model.displayName}</strong><p className="muted">Version {model.version} · promoted by {model.promotedBy} · {new Date(model.promotedAt).toLocaleString()}</p><p>{model.rationale}</p></div><Link className="button ghost" href={`/trusted-models/${model.id}` as Route}>Open snapshot</Link></article>)}</div>}
  </section>;
}
