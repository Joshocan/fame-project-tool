"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { InstanceSetRecord } from "@/lib/models";
import { CodeEditor } from "@/components/CodeEditor";

export function InstanceSetsPanel({ systemId }: { systemId: string }) {
  const [sets, setSets] = useState<InstanceSetRecord[]>([]);
  const [targets, setTargets] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [editing, setEditing] = useState<InstanceSetRecord>();
  const [editorTargets, setEditorTargets] = useState("");
  const [saving, setSaving] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const load = useCallback(async () => {
    const response = await fetch(`/api/systems/${systemId}/instance-sets`, { cache: "no-store" });
    const payload = await response.json().catch(() => ({ instanceSets: [] })) as { instanceSets?: InstanceSetRecord[]; error?: string };
    if (response.ok) { setSets(payload.instanceSets ?? []); setError(""); } else setError(payload.error ?? "Unable to load instance sets.");
  }, [systemId]);
  useEffect(() => { void load(); }, [load]);
  const upload = async (file: File) => {
    setUploading(true); setError("");
    try {
      const form = new FormData(); form.append("file", file); form.append("targetConceptIds", targets); form.append("includeInValidation", "true");
      const response = await fetch(`/api/systems/${systemId}/instance-sets`, { method: "POST", body: form });
      const payload = await response.json().catch(() => ({ error: "Unable to upload instance set." })) as { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to upload instance set.");
      setTargets(""); await load();
    } catch (reason) { setError((reason as Error).message); } finally { setUploading(false); if (fileRef.current) fileRef.current.value = ""; }
  };
  const save = async () => {
    if (!editing) return;
    setSaving(true); setError("");
    try {
      const response = await fetch(`/api/systems/${systemId}/instance-sets/${editing.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: editing.content, targetConceptIds: editorTargets, includeInValidation: editing.includeInValidation }) });
      const payload = await response.json().catch(() => ({ error: "Unable to save instance set." })) as InstanceSetRecord & { error?: string };
      if (!response.ok) throw new Error(payload.error ?? "Unable to save instance set.");
      setEditing(undefined); await load();
    } catch (reason) { setError((reason as Error).message); } finally { setSaving(false); }
  };
  return <div className="stack">
    <section className="panel stack"><div><p className="eyebrow">Step 2.10 · Concrete conformance evidence</p><h3>Instance sets</h3><p className="muted">Upload JSON, YAML, or CSV examples and associate them with Core Metamodel DataConcept IDs. Enabled sets are checked during candidate validation.</p></div><div className="row" style={{ flexWrap: "wrap" }}><input className="input" style={{ minWidth: "18rem", flex: 1 }} value={targets} onChange={(event) => setTargets(event.target.value)} placeholder="Target DataConcept ID(s), comma-separated" /><input ref={fileRef} className="input" type="file" accept=".json,.yaml,.yml,.csv" onChange={(event) => { const file = event.target.files?.[0]; if (file) void upload(file); }} /></div>{uploading ? <p className="muted">Uploading instance set…</p> : null}{error ? <p className="error">{error}</p> : null}</section>
    <section className="panel stack"><div className="row spaceBetween"><h3>Associated instance sets</h3><button className="button ghost" type="button" onClick={() => void load()}>Refresh</button></div>{sets.length === 0 ? <p className="muted">No instance sets yet. Add representative records before candidate validation.</p> : <div className="instanceSetList">{sets.map((set) => <article className="instanceSetCard" key={set.id}><div><strong>{set.displayName}</strong><p className="muted">{set.format.toUpperCase()} · targets: {set.targetConceptIds.join(", ") || "not set"} · {set.includeInValidation ? "included in validation" : "excluded"}</p></div><button className="button ghost" type="button" onClick={() => { setEditing(set); setEditorTargets(set.targetConceptIds.join(", ")); }}>View / Edit</button></article>)}</div>}</section>
    {editing ? <section className="panel stack"><div className="row spaceBetween"><div><p className="eyebrow">Instance set editor</p><h3>{editing.displayName}</h3></div><button className="button ghost" type="button" onClick={() => setEditing(undefined)}>Close</button></div><label className="field"><span>Target DataConcept ID(s)</span><input className="input" value={editorTargets} onChange={(event) => setEditorTargets(event.target.value)} /></label><label className="row" style={{ gap: "0.45rem" }}><input type="checkbox" checked={editing.includeInValidation} onChange={(event) => setEditing((current) => current ? { ...current, includeInValidation: event.target.checked } : current)} /> Include in candidate validation</label><CodeEditor value={editing.content} language={editing.format === "yaml" ? "yaml" : editing.format} height="28rem" onChange={(content) => setEditing((current) => current ? { ...current, content } : current)} /><div className="row"><button className="button" type="button" disabled={saving} onClick={() => void save()}>{saving ? "Saving…" : "Save instance set"}</button></div></section> : null}
  </div>;
}
