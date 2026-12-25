"use client";

import { useState } from "react";
import { CodeEditor } from "@/components/CodeEditor";

export function RegistryInspector({ content, source }: { content?: string; source: "preview" | "snapshot" }) {
  const [open, setOpen] = useState(false);
  if (!content) return <p className="muted">Artefact registry is not available for this legacy run.</p>;
  return <div className="stack">
    <div className="row spaceBetween" style={{ alignItems: "center" }}>
      <div>
        <h3>{source === "snapshot" ? "Artefact registry used by this run" : "Artefact registry preview"}</h3>
        <p className="muted">Read-only registry of the selected artefacts, their kinds, and locator hints.</p>
      </div>
      <button type="button" className="button secondary" onClick={() => setOpen((current) => !current)}>{open ? "Hide registry" : "Inspect registry"}</button>
    </div>
    {open ? <CodeEditor value={content} language="yaml" height="28rem" readOnly /> : null}
  </div>;
}
