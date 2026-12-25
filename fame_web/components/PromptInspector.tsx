"use client";

import { useState } from "react";
import { CodeEditor } from "@/components/CodeEditor";

export type PromptInspection = {
  initial: string;
  iterative?: string;
  source: "template" | "snapshot";
};

export function PromptInspector({ inspection }: { inspection?: PromptInspection }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState<"initial" | "iterative">("initial");

  if (!inspection) return <p className="muted">Prompt content is not available for this legacy run.</p>;

  const hasIterative = Boolean(inspection.iterative);
  const value = active === "iterative" && inspection.iterative ? inspection.iterative : inspection.initial;
  const label = inspection.source === "snapshot" ? "Prompt snapshot used by this run" : "Pipeline prompt template";

  return (
    <div className="stack">
      <div className="row spaceBetween" style={{ alignItems: "center" }}>
        <div>
          <h3>{label}</h3>
          <p className="muted">
            {inspection.source === "snapshot"
              ? "Read-only evidence preserved when the run started."
              : "Read-only template."}
          </p>
        </div>
        <button type="button" className="button secondary" onClick={() => setOpen((current) => !current)}>
          {open ? "Hide prompt" : "Inspect prompt"}
        </button>
      </div>
      {open ? (
        <>
          {hasIterative ? (
            <div className="row tabs">
              <button type="button" className={`tab ${active === "initial" ? "active" : ""}`} onClick={() => setActive("initial")}>Initial</button>
              <button type="button" className={`tab ${active === "iterative" ? "active" : ""}`} onClick={() => setActive("iterative")}>Iterative refinement</button>
            </div>
          ) : null}
          <CodeEditor value={value} language="plaintext" height="28rem" readOnly />
        </>
      ) : null}
    </div>
  );
}
