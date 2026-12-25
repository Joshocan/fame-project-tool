"use client";

import dynamic from "next/dynamic";

const MonacoDiffEditor = dynamic(
  () => import("@monaco-editor/react").then((module) => module.DiffEditor),
  { ssr: false, loading: () => <p className="muted">Loading comparison…</p> }
);

export function CodeDiffEditor({ original, modified }: { original: string; modified: string }) {
  return <MonacoDiffEditor height="34rem" language="json" theme="vs" original={original} modified={modified} options={{ readOnly: true, minimap: { enabled: false }, renderSideBySide: true, wordWrap: "on", scrollBeyondLastLine: false, automaticLayout: true }} />;
}
