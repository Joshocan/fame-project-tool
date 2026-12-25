"use client";

import dynamic from "next/dynamic";
import type { OnMount } from "@monaco-editor/react";

const MonacoEditor = dynamic(
  () => import("@monaco-editor/react").then((module) => module.default),
  { ssr: false, loading: () => <p className="muted">Loading editor…</p> }
);

export function CodeEditor({
  value,
  language,
  height = "26rem",
  readOnly,
  onChange,
  onMount
}: {
  value: string;
  language: string;
  height?: string;
  readOnly?: boolean;
  onChange?: (value: string) => void;
  onMount?: OnMount;
}) {
  return (
    <MonacoEditor
      height={height}
      language={language}
      value={value}
      onChange={(next) => onChange?.(next ?? "")}
      onMount={onMount}
      theme="vs"
      options={{
        readOnly,
        minimap: { enabled: false },
        wordWrap: "on",
        scrollBeyondLastLine: false,
        fontSize: 13,
        automaticLayout: true
      }}
    />
  );
}
