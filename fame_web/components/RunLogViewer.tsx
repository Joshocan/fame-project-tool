"use client";

import { useEffect, useMemo, useState } from "react";

type Stream = "all" | "stdout" | "stderr" | "system";
type LogEntry = { t: number; s: Exclude<Stream, "all">; line: string };

export function RunLogViewer({ runId }: { runId: string }) {
  const [entries, setEntries] = useState<LogEntry[] | null>(null);
  const [error, setError] = useState("");
  const [stream, setStream] = useState<Stream>("all");

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/runs/${runId}/logs`, { cache: "no-store" })
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as { entries: LogEntry[] };
      })
      .then((payload) => { if (!cancelled) setEntries(payload.entries); })
      .catch((reason: Error) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, [runId]);

  const visible = useMemo(
    () => (entries ?? []).filter((entry) => stream === "all" || entry.s === stream),
    [entries, stream]
  );

  return (
    <div className="stack" id="run-logs">
      <div className="row spaceBetween" style={{ alignItems: "center" }}>
        <div>
          <h3>Full run log</h3>
          <p className="muted">Timestamped subprocess output. It is read-only and belongs to this run only.</p>
        </div>
        <label className="label" style={{ minWidth: "8rem" }}>
          Stream
          <select className="input" value={stream} onChange={(event) => setStream(event.target.value as Stream)}>
            <option value="all">All</option>
            <option value="stderr">Errors (stderr)</option>
            <option value="stdout">Output (stdout)</option>
            <option value="system">System</option>
          </select>
        </label>
      </div>
      {error ? <p className="error">Could not load the run log: {error}</p> : null}
      {entries === null && !error ? <p className="muted">Loading log…</p> : null}
      {entries?.length === 0 ? <p className="muted">No log has been written yet.</p> : null}
      {visible.length > 0 ? (
        <pre className="codeBlock" style={{ maxHeight: "38rem", overflow: "auto" }}>
          {visible.map((entry, index) => {
            const timestamp = entry.t ? new Date(entry.t).toLocaleTimeString() : "";
            return `[${timestamp || "log"}] ${entry.s}: ${entry.line}${entry.line.endsWith("\n") ? "" : "\n"}`;
          }).join("")}
        </pre>
      ) : entries && stream !== "all" ? <p className="muted">No {stream} entries in this log.</p> : null}
    </div>
  );
}
