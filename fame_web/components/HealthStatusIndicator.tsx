"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { Check, HealthReport } from "@/lib/health";

function Dot({ ok }: { ok: boolean }) {
  return (
    <span
      style={{
        width: "0.55rem",
        height: "0.55rem",
        borderRadius: "50%",
        display: "inline-block",
        backgroundColor: ok ? "var(--success, #1e8c45)" : "var(--error, #d63b34)",
        marginRight: "0.5rem",
        flexShrink: 0,
      }}
    />
  );
}

export function HealthStatusIndicator() {
  const [report, setReport] = useState<HealthReport | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const fetchIt = async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        if (!res.ok || cancelled) return;
        const data = (await res.json()) as HealthReport;
        if (!cancelled) setReport(data);
      } catch {
        /* keep the last known state */
      }
    };
    fetchIt();
    const t = setInterval(fetchIt, 60_000);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, []);

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    const handler = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target?.closest("[data-health-indicator]")) setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  const checks = report?.checks ?? [];
  const healthy = checks.filter((c) => c.ok).length;
  const anyFailing = checks.some((c) => !c.ok);
  const dotColor =
    !checks.length
      ? "var(--muted, #999)"
      : anyFailing
        ? "var(--error, #d63b34)"
        : "var(--success, #1e8c45)";

  return (
    <div data-health-indicator style={{ position: "relative" }}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-haspopup="true"
        aria-expanded={open}
        title={
          checks.length
            ? anyFailing
              ? `${healthy}/${checks.length} healthy`
              : `all ${checks.length} healthy`
            : "loading…"
        }
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.45rem",
          padding: "0.32rem 0.65rem",
          background: "transparent",
          border: "1px solid var(--border, rgba(0,0,0,0.16))",
          borderRadius: "0.4rem",
          cursor: "pointer",
          fontSize: "0.8rem",
          fontFamily: "inherit",
          color: "inherit",
        }}
      >
        <span
          style={{
            width: "0.6rem",
            height: "0.6rem",
            borderRadius: "50%",
            backgroundColor: dotColor,
            display: "inline-block",
          }}
        />
        <span>{checks.length ? `${healthy}/${checks.length}` : "…"}</span>
      </button>

      {open ? (
        <div
          role="menu"
          style={{
            position: "absolute",
            top: "calc(100% + 0.35rem)",
            right: 0,
            minWidth: "20rem",
            background: "var(--surface-1, #ffffff)",
            border: "1px solid var(--border, rgba(0,0,0,0.16))",
            borderRadius: "0.4rem",
            boxShadow: "0 8px 24px rgba(0,0,0,0.10)",
            padding: "0.5rem 0",
            zIndex: 100,
          }}
        >
          {checks.length === 0 ? (
            <p className="muted" style={{ padding: "0.6rem 0.9rem", margin: 0 }}>
              Loading…
            </p>
          ) : (
            checks.map((c) => (
              <div
                key={c.name}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  padding: "0.4rem 0.9rem",
                  fontSize: "0.82rem",
                }}
              >
                <Dot ok={c.ok} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div>
                    <strong>{c.name}</strong>
                  </div>
                  <div
                    className="muted"
                    style={{
                      fontSize: "0.72rem",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {c.detail}
                  </div>
                </div>
              </div>
            ))
          )}
          <div
            style={{
              borderTop: "1px solid var(--border, rgba(0,0,0,0.10))",
              padding: "0.5rem 0.9rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              fontSize: "0.78rem",
            }}
          >
            <span className="muted">
              {report?.fetched_at
                ? `as of ${new Date(report.fetched_at).toLocaleTimeString()}`
                : ""}
            </span>
            <Link
              href="/diagnostics"
              onClick={() => setOpen(false)}
              style={{ fontWeight: 500 }}
            >
              See full diagnostics →
            </Link>
          </div>
        </div>
      ) : null}
    </div>
  );
}
