"use client";

import { useCallback, useEffect, useState } from "react";
import type { Check, HealthReport, ProviderId, VerificationResult } from "@/lib/health";

function Dot({ ok }: { ok: boolean }) {
  return (
    <span
      style={{
        display: "inline-block",
        width: "0.7rem",
        height: "0.7rem",
        borderRadius: "50%",
        backgroundColor: ok ? "var(--success, #1e8c45)" : "var(--error, #d63b34)",
        marginRight: "0.55rem",
        verticalAlign: "middle",
      }}
    />
  );
}

function formatRelativeTime(iso: string): string {
  const diffMs = Date.now() - new Date(iso).getTime();
  const s = Math.round(diffMs / 1000);
  if (s < 60) return `${s} s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  return `${Math.round(h / 24)} d ago`;
}

export default function DiagnosticsPage() {
  const [report, setReport] = useState<HealthReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [verifying, setVerifying] = useState<Partial<Record<ProviderId, boolean>>>({});

  const refresh = useCallback(async () => {
    setLoading(true);
    setErr("");
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as HealthReport;
      setReport(data);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 60_000);
    return () => clearInterval(t);
  }, [refresh]);

  const verify = useCallback(async (provider: ProviderId) => {
    setVerifying((prev) => ({ ...prev, [provider]: true }));
    try {
      const res = await fetch(`/api/health/verify/${provider}`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const result = (await res.json()) as VerificationResult;
      setReport((current) => {
        if (!current) return current;
        return {
          ...current,
          checks: current.checks.map((check) =>
            check.provider === provider ? { ...check, verification: result } : check
          ),
        };
      });
    } catch (e) {
      setErr(`Verification failed: ${(e as Error).message}`);
    } finally {
      setVerifying((prev) => ({ ...prev, [provider]: false }));
    }
  }, []);

  const checks = report?.checks ?? [];
  const failing = checks.filter((c) => !c.ok).length;
  const providersInReport = checks
    .map((c) => c.provider)
    .filter((p): p is ProviderId => Boolean(p));
  const anyVerifying = providersInReport.some((p) => verifying[p]);

  const verifyAll = async () => {
    if (providersInReport.length === 0) return;
    await Promise.all(providersInReport.map((p) => verify(p)));
  };

  return (
    <div className="stack">
      <section className="panel stack">
        <div className="row spaceBetween" style={{ alignItems: "center" }}>
          <div>
            <p className="eyebrow">Health</p>
            <h2>Diagnostics</h2>
            <p className="muted">
              Presence checks (dot colour) auto-refresh every 60&nbsp;s.
              Reachability of the LLM providers is an on-demand test — click
              <em> Verify</em> on any API-key row to ping the provider with a
              free <code>/models</code> request. Verified state persists
              across reloads.
            </p>
          </div>
          <button
            type="button"
            className="button primary"
            onClick={refresh}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>

        {err ? <p className="error">{err}</p> : null}

        {report ? (
          <p className="muted" style={{ fontSize: "0.8rem" }}>
            {failing === 0
              ? `All ${checks.length} presence checks passing`
              : `${failing} of ${checks.length} failing`}
            {" · "}
            as of {new Date(report.fetched_at).toLocaleTimeString()}
          </p>
        ) : null}
      </section>

      <section className="panel">
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <tbody>
            {checks.map((c) => (
              <DiagnosticRow
                key={c.name}
                check={c}
                verifying={c.provider ? Boolean(verifying[c.provider]) : false}
                onVerify={c.provider ? () => verify(c.provider!) : undefined}
              />
            ))}
            {providersInReport.length > 0 ? (
              <tr style={{ borderTop: "1px solid var(--border)" }}>
                <td colSpan={2} style={{ padding: "0.55rem 0.4rem", fontSize: "0.8rem", color: "var(--muted)" }}>
                  Ping every provider's <code>/models</code> endpoint in parallel.
                </td>
                <td style={{ padding: "0.55rem 0.4rem", whiteSpace: "nowrap", verticalAlign: "top" }}>
                  <button
                    type="button"
                    className="button ghost"
                    onClick={verifyAll}
                    disabled={anyVerifying}
                    style={{ fontSize: "0.8rem" }}
                  >
                    {anyVerifying ? "Verifying all…" : "Verify all"}
                  </button>
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </section>
    </div>
  );
}

function DiagnosticRow({
  check,
  verifying,
  onVerify,
}: {
  check: Check;
  verifying: boolean;
  onVerify?: () => void;
}) {
  const v = check.verification;
  return (
    <tr style={{ borderTop: "1px solid var(--border)" }}>
      <td style={{ padding: "0.55rem 0.4rem", whiteSpace: "nowrap", verticalAlign: "top" }}>
        <Dot ok={check.ok} />
        <strong>{check.name}</strong>
      </td>
      <td
        className="muted"
        style={{ padding: "0.55rem 0.4rem", fontSize: "0.85rem" }}
      >
        <div>{check.detail}</div>
        {v ? (
          <div style={{ marginTop: "0.3rem", fontSize: "0.8rem" }}>
            <span
              style={{
                color:
                  v.status === "ok"
                    ? "var(--success)"
                    : v.status === "failed"
                    ? "var(--error)"
                    : "var(--muted)",
                fontWeight: 600,
              }}
            >
              {v.status === "ok" ? "Reachable" : v.status === "failed" ? "Verification failed" : "Pending"}
            </span>
            {" · "}
            {v.detail}
            {" · "}
            <span title={new Date(v.verifiedAt).toLocaleString()}>
              verified {formatRelativeTime(v.verifiedAt)}
            </span>
          </div>
        ) : onVerify ? (
          <div style={{ marginTop: "0.3rem", fontSize: "0.8rem", color: "var(--muted)" }}>
            Not yet verified with the provider.
          </div>
        ) : null}
      </td>
      <td style={{ padding: "0.55rem 0.4rem", whiteSpace: "nowrap", verticalAlign: "top" }}>
        {onVerify ? (
          <button
            type="button"
            className="button ghost"
            onClick={onVerify}
            disabled={verifying}
            style={{ fontSize: "0.8rem" }}
          >
            {verifying ? "Verifying…" : v ? "Re-verify" : "Verify"}
          </button>
        ) : null}
      </td>
    </tr>
  );
}
