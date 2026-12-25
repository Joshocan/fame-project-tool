import type { CandidateStatus } from "@/lib/models";

const labels: Record<CandidateStatus, string> = {
  produced: "Produced",
  shortlisted: "Shortlisted",
  validated: "Validated",
  needs_repair: "⚠ Needs repair",
  rejected: "Rejected",
  trusted: "Trusted"
};

export function CandidateStatusBadge({ status }: { status: CandidateStatus }) {
  const colour = status === "needs_repair" || status === "rejected"
    ? "var(--error)"
    : status === "validated" || status === "trusted"
      ? "var(--success)"
      : "var(--primary)";
  return <span className="badge" style={{ color: colour, borderColor: colour }}>{labels[status]}</span>;
}
