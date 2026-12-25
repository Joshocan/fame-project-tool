import { NextResponse } from "next/server";
import { changeCandidateStatus, getCandidate } from "@/lib/candidates";
import { getSystem } from "@/lib/storage";
import type { CandidateStatus } from "@/lib/models";

const allowedTransitions: Partial<Record<CandidateStatus, CandidateStatus[]>> = {
  produced: ["shortlisted", "rejected"],
  shortlisted: ["produced", "rejected"],
  validated: ["rejected"],
  needs_repair: ["rejected"],
  rejected: ["produced"]
};

export async function PATCH(request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const candidate = await getCandidate(id);
  if (!candidate) return NextResponse.json({ error: "Candidate not found." }, { status: 404 });
  const system = await getSystem(candidate.systemId);
  if (!system || system.archivedAt) return NextResponse.json({ error: "Restore the candidate system before changing status." }, { status: 409 });
  const body = await request.json().catch(() => ({})) as { status?: unknown; rationale?: unknown; changedBy?: unknown };
  const status = body.status as CandidateStatus;
  if (!allowedTransitions[candidate.status]?.includes(status)) {
    return NextResponse.json({ error: `Changing ${candidate.status} to ${String(status)} is not permitted.` }, { status: 422 });
  }
  const rationale = typeof body.rationale === "string" ? body.rationale.trim() : "";
  if ((status === "rejected" || candidate.status === "rejected") && !rationale) {
    return NextResponse.json({ error: "Provide a rationale when rejecting or restoring a candidate." }, { status: 422 });
  }
  const changedBy = typeof body.changedBy === "string" && body.changedBy.trim() ? body.changedBy.trim() : "user";
  const updated = await changeCandidateStatus({ id, status, changedBy, rationale: rationale || undefined });
  if (!updated) return NextResponse.json({ error: "Candidate status could not be updated." }, { status: 409 });
  return NextResponse.json(updated);
}
