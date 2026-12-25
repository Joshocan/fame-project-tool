import { NextResponse } from "next/server";
import { getCandidate, updateCandidateValidation } from "@/lib/candidates";
import { getSystem } from "@/lib/storage";
import { validateCandidate } from "@/lib/candidate-validator";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id: systemId } = await params;
  const system = await getSystem(systemId);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) return NextResponse.json({ error: "Restore this system before validating candidates." }, { status: 409 });
  const body = await request.json().catch(() => ({})) as { candidateIds?: unknown };
  if (!Array.isArray(body.candidateIds)) return NextResponse.json({ error: "Choose one or more candidate ids." }, { status: 422 });
  const candidateIds = [...new Set(body.candidateIds.filter((value): value is string => typeof value === "string"))];
  if (!candidateIds.length) return NextResponse.json({ error: "Choose one or more candidate ids." }, { status: 422 });

  const processed: string[] = [];
  const skipped: Array<{ id: string; reason: string }> = [];
  // Deliberately sequential: validators may read the same evidence snapshots,
  // and parallel work would needlessly overload the app host.
  for (const candidateId of candidateIds) {
    const candidate = await getCandidate(candidateId);
    if (!candidate || candidate.systemId !== systemId) { skipped.push({ id: candidateId, reason: "Candidate not found in this system." }); continue; }
    if (candidate.status === "trusted" || candidate.status === "rejected") { skipped.push({ id: candidateId, reason: "Trusted or rejected candidates cannot be validated." }); continue; }
    const validation = await validateCandidate(candidate);
    const updated = await updateCandidateValidation(candidate.id, validation, validation.status === "failed" ? "needs_repair" : "validated");
    if (!updated) { skipped.push({ id: candidateId, reason: "Candidate could not be updated." }); continue; }
    processed.push(candidateId);
  }
  return NextResponse.json({ processed, skipped });
}
