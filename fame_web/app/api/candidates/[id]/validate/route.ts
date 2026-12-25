import { NextResponse } from "next/server";
import { getCandidate, updateCandidateValidation } from "@/lib/candidates";
import { getSystem } from "@/lib/storage";
import { validateCandidate } from "@/lib/candidate-validator";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function POST(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const candidate = await getCandidate(id);
  if (!candidate) return NextResponse.json({ error: "Candidate not found." }, { status: 404 });
  if (candidate.status === "trusted" || candidate.status === "rejected") return NextResponse.json({ error: "Trusted or rejected candidates cannot be revalidated." }, { status: 409 });
  const system = await getSystem(candidate.systemId);
  if (!system) return NextResponse.json({ error: "Candidate system was not found." }, { status: 404 });
  if (system.archivedAt) return NextResponse.json({ error: "Restore this system before validating its candidates." }, { status: 409 });

  const validation = await validateCandidate(candidate);
  const updated = await updateCandidateValidation(candidate.id, validation, validation.status === "failed" ? "needs_repair" : "validated");
  if (!updated) return NextResponse.json({ error: "Candidate could not be updated." }, { status: 409 });
  return NextResponse.json(updated);
}
