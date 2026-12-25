import { NextResponse } from "next/server";
import { candidateSummary, listCandidatesForSystem } from "@/lib/candidates";
import { getSystem } from "@/lib/storage";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  if (!await getSystem(id)) return NextResponse.json({ error: "System not found." }, { status: 404 });
  const candidates = await listCandidatesForSystem(id);
  return NextResponse.json({ candidates: candidates.map(candidateSummary) });
}
