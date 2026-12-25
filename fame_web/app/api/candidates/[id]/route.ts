import { NextResponse } from "next/server";
import { getCandidate } from "@/lib/candidates";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const candidate = await getCandidate(id);
  if (!candidate) return NextResponse.json({ error: "Candidate not found." }, { status: 404 });
  return NextResponse.json(candidate);
}
