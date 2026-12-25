import { NextResponse } from "next/server";
import { promoteCandidate } from "@/lib/trusted-models";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const body = await request.json().catch(() => ({})) as { promotedBy?: unknown; rationale?: unknown };
  if (typeof body.promotedBy !== "string" || typeof body.rationale !== "string") return NextResponse.json({ error: "Reviewer identity and promotion rationale are required." }, { status: 422 });
  try {
    return NextResponse.json(await promoteCandidate({ candidateId: id, promotedBy: body.promotedBy, rationale: body.rationale }), { status: 201 });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Promotion failed.";
    const status = /not found/.test(message) ? 404 : /validated|already|required|Restore/.test(message) ? 409 : 500;
    return NextResponse.json({ error: message }, { status });
  }
}
