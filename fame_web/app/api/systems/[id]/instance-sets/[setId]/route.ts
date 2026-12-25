import { NextRequest, NextResponse } from "next/server";
import { getInstanceSet, normaliseConceptIds, updateInstanceSet } from "@/lib/instance-sets";
import { getSystem } from "@/lib/storage";

export async function GET(_request: NextRequest, { params }: { params: Promise<{ id: string; setId: string }> }) {
  const { id, setId } = await params;
  const record = await getInstanceSet(id, setId);
  if (!record) return NextResponse.json({ error: "Instance set not found." }, { status: 404 });
  return NextResponse.json(record);
}

export async function PATCH(request: NextRequest, { params }: { params: Promise<{ id: string; setId: string }> }) {
  const { id, setId } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) return NextResponse.json({ error: "Restore this system before changing instance sets." }, { status: 409 });
  const body = await request.json().catch(() => ({})) as { content?: unknown; targetConceptIds?: unknown; includeInValidation?: unknown; displayName?: unknown };
  const patch: { content?: string; targetConceptIds?: string[]; includeInValidation?: boolean; displayName?: string } = {};
  if (body.content !== undefined) { if (typeof body.content !== "string") return NextResponse.json({ error: "content must be text." }, { status: 422 }); patch.content = body.content; }
  if (body.targetConceptIds !== undefined) patch.targetConceptIds = normaliseConceptIds(body.targetConceptIds);
  if (body.includeInValidation !== undefined) { if (typeof body.includeInValidation !== "boolean") return NextResponse.json({ error: "includeInValidation must be true or false." }, { status: 422 }); patch.includeInValidation = body.includeInValidation; }
  if (body.displayName !== undefined) { if (typeof body.displayName !== "string" || !body.displayName.trim()) return NextResponse.json({ error: "displayName must be non-empty." }, { status: 422 }); patch.displayName = body.displayName.trim(); }
  const updated = await updateInstanceSet(id, setId, patch);
  if (!updated) return NextResponse.json({ error: "Instance set not found." }, { status: 404 });
  return NextResponse.json(updated);
}
