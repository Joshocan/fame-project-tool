import { promises as fs } from "node:fs";
import { NextRequest, NextResponse } from "next/server";
import { getSystem, removeFileFromSystem, updateSystemFile } from "@/lib/storage";
import { isArtefactKind } from "@/lib/artefact-kind";

export async function PATCH(request: NextRequest, { params }: { params: Promise<{ id: string; fileId: string }> }) {
  const { id, fileId } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) return NextResponse.json({ error: "Restore this system before changing its artefacts." }, { status: 409 });
  if (!system.files.some((file) => file.id === fileId)) return NextResponse.json({ error: "File not found." }, { status: 404 });
  const body = await request.json().catch(() => ({})) as { kindOverride?: unknown };
  if (body.kindOverride !== null && body.kindOverride !== undefined && !isArtefactKind(body.kindOverride)) {
    return NextResponse.json({ error: "kindOverride must be a supported artefact kind or null." }, { status: 422 });
  }
  const updated = await updateSystemFile(id, fileId, { kindOverride: body.kindOverride === null ? undefined : body.kindOverride });
  return NextResponse.json(updated);
}

export async function DELETE(_request: NextRequest, { params }: { params: Promise<{ id: string; fileId: string }> }) {
  const { id, fileId } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) {
    return NextResponse.json({ error: "Restore this system before changing its artefacts." }, { status: 409 });
  }

  const file = system.files.find((f) => f.id === fileId);
  if (!file) return NextResponse.json({ error: "File not found." }, { status: 404 });

  try {
    await fs.unlink(file.storedPath);
  } catch {
    // file may already be gone
  }

  const updated = await removeFileFromSystem(id, fileId);
  return NextResponse.json(updated);
}
