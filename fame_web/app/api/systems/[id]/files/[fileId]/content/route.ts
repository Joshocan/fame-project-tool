import { promises as fs } from "node:fs";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import { editorLanguage, isEditableText, MAX_EDITABLE_BYTES } from "@/lib/editor-content";
import { getSystem, updateSystem } from "@/lib/storage";
import { readArtefactRegion, type LocatorInput } from "@/lib/artefact-index";

async function resolveFile(systemId: string, fileId: string) {
  const system = await getSystem(systemId);
  if (!system) return { error: "System not found." } as const;
  const file = system.files.find((entry) => entry.id === fileId);
  if (!file) return { error: "File not found." } as const;
  return { system, file } as const;
}

export async function GET(request: NextRequest, { params }: { params: Promise<{ id: string; fileId: string }> }) {
  const { id, fileId } = await params;
  const resolved = await resolveFile(id, fileId);
  if ("error" in resolved) return NextResponse.json({ error: resolved.error }, { status: 404 });

  // Region mode: caller wants a specific slice of the artefact resolved by a
  // ProvenanceLink locator (used by the candidate inspector's chip
  // click-through). Falls back to the full-content response when the query
  // string is absent, so existing editor callers are unaffected.
  const locatorKind = request.nextUrl.searchParams.get("locatorKind");
  const locatorValue = request.nextUrl.searchParams.get("locatorValue");
  if (locatorKind && locatorValue !== null) {
    const result = await readArtefactRegion(resolved.file.storedPath, { kind: locatorKind, value: locatorValue } as LocatorInput);
    if (!result.ok) return NextResponse.json({ ok: false, reason: result.reason }, { status: 200 });
    return NextResponse.json({ ok: true, region: result.region, kind: locatorKind, value: locatorValue });
  }

  const content = await fs.readFile(resolved.file.storedPath);
  const editable = isEditableText(resolved.file.filename, content);
  if (!editable) {
    const isPdf = path.extname(resolved.file.filename).toLowerCase() === ".pdf";
    return NextResponse.json({
      editable: false,
      language: editorLanguage(resolved.file.filename),
      previewUrl: isPdf ? `/api/systems/${id}/files/${fileId}/download` : undefined,
      message: content.byteLength > MAX_EDITABLE_BYTES
        ? "This file is too large to edit in the browser."
        : "This file is binary or an unsupported text format and cannot be edited in the browser."
    });
  }
  return NextResponse.json({
    editable: !resolved.system.archivedAt,
    language: editorLanguage(resolved.file.filename),
    content: content.toString("utf8"),
    message: resolved.system.archivedAt ? "Archived systems are read-only." : undefined
  });
}

export async function PATCH(request: NextRequest, { params }: { params: Promise<{ id: string; fileId: string }> }) {
  const { id, fileId } = await params;
  const resolved = await resolveFile(id, fileId);
  if ("error" in resolved) return NextResponse.json({ error: resolved.error }, { status: 404 });
  if (resolved.system.archivedAt) return NextResponse.json({ error: "Restore this system before editing artefacts." }, { status: 409 });
  const body = await request.json() as { content?: unknown };
  if (typeof body.content !== "string") return NextResponse.json({ error: "content must be a string." }, { status: 400 });
  const bytes = Buffer.from(body.content, "utf8");
  const existing = await fs.readFile(resolved.file.storedPath);
  if (!isEditableText(resolved.file.filename, existing)) {
    return NextResponse.json({ error: "This file cannot be edited in the browser." }, { status: 422 });
  }
  if (bytes.byteLength > MAX_EDITABLE_BYTES) return NextResponse.json({ error: "Content exceeds the 1 MB editor limit." }, { status: 413 });
  await fs.writeFile(resolved.file.storedPath, bytes);
  const system = await updateSystem(id, {});
  return NextResponse.json(system);
}
