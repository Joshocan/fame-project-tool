import { NextRequest, NextResponse } from "next/server";
import { getSystem, getSystemDeletionImpact, permanentlyDeleteSystem, updateSystem } from "@/lib/storage";
import { isDomainId } from "@/lib/domains";
import { getVocabularyById } from "@/lib/vocabularies";

export async function GET(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (request.nextUrl.searchParams.get("impact") === "1") {
    return NextResponse.json({ system, impact: await getSystemDeletionImpact(id) });
  }
  return NextResponse.json(system);
}

export async function PATCH(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const current = await getSystem(id);
  if (!current) return NextResponse.json({ error: "System not found." }, { status: 404 });
  const body = (await request.json()) as {
    name?: string;
    vocabularyId?: string | null;
    domainId?: string;
    archived?: boolean;
  };

  const patch: { name?: string; vocabularyId?: string | null; domainId?: string; archivedAt?: string | null } = {};
  if (body.name !== undefined) {
    if (!body.name.trim()) {
      return NextResponse.json({ error: "name cannot be empty." }, { status: 400 });
    }
    patch.name = body.name.trim();
  }
  if (body.vocabularyId !== undefined) {
    // Empty string, null, or "none" all mean "unset — no vocabulary".
    const v = typeof body.vocabularyId === "string" ? body.vocabularyId.trim() : null;
    patch.vocabularyId = !v || v === "none" ? null : v;
    if (patch.vocabularyId) {
      const vocabulary = await getVocabularyById(patch.vocabularyId);
      if (!vocabulary) return NextResponse.json({ error: "Selected vocabulary was not found." }, { status: 400 });
      const targetDomain = body.domainId ?? current.domainId ?? "healthcare";
      if (vocabulary.domainId !== targetDomain) {
        return NextResponse.json({ error: "Selected vocabulary does not belong to this system domain." }, { status: 400 });
      }
    }
  }
  if (body.domainId !== undefined) {
    if (!isDomainId(body.domainId)) {
      return NextResponse.json({ error: "Unsupported domain." }, { status: 400 });
    }
    patch.domainId = body.domainId;
    // A vocabulary from the previous domain must not remain selected.
    patch.vocabularyId = null;
  }
  if (body.archived !== undefined) {
    patch.archivedAt = body.archived ? new Date().toISOString() : null;
  }
  if (Object.keys(patch).length === 0) {
    return NextResponse.json({ error: "Nothing to update." }, { status: 400 });
  }

  const updated = await updateSystem(id, patch);
  if (!updated) return NextResponse.json({ error: "System not found." }, { status: 404 });
  return NextResponse.json(updated);
}

export async function DELETE(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  const body = await request.json().catch(() => ({})) as { confirmation?: string };
  const expected = `DELETE ${system.name}`;
  if (body.confirmation !== expected) {
    return NextResponse.json({ error: `Confirmation must exactly match: ${expected}` }, { status: 400 });
  }

  const impact = await permanentlyDeleteSystem(id);
  return NextResponse.json({ ok: true, impact });
}
