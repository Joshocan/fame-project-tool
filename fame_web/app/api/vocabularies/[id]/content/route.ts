import { NextRequest, NextResponse } from "next/server";
import { readVocabularyText, saveCustomVocabularyText } from "@/lib/vocabularies";

export async function GET(_request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const result = await readVocabularyText(id);
  if (!result) return NextResponse.json({ error: "Vocabulary not found." }, { status: 404 });
  return NextResponse.json({
    yamlText: result.yamlText,
    language: "yaml",
    editable: result.vocabulary.source === "custom",
    vocabulary: result.vocabulary
  });
}

export async function PATCH(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const body = await request.json() as { yamlText?: unknown };
  if (typeof body.yamlText !== "string") return NextResponse.json({ error: "yamlText must be a string." }, { status: 400 });
  try {
    const vocabulary = await saveCustomVocabularyText(id, body.yamlText);
    return NextResponse.json(vocabulary);
  } catch (error) {
    return NextResponse.json({ error: (error as Error).message }, { status: 400 });
  }
}
