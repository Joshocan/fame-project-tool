import { NextResponse } from "next/server";
import { cloneBuiltinVocabulary, getVocabularyById } from "@/lib/vocabularies";

export async function POST(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const vocabulary = await getVocabularyById(id);
  if (!vocabulary) return NextResponse.json({ error: "Vocabulary not found." }, { status: 404 });
  try {
    return NextResponse.json(await cloneBuiltinVocabulary(id), { status: 201 });
  } catch (error) {
    return NextResponse.json({ error: (error as Error).message }, { status: 400 });
  }
}
