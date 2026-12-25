import { NextRequest, NextResponse } from "next/server";
import { createInstanceSet, formatForFilename, listInstanceSets, normaliseConceptIds } from "@/lib/instance-sets";
import { getSystem } from "@/lib/storage";

export async function GET(_request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  if (!await getSystem(id)) return NextResponse.json({ error: "System not found." }, { status: 404 });
  return NextResponse.json({ instanceSets: await listInstanceSets(id) });
}

export async function POST(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const form = await request.formData();
  const file = form.get("file");
  if (!(file instanceof File)) return NextResponse.json({ error: "Choose a JSON, YAML, or CSV instance-set file." }, { status: 422 });
  const format = formatForFilename(file.name);
  if (!format) return NextResponse.json({ error: "Instance sets must be JSON, YAML, or CSV files." }, { status: 422 });
  try {
    const record = await createInstanceSet({ systemId: id, displayName: file.name, format, content: await file.text(), targetConceptIds: normaliseConceptIds(form.get("targetConceptIds")), includeInValidation: form.get("includeInValidation") !== "false" });
    return NextResponse.json(record, { status: 201 });
  } catch (error) { return NextResponse.json({ error: error instanceof Error ? error.message : "Unable to save instance set." }, { status: 422 }); }
}
