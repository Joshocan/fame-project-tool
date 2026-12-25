import { NextRequest, NextResponse } from "next/server";
import { listVocabularies, saveCustomVocabulary } from "@/lib/vocabularies";
import { isDomainId } from "@/lib/domains";

export async function GET() {
  const vocabs = await listVocabularies();
  return NextResponse.json(vocabs);
}

/**
 * Upload a custom vocabulary. Accepts either:
 *   - multipart/form-data with a `file` field (raw YAML upload), or
 *   - application/json with { yamlText, preferredId?, displayName?, description? }
 */
export async function POST(request: NextRequest) {
  const contentType = request.headers.get("content-type") ?? "";

  let yamlText = "";
  let preferredId: string | undefined;
  let displayName: string | undefined;
  let description: string | undefined;
  let domainId: string | undefined;

  if (contentType.includes("multipart/form-data")) {
    const form = await request.formData();
    const file = form.get("file");
    if (!file || typeof file === "string") {
      return NextResponse.json({ error: "Missing `file` field." }, { status: 400 });
    }
    yamlText = await file.text();
    const nameField = form.get("displayName");
    const idField = form.get("preferredId");
    const descField = form.get("description");
    const domainField = form.get("domainId");
    if (typeof nameField === "string") displayName = nameField;
    if (typeof idField === "string") preferredId = idField;
    if (typeof descField === "string") description = descField;
    if (typeof domainField === "string") domainId = domainField;
    if (!preferredId && "name" in file) {
      const filename = (file as File).name;
      preferredId = filename.replace(/\.(ya?ml)$/i, "");
    }
  } else if (contentType.includes("application/json")) {
    const body = (await request.json()) as {
      yamlText?: string;
      preferredId?: string;
      displayName?: string;
      description?: string;
      domainId?: string;
    };
    yamlText = body.yamlText ?? "";
    preferredId = body.preferredId;
    displayName = body.displayName;
    description = body.description;
    domainId = body.domainId;
  } else {
    return NextResponse.json(
      { error: "Unsupported content-type. Use multipart/form-data or application/json." },
      { status: 415 }
    );
  }

  if (!yamlText.trim()) {
    return NextResponse.json({ error: "YAML content is empty." }, { status: 400 });
  }
  if (domainId !== undefined && !isDomainId(domainId)) {
    return NextResponse.json({ error: "Unsupported domainId." }, { status: 400 });
  }

  try {
    const saved = await saveCustomVocabulary({ yamlText, preferredId, displayName, description, domainId });
    return NextResponse.json(saved, { status: 201 });
  } catch (err) {
    return NextResponse.json({ error: (err as Error).message }, { status: 400 });
  }
}
