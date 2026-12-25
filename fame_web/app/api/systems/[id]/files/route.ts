import { promises as fs } from "node:fs";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import { SystemFile } from "@/lib/models";
import { addFileToSystem, createStorageId, getSystem, getSystemFilesDir } from "@/lib/storage";

// Extract per-page text for PDFs so ProvenanceLinks with `locator.kind
// = "page"` are resolvable against a pre-indexed file rather than
// re-parsing the PDF every time. Silent no-op for non-PDF or on error;
// upload still succeeds, downstream verification just skips these pages.
async function maybeIndexPdfPages(storedPath: string, filename: string): Promise<void> {
  if (!filename.toLowerCase().endsWith(".pdf")) return;
  try {
    const { PDFParse } = await import("pdf-parse");
    const data = await fs.readFile(storedPath);
    const parser = new PDFParse({ data });
    const result = await parser.getText();
    await parser.destroy();
    const indexPath = `${storedPath}.pages.json`;
    await fs.writeFile(
      indexPath,
      JSON.stringify(
        { total: result.total, pages: result.pages.map((p) => ({ num: p.num, text: p.text })) }
      ),
      "utf8"
    );
  } catch {
    // Indexing failure must not block the upload; the artefact remains
    // usable for LLM context, only page-locator verification is skipped.
  }
}

export async function POST(request: NextRequest, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) {
    return NextResponse.json({ error: "Restore this system before changing its artefacts." }, { status: 409 });
  }

  const formData = await request.formData();
  const files = formData.getAll("files");

  if (!files.length) {
    return NextResponse.json({ error: "No files provided." }, { status: 400 });
  }

  const uploadDir = getSystemFilesDir(id);
  await fs.mkdir(uploadDir, { recursive: true });

  let updated = system;
  for (const entry of files) {
    if (!(entry instanceof File)) continue;
    const fileId = createStorageId();
    const safeName = entry.name.replace(/[^a-zA-Z0-9._-]/g, "_");
    const storedPath = path.join(uploadDir, `${fileId}-${safeName}`);
    const bytes = Buffer.from(await entry.arrayBuffer());
    await fs.writeFile(storedPath, bytes);
    await maybeIndexPdfPages(storedPath, entry.name);

    const systemFile: SystemFile = {
      id: fileId,
      filename: entry.name,
      storedPath,
      size: entry.size,
      uploadedAt: new Date().toISOString()
    };

    updated = (await addFileToSystem(id, systemFile)) ?? updated;
  }

  return NextResponse.json(updated);
}
