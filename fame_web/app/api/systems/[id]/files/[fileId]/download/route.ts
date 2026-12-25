import { promises as fs } from "node:fs";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import { getSystem } from "@/lib/storage";

const contentTypes: Record<string, string> = {
  ".pdf": "application/pdf"
};

export async function GET(_request: NextRequest, { params }: { params: Promise<{ id: string; fileId: string }> }) {
  const { id, fileId } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  const file = system.files.find((entry) => entry.id === fileId);
  if (!file) return NextResponse.json({ error: "File not found." }, { status: 404 });
  const extension = path.extname(file.filename).toLowerCase();
  const contentType = contentTypes[extension];
  if (!contentType) return NextResponse.json({ error: "Inline preview is not available for this file type." }, { status: 415 });
  try {
    const content = await fs.readFile(file.storedPath);
    const safeName = file.filename.replace(/[\r\n"]/g, "_");
    return new NextResponse(content, {
      headers: {
        "Content-Type": contentType,
        "Content-Disposition": `inline; filename="${safeName}"`,
        "Cache-Control": "private, no-store"
      }
    });
  } catch {
    return NextResponse.json({ error: "Stored file could not be read." }, { status: 404 });
  }
}
