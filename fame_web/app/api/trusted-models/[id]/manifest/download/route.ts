import { NextResponse } from "next/server";
import { getTrustedModel } from "@/lib/trusted-models";
import { readReproducibilityManifest } from "@/lib/reproducibility";

export const runtime = "nodejs";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const model = await getTrustedModel(id);
  if (!model) return NextResponse.json({ error: "Trusted model not found." }, { status: 404 });
  const manifest = await readReproducibilityManifest(model);
  if (!manifest) return NextResponse.json({ error: "Reproducibility manifest not found." }, { status: 404 });
  return new NextResponse(`${JSON.stringify(manifest, null, 2)}\n`, { headers: { "Content-Type": "application/json; charset=utf-8", "Content-Disposition": `attachment; filename="${model.displayName.replace(/[^a-z0-9_-]+/gi, "-")}-manifest.json"`, "Cache-Control": "private, no-store" } });
}
