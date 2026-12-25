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
  return NextResponse.json(manifest);
}
