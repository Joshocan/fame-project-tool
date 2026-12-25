import { NextResponse } from "next/server";
import { getTrustedModel } from "@/lib/trusted-models";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const model = await getTrustedModel(id);
  if (!model) return NextResponse.json({ error: "Trusted model not found." }, { status: 404 });
  return NextResponse.json(model);
}
