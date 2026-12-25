import { NextResponse } from "next/server";
import { getSystem } from "@/lib/storage";
import { listTrustedModels, trustedSummary } from "@/lib/trusted-models";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  if (!await getSystem(id)) return NextResponse.json({ error: "System not found." }, { status: 404 });
  return NextResponse.json({ trustedModels: (await listTrustedModels(id)).map(trustedSummary) });
}
