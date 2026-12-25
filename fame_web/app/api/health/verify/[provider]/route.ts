import { NextResponse } from "next/server";
import { verifyProviderKey, type ProviderId } from "@/lib/health";

export const dynamic = "force-dynamic";

const allowed: ReadonlySet<ProviderId> = new Set(["anthropic", "openai", "gemini", "ollama"] as const);

export async function POST(_request: Request, { params }: { params: Promise<{ provider: string }> }) {
  const { provider } = await params;
  if (!allowed.has(provider as ProviderId)) {
    return NextResponse.json({ error: `Unknown provider: ${provider}` }, { status: 400 });
  }
  const result = await verifyProviderKey(provider as ProviderId);
  return NextResponse.json(result);
}
