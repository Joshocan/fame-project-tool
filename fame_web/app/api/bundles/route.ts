import { NextRequest, NextResponse } from "next/server";
import { createBundle, getSystem } from "@/lib/storage";

export async function POST(request: NextRequest) {
  const body = (await request.json()) as {
    repoKey?: string;
    commitSha?: string;
    selectedArtefactPaths?: string[];
    sourceType?: "system";
    sourceId?: string;
  };

  if (!body.repoKey || !body.commitSha || !body.selectedArtefactPaths?.length) {
    return NextResponse.json(
      { error: "repoKey, commitSha, and selectedArtefactPaths are required." },
      { status: 400 }
    );
  }
  if (body.sourceType === "system") {
    if (!body.sourceId) return NextResponse.json({ error: "sourceId is required for system bundles." }, { status: 400 });
    const system = await getSystem(body.sourceId);
    if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
    if (system.archivedAt) {
      return NextResponse.json({ error: "Restore this system before creating a new bundle." }, { status: 409 });
    }
  }

  const bundle = await createBundle({
    repoKey: body.repoKey,
    commitSha: body.commitSha,
    selectedArtefactPaths: body.selectedArtefactPaths,
    sourceType: body.sourceType,
    sourceId: body.sourceId
  });

  return NextResponse.json({ id: bundle.id });
}
