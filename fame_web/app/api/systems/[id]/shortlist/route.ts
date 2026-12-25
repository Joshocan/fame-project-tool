import { promises as fs } from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { listCandidatesForSystem } from "@/lib/candidates";
import { getSystem, getSystemFilesDir } from "@/lib/storage";
import { runWorkspaceDir } from "@/lib/python-runner";
import { scoreCandidates, type ProxyScoreResult } from "@/lib/proxy-scorer";
import type { CandidateRecord, ShortlistStrategy } from "@/lib/models";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const candidateFilePath = (systemId: string, candidateId: string) => path.join(getSystemFilesDir(systemId), "candidates", `${candidateId}.json`);
const splitIntoParagraphs = (value: string) => value.split(/\n{2,}/).map((part) => part.trim()).filter(Boolean);

async function readRunArtefactTexts(runId: string): Promise<string[]> {
  const workspace = runWorkspaceDir(runId);
  const artefactsRoot = path.join(workspace, "artefacts");
  try {
    const manifest = JSON.parse(await fs.readFile(path.join(workspace, "artefacts_manifest.json"), "utf8")) as Array<{ snapshotPath?: unknown; filename?: unknown }>;
    const text: string[] = [];
    for (const entry of manifest) {
      const name = typeof entry.snapshotPath === "string" ? path.basename(entry.snapshotPath) : "";
      const filename = typeof entry.filename === "string" ? entry.filename : name;
      if (!name || filename.toLowerCase().endsWith(".pdf")) continue; // PDF scoring awaits an extracted-text snapshot adapter.
      try {
        const content = await fs.readFile(path.join(artefactsRoot, name));
        if (content.includes(0)) continue;
        text.push(...splitIntoParagraphs(content.toString("utf8")));
      } catch { /* missing individual evidence remains visible through a zero evidence score */ }
    }
    return text;
  } catch { return []; }
}

function rankFirst(candidates: CandidateRecord[]): Array<{ candidateId: string; shortlistRank: number }> {
  return [...candidates].sort((a, b) => a.producedAt.localeCompare(b.producedAt) || a.ordinal - b.ordinal || a.id.localeCompare(b.id)).map((candidate, index) => ({ candidateId: candidate.id, shortlistRank: index + 1 }));
}

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const system = await getSystem(id);
  if (!system) return NextResponse.json({ error: "System not found." }, { status: 404 });
  if (system.archivedAt) return NextResponse.json({ error: "Restore this system before shortlisting candidates." }, { status: 409 });
  const body = await request.json().catch(() => ({})) as { strategy?: unknown; topK?: unknown; candidateIds?: unknown };
  const strategy = body.strategy as ShortlistStrategy;
  if (strategy !== "first" && strategy !== "top_by_proxy" && strategy !== "manual") return NextResponse.json({ error: "Choose first, top_by_proxy, or manual shortlisting." }, { status: 422 });
  const allEligible = (await listCandidatesForSystem(id)).filter((candidate) => candidate.exitCode === 0 && (candidate.status === "produced" || candidate.status === "shortlisted"));
  const requestedIds = Array.isArray(body.candidateIds)
    ? [...new Set(body.candidateIds.filter((value): value is string => typeof value === "string"))]
    : [];
  const requestedIdSet = new Set(requestedIds);
  // An explicit selection scopes the strategy; an empty selection preserves
  // the existing behaviour of evaluating every eligible candidate.
  const eligible = requestedIds.length > 0
    ? allEligible.filter((candidate) => requestedIdSet.has(candidate.id))
    : allEligible;
  if (!eligible.length) return NextResponse.json({ shortlisted: 0, ranked: [], message: "No produced candidates are eligible for shortlisting." });
  const topK = Math.max(1, Math.min(eligible.length, Number.isInteger(body.topK) ? Number(body.topK) : Math.min(3, eligible.length)));

  let ranked: Array<{ candidateId: string; shortlistRank: number }>;
  let scores = new Map<string, ProxyScoreResult>();
  if (strategy === "top_by_proxy") {
    const evidence = new Map(await Promise.all(eligible.map(async (candidate) => [candidate.id, await readRunArtefactTexts(candidate.runId)] as const)));
    const proxy = scoreCandidates(eligible, evidence);
    ranked = proxy; scores = new Map(proxy.map((item) => [item.candidateId, item]));
  } else if (strategy === "first") {
    ranked = rankFirst(eligible);
  } else {
    if (!Array.isArray(body.candidateIds)) return NextResponse.json({ error: "Manual shortlisting requires selected candidate ids." }, { status: 422 });
    const eligibleIds = new Set(eligible.map((candidate) => candidate.id));
    const unique = requestedIds.filter((candidateId) => eligibleIds.has(candidateId));
    if (!unique.length) return NextResponse.json({ error: "Choose at least one eligible candidate for manual shortlisting." }, { status: 422 });
    ranked = unique.map((candidateId, index) => ({ candidateId, shortlistRank: index + 1 }));
  }
  const selectedIds = new Set(ranked.slice(0, strategy === "manual" ? ranked.length : topK).map((item) => item.candidateId));
  const rankById = new Map(ranked.map((item) => [item.candidateId, item.shortlistRank]));
  const appliedAt = new Date().toISOString();
  await Promise.all(eligible.map(async (candidate) => {
    const score = scores.get(candidate.id);
    const selected = selectedIds.has(candidate.id);
    const next: CandidateRecord = {
      ...candidate,
      status: selected ? "shortlisted" : "produced",
      shortlistRank: rankById.get(candidate.id),
      shortlistStrategy: strategy,
      shortlistDecision: { appliedAt, strategy, selected, topK: strategy === "manual" ? undefined : topK, candidatePoolSize: eligible.length },
      proxyScore: score?.proxyScore,
      proxyScoreDetails: score ? { version: "1", scoredAt: appliedAt, evidence: score.evidence, consensus: score.consensus, weights: { evidence: score.consensus.applicable ? 0.7 : 1, consensus: score.consensus.applicable ? 0.3 : 0 }, evidenceSource: "run_snapshot" } : undefined
    };
    await fs.writeFile(candidateFilePath(id, candidate.id), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  }));
  return NextResponse.json({ shortlisted: selectedIds.size, strategy, topK: strategy === "manual" ? selectedIds.size : topK, ranked: ranked.map((item) => ({ ...item, proxyScore: scores.get(item.candidateId)?.proxyScore })) });
}
