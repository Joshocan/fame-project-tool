import Link from "next/link";
import type { Route } from "next";
import { notFound } from "next/navigation";
import { getCandidate } from "@/lib/candidates";
import { listCandidatesForSystem } from "@/lib/candidates";
import { getSystem } from "@/lib/storage";
import { buildRegistryEntries } from "@/lib/registry-builder";
import { CandidateStatusBadge } from "@/components/CandidateStatusBadge";
import { CandidateInspector, type ComparisonTarget } from "@/components/CandidateInspector";
import { listTrustedModels } from "@/lib/trusted-models";

export default async function CandidatePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const candidate = await getCandidate(id);
  if (!candidate) notFound();
  const [system, candidates, trustedModels] = await Promise.all([getSystem(candidate.systemId), listCandidatesForSystem(candidate.systemId), listTrustedModels(candidate.systemId)]);
  const comparisons: ComparisonTarget[] = [
    ...candidates.filter((item) => item.id !== candidate.id).map((item) => ({ id: item.id, displayName: item.displayName, subtitle: `${item.producer.llmModel} · candidate`, source: "candidate" as const })),
    ...trustedModels.map((item) => ({ id: item.id, displayName: item.displayName, subtitle: `v${item.version} · trusted`, source: "trusted" as const }))
  ];
  return (
    <div className="stack">
      <section className="panel stack">
        <p className="eyebrow">Candidate model</p>
        <h2>{candidate.displayName}</h2>
        <CandidateStatusBadge status={candidate.status} />
        <ul className="list">
          <li>Run: <Link href={`/runs/${candidate.runId}` as Route}>{candidate.runId}</Link></li>
          <li>Pipeline: {candidate.producer.pipelinePresetId}</li>
          <li>LLM: {candidate.producer.llmProvider} / {candidate.producer.llmModel}</li>
          <li>Produced: {new Date(candidate.producedAt).toLocaleString()}</li>
          <li>Exit code: {candidate.exitCode}</li>
        </ul>
        {candidate.statusHistory?.length ? (
          <details>
            <summary>Status history ({candidate.statusHistory.length})</summary>
            <ul className="list">
              {candidate.statusHistory.map((change, index) => <li key={`${change.changedAt}-${index}`}>
                {change.from} → {change.to} · {new Date(change.changedAt).toLocaleString()} · {change.changedBy}
                {change.rationale ? ` · ${change.rationale}` : ""}
              </li>)}
            </ul>
          </details>
        ) : null}
      </section>
      <CandidateInspector
        candidate={candidate}
        comparisons={comparisons}
        systemId={candidate.systemId}
        artefacts={system ? buildRegistryEntries(system).map((entry, index) => ({
          id: entry.id,
          filename: system.files[index]?.filename ?? entry.path,
          fileId: system.files[index]?.id,
        })) : []}
      />
    </div>
  );
}
