import Link from "next/link";
import type { Route } from "next";
import { notFound } from "next/navigation";
import { getTrustedModel } from "@/lib/trusted-models";
import { listTrustedModels } from "@/lib/trusted-models";
import { listCandidatesForSystem } from "@/lib/candidates";
import { CandidateInspector, type ComparisonTarget } from "@/components/CandidateInspector";
import { ReproducibilityPanel } from "@/components/ReproducibilityPanel";
import { InstanceConformancePanel } from "@/components/InstanceConformancePanel";

export default async function TrustedModelPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const model = await getTrustedModel(id);
  if (!model) notFound();
  const [candidates, trustedModels] = await Promise.all([listCandidatesForSystem(model.systemId), listTrustedModels(model.systemId)]);
  const comparisons: ComparisonTarget[] = [
    ...candidates.map((candidate) => ({ id: candidate.id, displayName: candidate.displayName, subtitle: `${candidate.producer.llmModel} · candidate`, source: "candidate" as const })),
    ...trustedModels.filter((item) => item.id !== model.id).map((item) => ({ id: item.id, displayName: item.displayName, subtitle: `v${item.version} · trusted`, source: "trusted" as const }))
  ];
  return <div className="stack">
    <section className="panel stack">
      <p className="eyebrow">Trusted model · immutable snapshot</p>
      <h2>{model.displayName}</h2>
      <ul className="list"><li>Version: {model.version}</li><li>Promoted by: {model.promotedBy}</li><li>Promoted: {new Date(model.promotedAt).toLocaleString()}</li><li>Source candidate: <Link href={`/candidates/${model.sourceCandidateId}` as Route}>{model.sourceCandidateId}</Link></li><li>Rationale: {model.rationale}</li></ul>
    </section>
    <ReproducibilityPanel trustedModelId={model.id} />
    <InstanceConformancePanel trustedModelId={model.id} />
    <CandidateInspector candidate={{ id: model.id, displayName: model.displayName, runId: model.sourceRunId, systemId: model.systemId, ordinal: model.version, modelJson: model.modelJson, producedAt: model.promotedAt, exitCode: 0, status: "trusted", producer: model.producer, validation: model.validation }} comparisons={comparisons} artefacts={[]} systemId={model.systemId} canValidate={false} />
  </div>;
}
