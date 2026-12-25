import { promises as fs } from "node:fs";
import path from "node:path";
import type { TrustedModel, TrustedModelSummary } from "./models";
import { createStorageId, getRun, getSystem, getSystemFilesDir, listSystems } from "./storage";
import { getCandidate, updateCandidateStatus } from "./candidates";
import { runWorkspaceDir } from "./python-runner";
import { writeReproducibilityManifest } from "./reproducibility";

const trustedDir = (systemId: string) => path.join(getSystemFilesDir(systemId), "trusted");
const read = async (filePath: string): Promise<TrustedModel | undefined> => {
  try { return JSON.parse(await fs.readFile(filePath, "utf8")) as TrustedModel; } catch { return undefined; }
};

export const trustedSummary = (model: TrustedModel): TrustedModelSummary => {
  const { modelJson: _modelJson, validation: _validation, evidence: _evidence, ...summary } = model;
  return summary;
};

export async function listTrustedModels(systemId: string): Promise<TrustedModel[]> {
  if (!await getSystem(systemId)) return [];
  try {
    const models = await Promise.all((await fs.readdir(trustedDir(systemId))).filter((name) => name.endsWith(".json")).map((name) => read(path.join(trustedDir(systemId), name))));
    return models.filter((model): model is TrustedModel => Boolean(model)).sort((a, b) => b.version - a.version);
  } catch { return []; }
}

export async function getTrustedModel(id: string): Promise<TrustedModel | undefined> {
  for (const system of await listSystems({ includeArchived: true })) {
    const model = await read(path.join(trustedDir(system.id), `${id}.json`));
    if (model) return model;
  }
  return undefined;
}

async function copyRequired(source: string, destination: string) {
  await fs.copyFile(source, destination);
}

export async function promoteCandidate(input: { candidateId: string; promotedBy: string; rationale: string }): Promise<TrustedModel> {
  const candidate = await getCandidate(input.candidateId);
  if (!candidate) throw new Error("Candidate not found.");
  if (candidate.status !== "validated" || !candidate.validation || candidate.validation.status === "failed") throw new Error("Only a successfully validated candidate can be promoted.");
  const [system, run] = await Promise.all([getSystem(candidate.systemId), getRun(candidate.runId)]);
  if (!system) throw new Error("Candidate system not found.");
  if (system.archivedAt) throw new Error("Restore this system before promoting a candidate.");
  if (!run) throw new Error("Candidate run not found.");
  const [promoter, rationale, existing] = [input.promotedBy.trim(), input.rationale.trim(), await listTrustedModels(system.id)];
  if (!promoter || !rationale) throw new Error("Reviewer identity and promotion rationale are required.");
  if (existing.some((model) => model.sourceCandidateId === candidate.id)) throw new Error("This candidate has already been promoted.");

  const id = createStorageId();
  const modelDir = path.join(trustedDir(system.id), id);
  const evidenceDir = path.join(modelDir, "evidence");
  await fs.mkdir(evidenceDir, { recursive: true });
  const workspace = runWorkspaceDir(run.id);
  try {
    await Promise.all([
      copyRequired(path.join(workspace, "artefacts_registry.yaml"), path.join(evidenceDir, "artefacts_registry.yaml")),
      copyRequired(path.join(workspace, "artefacts_manifest.json"), path.join(evidenceDir, "artefacts_manifest.json")),
      copyRequired(path.join(workspace, "prompt.txt"), path.join(evidenceDir, "prompt.txt")),
      fs.cp(path.join(workspace, "artefacts"), path.join(evidenceDir, "artefacts"), { recursive: true, errorOnExist: true })
    ]);
    let iteratedPromptFile: string | undefined;
    try { await copyRequired(path.join(workspace, "prompt.iter.txt"), path.join(evidenceDir, "prompt.iter.txt")); iteratedPromptFile = "evidence/prompt.iter.txt"; } catch { /* non-iterative run */ }
    let vocabularyFile: string | undefined;
    try { await copyRequired(path.join(workspace, "domain_vocabulary.yaml"), path.join(evidenceDir, "vocabulary.yaml")); vocabularyFile = "evidence/vocabulary.yaml"; } catch { /* no vocabulary selected for this run */ }
    let instanceSetSnapshotsDirectory: string | undefined;
    try {
      const source = path.join(workspace, "instance-set-validation", candidate.id);
      await fs.cp(source, path.join(evidenceDir, "instance-sets"), { recursive: true, errorOnExist: true });
      instanceSetSnapshotsDirectory = "evidence/instance-sets";
    } catch { /* no instance sets were enabled at validation time */ }
    const model: TrustedModel = {
      id, version: existing.length + 1, displayName: `Trusted model ${String(existing.length + 1).padStart(2, "0")}`,
      systemId: system.id, sourceCandidateId: candidate.id, sourceRunId: run.id, modelJson: candidate.modelJson,
      validation: candidate.validation, producer: candidate.producer, promotedAt: new Date().toISOString(), promotedBy: promoter, rationale,
      evidence: { artefactRegistryFile: "evidence/artefacts_registry.yaml", artefactManifestFile: "evidence/artefacts_manifest.json", promptFile: "evidence/prompt.txt", iteratedPromptFile, vocabularyFile, artefactsDirectory: "evidence/artefacts", instanceSetSnapshotsDirectory }
    };
    const recordPath = path.join(trustedDir(system.id), `${id}.json`);
    await fs.writeFile(recordPath, `${JSON.stringify(model, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
    await writeReproducibilityManifest(model);
    const updated = await updateCandidateStatus(candidate.id, "trusted");
    if (!updated) throw new Error("Trusted snapshot was created, but the source candidate could not be marked trusted.");
    return model;
  } catch (error) {
    await fs.rm(modelDir, { recursive: true, force: true });
    await fs.rm(path.join(trustedDir(system.id), `${id}.json`), { force: true });
    throw error;
  }
}
