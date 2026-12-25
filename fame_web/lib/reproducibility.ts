import { createHash } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";
import yaml from "js-yaml";
import type { ManifestVerification, ReproducibilityManifest, TrustedModel } from "./models";
import { getRun, getSystem, getSystemFilesDir } from "./storage";

const modelDir = (model: TrustedModel) => path.join(getSystemFilesDir(model.systemId), "trusted", model.id);
const manifestPath = (model: TrustedModel) => path.join(modelDir(model), "manifest.json");
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const digestJson = (value: unknown) => digest(JSON.stringify(value));
const digestFile = async (filePath: string) => digest(await fs.readFile(filePath));

async function copiedArtefacts(model: TrustedModel): Promise<ReproducibilityManifest["evidence"]["artefacts"]> {
  const root = modelDir(model);
  const raw = JSON.parse(await fs.readFile(path.join(root, model.evidence.artefactManifestFile), "utf8")) as unknown;
  if (!Array.isArray(raw)) return [];
  const artefacts = [] as ReproducibilityManifest["evidence"]["artefacts"];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const record = item as Record<string, unknown>;
    const sourcePath = typeof record.snapshotPath === "string" ? record.snapshotPath : "";
    const relative = path.join(model.evidence.artefactsDirectory, path.basename(sourcePath));
    const target = path.join(root, relative);
    artefacts.push({ id: String(record.id ?? ""), filename: String(record.filename ?? path.basename(sourcePath)), path: relative, sha256: await digestFile(target) });
  }
  return artefacts;
}

async function optionalHash(root: string, relative?: string): Promise<string | undefined> {
  if (!relative) return undefined;
  try { return await digestFile(path.join(root, relative)); } catch { return undefined; }
}

async function filesUnder(root: string, relative: string): Promise<string[]> {
  const directory = path.join(root, relative);
  try {
    const entries = await fs.readdir(directory, { withFileTypes: true });
    const nested = await Promise.all(entries.map(async (entry) => entry.isDirectory() ? filesUnder(root, path.join(relative, entry.name)) : [path.join(relative, entry.name)]));
    return nested.flat();
  } catch { return []; }
}

export async function createReproducibilityManifest(model: TrustedModel): Promise<ReproducibilityManifest> {
  const root = modelDir(model);
  const [system, run] = await Promise.all([getSystem(model.systemId), getRun(model.sourceRunId)]);
  const registryHash = await digestFile(path.join(root, model.evidence.artefactRegistryFile));
  const promptHash = await digestFile(path.join(root, model.evidence.promptFile));
  const iteratedPromptHash = await optionalHash(root, model.evidence.iteratedPromptFile);
  const vocabularyHash = await optionalHash(root, model.evidence.vocabularyFile);
  let vocabularyId: string | undefined; let vocabularyVersion: string | undefined;
  if (model.evidence.vocabularyFile) {
    try { const doc = yaml.load(await fs.readFile(path.join(root, model.evidence.vocabularyFile), "utf8")) as Record<string, unknown>; vocabularyId = typeof doc?.id === "string" ? doc.id : undefined; vocabularyVersion = typeof doc?.version === "string" ? doc.version : undefined; } catch { /* integrity verification will surface it */ }
  }
  const files: ReproducibilityManifest["integrity"]["files"] = [];
  for (const relative of [model.evidence.artefactRegistryFile, model.evidence.artefactManifestFile, model.evidence.promptFile, model.evidence.iteratedPromptFile, model.evidence.vocabularyFile].filter((item): item is string => Boolean(item))) files.push({ path: relative, sha256: await digestFile(path.join(root, relative)) });
  if (model.evidence.instanceSetSnapshotsDirectory) for (const relative of await filesUnder(root, model.evidence.instanceSetSnapshotsDirectory)) files.push({ path: relative, sha256: await digestFile(path.join(root, relative)) });
  return {
    manifestVersion: "1", trustedModelId: model.id, trustedModelVersion: model.version, createdAt: new Date().toISOString(),
    source: { systemId: model.systemId, candidateId: model.sourceCandidateId, runId: model.sourceRunId },
    construction: { pipelinePresetId: model.producer.pipelinePresetId, llmProvider: model.producer.llmProvider, llmModel: model.producer.llmModel, runCount: run?.runCount, promptId: run?.promptId },
    domain: { domainId: system?.domainId, vocabularyId, vocabularyVersion, vocabularySha256: vocabularyHash },
    evidence: { artefactRegistrySha256: registryHash, artefacts: await copiedArtefacts(model), promptSha256: promptHash, iteratedPromptSha256: iteratedPromptHash },
    integrity: { modelJsonSha256: digestJson(model.modelJson), validationSha256: digestJson(model.validation), files },
    validation: { status: model.validation.status, validatorVersion: model.validation.validatorVersion, validatedAt: model.validation.validatedAt },
    promotion: { promotedBy: model.promotedBy, promotedAt: model.promotedAt, rationale: model.rationale }
  };
}

export async function writeReproducibilityManifest(model: TrustedModel): Promise<ReproducibilityManifest> {
  const manifest = await createReproducibilityManifest(model);
  await fs.writeFile(manifestPath(model), `${JSON.stringify(manifest, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
  return manifest;
}

export async function readReproducibilityManifest(model: TrustedModel): Promise<ReproducibilityManifest | undefined> {
  try { return JSON.parse(await fs.readFile(manifestPath(model), "utf8")) as ReproducibilityManifest; } catch { return undefined; }
}

export async function verifyReproducibilityManifest(model: TrustedModel): Promise<ManifestVerification> {
  const manifest = await readReproducibilityManifest(model);
  const findings: ManifestVerification["findings"] = [];
  if (!manifest) return { status: "incomplete", verifiedAt: new Date().toISOString(), findings: [{ severity: "error", path: "manifest.json", message: "Manifest is missing or invalid." }] };
  if (manifest.trustedModelId !== model.id) findings.push({ severity: "error", path: "manifest.json", message: "Manifest belongs to a different trusted model." });
  if (digestJson(model.modelJson) !== manifest.integrity.modelJsonSha256) findings.push({ severity: "error", path: "modelJson", message: "Trusted model JSON hash does not match the manifest." });
  if (digestJson(model.validation) !== manifest.integrity.validationSha256) findings.push({ severity: "error", path: "validation", message: "Validation report hash does not match the manifest." });
  const root = modelDir(model);
  for (const file of manifest.integrity.files) {
    try { if (await digestFile(path.join(root, file.path)) !== file.sha256) findings.push({ severity: "error", path: file.path, message: "File hash differs from the manifest." }); }
    catch { findings.push({ severity: "error", path: file.path, message: "Required snapshot file is missing or unreadable." }); }
  }
  for (const artefact of manifest.evidence.artefacts) {
    try { if (await digestFile(path.join(root, artefact.path)) !== artefact.sha256) findings.push({ severity: "error", path: artefact.path, message: "Artefact snapshot hash differs from the manifest." }); }
    catch { findings.push({ severity: "error", path: artefact.path, message: "Artefact snapshot is missing or unreadable." }); }
  }
  return { status: findings.length ? "changed" : "intact", verifiedAt: new Date().toISOString(), findings };
}
