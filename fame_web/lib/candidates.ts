import { promises as fs } from "node:fs";
import path from "node:path";
import type { CandidateRecord, CandidateSummary } from "./models";
import { createStorageId, getBundle, getRun, getSystem, getSystemFilesDir, listSystems } from "./storage";

function candidateDir(systemId: string): string {
  return path.join(getSystemFilesDir(systemId), "candidates");
}

function isCandidateRecord(value: unknown): value is CandidateRecord {
  return Boolean(value) && typeof value === "object" &&
    typeof (value as CandidateRecord).id === "string" &&
    typeof (value as CandidateRecord).runId === "string" &&
    typeof (value as CandidateRecord).systemId === "string" &&
    typeof (value as CandidateRecord).ordinal === "number";
}

async function readCandidate(filePath: string): Promise<CandidateRecord | undefined> {
  try {
    const value = JSON.parse(await fs.readFile(filePath, "utf8")) as unknown;
    return isCandidateRecord(value) ? value : undefined;
  } catch {
    return undefined;
  }
}

export async function createCandidate(input: {
  runId: string;
  systemId: string;
  ordinal: number;
  modelJson: Record<string, unknown>;
  exitCode: number;
  producer: CandidateRecord["producer"];
}): Promise<CandidateRecord> {
  const [system, run] = await Promise.all([getSystem(input.systemId), getRun(input.runId)]);
  if (!system) throw new Error("System not found for candidate.");
  if (system.archivedAt) throw new Error("Cannot create candidates for an archived system.");
  if (!run) throw new Error("Run not found for candidate.");
  const bundle = await getBundle(run.bundleId);
  if (bundle?.sourceType !== "system" || bundle.sourceId !== input.systemId) {
    throw new Error("Run does not belong to the candidate system.");
  }

  const record: CandidateRecord = {
    id: createStorageId(),
    displayName: `Candidate ${String(input.ordinal).padStart(2, "0")}`,
    runId: input.runId,
    systemId: input.systemId,
    ordinal: input.ordinal,
    modelJson: input.modelJson,
    producedAt: new Date().toISOString(),
    exitCode: input.exitCode,
    status: "produced",
    producer: input.producer
  };
  const dir = candidateDir(input.systemId);
  await fs.mkdir(dir, { recursive: true });
  await fs.writeFile(path.join(dir, `${record.id}.json`), `${JSON.stringify(record, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
  return record;
}

export async function listCandidatesForSystem(systemId: string): Promise<CandidateRecord[]> {
  if (!await getSystem(systemId)) return [];
  let names: string[];
  try {
    names = await fs.readdir(candidateDir(systemId));
  } catch {
    return [];
  }
  const records = await Promise.all(names.filter((name) => name.endsWith(".json")).map((name) => readCandidate(path.join(candidateDir(systemId), name))));
  return records.filter((record): record is CandidateRecord => Boolean(record))
    .sort((left, right) => right.producedAt.localeCompare(left.producedAt));
}

export async function listCandidatesForRun(systemId: string, runId: string): Promise<CandidateRecord[]> {
  return (await listCandidatesForSystem(systemId)).filter((candidate) => candidate.runId === runId);
}

export function candidateSummary(candidate: CandidateRecord): CandidateSummary {
  const { modelJson: _modelJson, validation: _validation, ...summary } = candidate;
  return summary;
}

export async function getCandidate(id: string): Promise<CandidateRecord | undefined> {
  const systems = await listSystems({ includeArchived: true });
  for (const system of systems) {
    const candidate = await readCandidate(path.join(candidateDir(system.id), `${id}.json`));
    if (candidate) return candidate;
  }
  return undefined;
}

/** Persist validation metadata only; `modelJson` is intentionally never changed. */
export async function updateCandidateValidation(
  id: string,
  validation: NonNullable<CandidateRecord["validation"]>,
  status: Extract<CandidateRecord["status"], "validated" | "needs_repair">
): Promise<CandidateRecord | undefined> {
  const candidate = await getCandidate(id);
  if (!candidate || candidate.status === "trusted" || candidate.status === "rejected") return undefined;
  const next: CandidateRecord = { ...candidate, status, validation };
  await fs.writeFile(path.join(candidateDir(candidate.systemId), `${candidate.id}.json`), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  return next;
}

export async function updateCandidateStatus(id: string, status: CandidateRecord["status"]): Promise<CandidateRecord | undefined> {
  const candidate = await getCandidate(id);
  if (!candidate) return undefined;
  const next: CandidateRecord = { ...candidate, status };
  await fs.writeFile(path.join(candidateDir(candidate.systemId), `${candidate.id}.json`), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  return next;
}

/** Persist a controlled human triage decision without changing the model JSON. */
export async function changeCandidateStatus(input: {
  id: string;
  status: CandidateRecord["status"];
  changedBy: string;
  rationale?: string;
}): Promise<CandidateRecord | undefined> {
  const candidate = await getCandidate(input.id);
  if (!candidate || candidate.status === "trusted") return undefined;
  const changedAt = new Date().toISOString();
  const next: CandidateRecord = {
    ...candidate,
    status: input.status,
    statusHistory: [...(candidate.statusHistory ?? []), {
      from: candidate.status,
      to: input.status,
      changedAt,
      changedBy: input.changedBy,
      rationale: input.rationale,
      source: "manual"
    }]
  };
  await fs.writeFile(path.join(candidateDir(candidate.systemId), `${candidate.id}.json`), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  return next;
}
