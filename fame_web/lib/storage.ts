import { randomBytes, randomUUID } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";
import {
  BundleRecord,
  SystemDeletionImpact,
  SystemFile,
  SystemRecord,
  RunRecord,
  WorkflowStep
} from "./models";

const storageDir = path.join(process.cwd(), "storage");
const uploadsDir = path.join(storageDir, "uploads");
const systemsDir = path.join(storageDir, "systems");
const bundlesFile = path.join(storageDir, "bundles.json");
const runsFile = path.join(storageDir, "runs.json");
const systemsFile = path.join(storageDir, "systems.json");

async function ensureFile(filePath: string) {
  await fs.mkdir(storageDir, { recursive: true });
  try {
    await fs.access(filePath);
  } catch {
    await fs.writeFile(filePath, "[]\n", "utf8");
  }
}

const fileLocks = new Map<string, Promise<unknown>>();

function withFileLock<T>(filePath: string, task: () => Promise<T>): Promise<T> {
  const prev = fileLocks.get(filePath) ?? Promise.resolve();
  const next = prev.then(task, task);
  fileLocks.set(
    filePath,
    next.catch(() => undefined).finally(() => {
      if (fileLocks.get(filePath) === next) fileLocks.delete(filePath);
    })
  );
  return next;
}

async function readCollection<T>(filePath: string): Promise<T[]> {
  await ensureFile(filePath);
  const raw = await fs.readFile(filePath, "utf8");
  return JSON.parse(raw) as T[];
}

async function writeCollection<T>(filePath: string, rows: T[]) {
  await ensureFile(filePath);
  await fs.writeFile(filePath, `${JSON.stringify(rows, null, 2)}\n`, "utf8");
}

async function mutateCollection<T, R>(
  filePath: string,
  mutator: (rows: T[]) => Promise<{ rows: T[]; result: R }> | { rows: T[]; result: R }
): Promise<R> {
  return withFileLock(filePath, async () => {
    const rows = await readCollection<T>(filePath);
    const { rows: nextRows, result } = await mutator(rows);
    await writeCollection(filePath, nextRows);
    return result;
  });
}

export function getUploadsRoot() {
  return uploadsDir;
}

export function getSystemFilesDir(systemId: string) {
  return path.join(systemsDir, systemId);
}

export function createStorageId() {
  return randomUUID();
}

export function createRunId(): string {
  const iso = new Date().toISOString(); // "2026-08-22T14:30:45.123Z"
  const date = iso.slice(0, 10).replace(/-/g, ""); // "20260822"
  const time = iso.slice(11, 19).replace(/:/g, ""); // "143045"
  const suffix = randomBytes(2).toString("hex"); // "a4f2"
  return `run-${date}-${time}-${suffix}`;
}

export function createSystemId(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[_\s]+/g, "-")       // underscores and spaces → hyphens
    .replace(/[^a-z0-9-]/g, "")    // strip everything else
    .replace(/-{2,}/g, "-")        // collapse consecutive hyphens
    .replace(/^-+|-+$/g, "")       // trim leading/trailing hyphens
    .slice(0, 40);                  // cap length
  const suffix = randomBytes(2).toString("hex");
  return slug ? `${slug}-${suffix}` : `system-${suffix}`;
}

export async function listSystems(options: { includeArchived?: boolean } = {}): Promise<SystemRecord[]> {
  const systems = await readCollection<SystemRecord>(systemsFile);
  return options.includeArchived ? systems : systems.filter((system) => !system.archivedAt);
}

export async function getSystem(id: string): Promise<SystemRecord | undefined> {
  const systems = await listSystems({ includeArchived: true });
  return systems.find((c) => c.id === id);
}

export async function createSystem(name?: string): Promise<SystemRecord> {
  return mutateCollection<SystemRecord, SystemRecord>(systemsFile, (systems) => {
    const systemName = name ?? `System_${systems.length + 1}`;
    const now = new Date().toISOString();
    const system: SystemRecord = {
      id: createSystemId(systemName),
      name: systemName,
      files: [],
      domainId: "healthcare",
      createdAt: now,
      updatedAt: now
    };
    return { rows: [...systems, system], result: system };
  });
}

export async function updateSystem(
  id: string,
  patch: Partial<Pick<SystemRecord, "name" | "vocabularyId" | "domainId" | "archivedAt">>
): Promise<SystemRecord | undefined> {
  return mutateCollection<SystemRecord, SystemRecord | undefined>(systemsFile, (systems) => {
    const idx = systems.findIndex((c) => c.id === id);
    if (idx === -1) return { rows: systems, result: undefined };
    const next = [...systems];
    next[idx] = { ...next[idx], ...patch, updatedAt: new Date().toISOString() };
    return { rows: next, result: next[idx] };
  });
}

export async function getSystemDeletionImpact(id: string): Promise<SystemDeletionImpact | undefined> {
  const system = await getSystem(id);
  if (!system) return undefined;
  const bundles = (await listBundles()).filter((bundle) => bundle.sourceType === "system" && bundle.sourceId === id);
  const bundleIds = new Set(bundles.map((bundle) => bundle.id));
  const runs = (await listRuns()).filter((run) => bundleIds.has(run.bundleId));
  const systemDir = getSystemFilesDir(system.id);
  const candidateDir = path.join(systemDir, "candidates");
  const trustedDir = path.join(systemDir, "trusted");
  const countJson = async (dir: string) => {
    try {
      return (await fs.readdir(dir)).filter((entry) => entry.endsWith(".json")).length;
    } catch {
      return 0;
    }
  };
  const [candidateCount, trustedModelCount] = await Promise.all([countJson(candidateDir), countJson(trustedDir)]);
  return {
    artefactCount: system.files.length,
    bundleCount: bundles.length,
    runCount: runs.length,
    candidateCount,
    trustedModelCount
  };
}

/** Permanently removes a system and every locally-owned record/workspace linked to it. */
export async function permanentlyDeleteSystem(id: string): Promise<SystemDeletionImpact | undefined> {
  const system = await getSystem(id);
  const impact = await getSystemDeletionImpact(id);
  if (!system || !impact) return undefined;

  const bundles = (await listBundles()).filter((bundle) => bundle.sourceType === "system" && bundle.sourceId === id);
  const bundleIds = new Set(bundles.map((bundle) => bundle.id));
  const runs = (await listRuns()).filter((run) => bundleIds.has(run.bundleId));

  // All paths are derived from persisted system/run ids, never directly from request input.
  await fs.rm(getSystemFilesDir(system.id), { recursive: true, force: true });
  await Promise.all(runs.map((run) => fs.rm(path.join(storageDir, "runs", run.id), { recursive: true, force: true })));

  await mutateCollection<SystemRecord, void>(systemsFile, (systems) => ({
    rows: systems.filter((row) => row.id !== id),
    result: undefined
  }));
  await mutateCollection<BundleRecord, void>(bundlesFile, (rows) => ({
    rows: rows.filter((bundle) => !bundleIds.has(bundle.id)),
    result: undefined
  }));
  await mutateCollection<RunRecord, void>(runsFile, (rows) => ({
    rows: rows.filter((run) => !bundleIds.has(run.bundleId)),
    result: undefined
  }));
  return impact;
}

export async function addFileToSystem(systemId: string, file: SystemFile): Promise<SystemRecord | undefined> {
  return mutateCollection<SystemRecord, SystemRecord | undefined>(systemsFile, (systems) => {
    const idx = systems.findIndex((c) => c.id === systemId);
    if (idx === -1) return { rows: systems, result: undefined };
    const next = [...systems];
    next[idx] = {
      ...next[idx],
      files: [...next[idx].files, file],
      updatedAt: new Date().toISOString()
    };
    return { rows: next, result: next[idx] };
  });
}

export async function removeFileFromSystem(systemId: string, fileId: string): Promise<SystemRecord | undefined> {
  return mutateCollection<SystemRecord, SystemRecord | undefined>(systemsFile, (systems) => {
    const idx = systems.findIndex((c) => c.id === systemId);
    if (idx === -1) return { rows: systems, result: undefined };
    const next = [...systems];
    next[idx] = {
      ...next[idx],
      files: next[idx].files.filter((f) => f.id !== fileId),
      updatedAt: new Date().toISOString()
    };
    return { rows: next, result: next[idx] };
  });
}

/** Update system-file metadata without changing the artefact bytes on disk. */
export async function updateSystemFile(
  systemId: string,
  fileId: string,
  patch: Partial<Pick<SystemFile, "kindOverride">>
): Promise<SystemRecord | undefined> {
  return mutateCollection<SystemRecord, SystemRecord | undefined>(systemsFile, (systems) => {
    const systemIndex = systems.findIndex((system) => system.id === systemId);
    if (systemIndex === -1) return { rows: systems, result: undefined };
    const fileIndex = systems[systemIndex].files.findIndex((file) => file.id === fileId);
    if (fileIndex === -1) return { rows: systems, result: undefined };
    const next = [...systems];
    const files = [...next[systemIndex].files];
    files[fileIndex] = { ...files[fileIndex], ...patch };
    next[systemIndex] = { ...next[systemIndex], files, updatedAt: new Date().toISOString() };
    return { rows: next, result: next[systemIndex] };
  });
}

export async function listBundles(): Promise<BundleRecord[]> {
  return readCollection<BundleRecord>(bundlesFile);
}

export async function getBundle(id: string): Promise<BundleRecord | undefined> {
  const bundles = await listBundles();
  return bundles.find((bundle) => bundle.id === id);
}

export async function createBundle(input: Omit<BundleRecord, "id" | "createdAt">) {
  return mutateCollection<BundleRecord, BundleRecord>(bundlesFile, (bundles) => {
    const bundle: BundleRecord = {
      id: createStorageId(),
      createdAt: new Date().toISOString(),
      ...input
    };
    return { rows: [...bundles, bundle], result: bundle };
  });
}

export async function listRuns(): Promise<RunRecord[]> {
  return readCollection<RunRecord>(runsFile);
}

export async function getRun(id: string): Promise<RunRecord | undefined> {
  const runs = await listRuns();
  return runs.find((run) => run.id === id);
}

export async function createRun(input: Omit<RunRecord, "id" | "createdAt" | "updatedAt">) {
  return mutateCollection<RunRecord, RunRecord>(runsFile, (runs) => {
    const now = new Date().toISOString();
    const run: RunRecord = {
      id: createRunId(),
      createdAt: now,
      updatedAt: now,
      ...input
    };
    return { rows: [...runs, run], result: run };
  });
}

export async function updateRun(id: string, patch: Partial<RunRecord>) {
  return mutateCollection<RunRecord, RunRecord | undefined>(runsFile, (runs) => {
    const index = runs.findIndex((run) => run.id === id);
    if (index === -1) return { rows: runs, result: undefined };
    const next = [...runs];
    next[index] = { ...next[index], ...patch, updatedAt: new Date().toISOString() };
    return { rows: next, result: next[index] };
  });
}

/** Atomically claim a newly-created run so duplicate execute requests cannot spawn two pipelines. */
export async function claimRunForExecution(
  id: string,
  steps: WorkflowStep[]
): Promise<RunRecord | "busy" | undefined> {
  return mutateCollection<RunRecord, RunRecord | "busy" | undefined>(runsFile, (runs) => {
    const index = runs.findIndex((run) => run.id === id);
    if (index === -1) return { rows: runs, result: undefined };
    if (runs[index].status !== "created") return { rows: runs, result: "busy" };

    const next = [...runs];
    next[index] = {
      ...next[index],
      status: "preprocessing",
      steps,
      progress: {
        totalCandidates: runs[index].runCount,
        completedCandidates: 0,
        startedAt: new Date().toISOString()
      },
      errorMessage: undefined,
      exitCode: undefined,
      updatedAt: new Date().toISOString()
    };
    return { rows: next, result: next[index] };
  });
}
