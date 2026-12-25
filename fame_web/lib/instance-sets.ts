import { promises as fs } from "node:fs";
import path from "node:path";
import yaml from "js-yaml";
import type { InstanceSetFormat, InstanceSetRecord } from "./models";
import { createStorageId, getSystem, getSystemFilesDir } from "./storage";

const directory = (systemId: string) => path.join(getSystemFilesDir(systemId), "instance-sets");
const filePath = (systemId: string, id: string) => path.join(directory(systemId), `${id}.json`);
const formats: InstanceSetFormat[] = ["json", "yaml", "csv"];
export const isInstanceSetFormat = (value: unknown): value is InstanceSetFormat => typeof value === "string" && formats.includes(value as InstanceSetFormat);

async function read(systemId: string, id: string): Promise<InstanceSetRecord | undefined> {
  try { return JSON.parse(await fs.readFile(filePath(systemId, id), "utf8")) as InstanceSetRecord; } catch { return undefined; }
}

export async function listInstanceSets(systemId: string): Promise<InstanceSetRecord[]> {
  if (!await getSystem(systemId)) return [];
  try {
    const sets = await Promise.all((await fs.readdir(directory(systemId))).filter((name) => name.endsWith(".json")).map((name) => read(systemId, path.basename(name, ".json"))));
    return sets.filter((set): set is InstanceSetRecord => Boolean(set)).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  } catch { return []; }
}

export async function getInstanceSet(systemId: string, id: string) { return read(systemId, id); }

export function normaliseConceptIds(value: unknown): string[] {
  const raw = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
  return [...new Set(raw.filter((item): item is string => typeof item === "string").map((item) => item.trim()).filter(Boolean))];
}

export function formatForFilename(filename: string): InstanceSetFormat | undefined {
  const extension = path.extname(filename).toLowerCase();
  if (extension === ".json") return "json";
  if (extension === ".yaml" || extension === ".yml") return "yaml";
  if (extension === ".csv") return "csv";
  return undefined;
}

export async function createInstanceSet(input: Omit<InstanceSetRecord, "id" | "createdAt" | "updatedAt">): Promise<InstanceSetRecord> {
  const system = await getSystem(input.systemId);
  if (!system) throw new Error("System not found.");
  if (system.archivedAt) throw new Error("Restore this system before changing instance sets.");
  const now = new Date().toISOString();
  const record: InstanceSetRecord = { ...input, id: createStorageId(), targetConceptIds: normaliseConceptIds(input.targetConceptIds), createdAt: now, updatedAt: now };
  await fs.mkdir(directory(record.systemId), { recursive: true });
  await fs.writeFile(filePath(record.systemId, record.id), `${JSON.stringify(record, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
  return record;
}

export async function updateInstanceSet(systemId: string, id: string, patch: Partial<Pick<InstanceSetRecord, "content" | "targetConceptIds" | "includeInValidation" | "displayName">>): Promise<InstanceSetRecord | undefined> {
  const system = await getSystem(systemId);
  if (!system || system.archivedAt) return undefined;
  const existing = await read(systemId, id);
  if (!existing) return undefined;
  const next: InstanceSetRecord = { ...existing, ...patch, targetConceptIds: patch.targetConceptIds ? normaliseConceptIds(patch.targetConceptIds) : existing.targetConceptIds, updatedAt: new Date().toISOString() };
  await fs.writeFile(filePath(systemId, id), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  return next;
}

type ParsedInstanceSet = { instances: Array<Record<string, unknown>>; contentTargetConceptIds: string[] };
function parseCsv(content: string): Array<Record<string, unknown>> {
  const rows: string[][] = []; let row: string[] = []; let cell = ""; let quoted = false;
  for (let index = 0; index < content.length; index++) {
    const char = content[index]; const next = content[index + 1];
    if (char === '"' && quoted && next === '"') { cell += '"'; index++; continue; }
    if (char === '"') { quoted = !quoted; continue; }
    if (char === "," && !quoted) { row.push(cell.trim()); cell = ""; continue; }
    if ((char === "\n" || char === "\r") && !quoted) { if (char === "\r" && next === "\n") index++; row.push(cell.trim()); if (row.some(Boolean)) rows.push(row); row = []; cell = ""; continue; }
    cell += char;
  }
  row.push(cell.trim()); if (row.some(Boolean)) rows.push(row);
  const [columns, ...records] = rows; if (!columns) return [];
  return records.map((record) => Object.fromEntries(columns.map((column, index) => [column, record[index] ?? ""])));
}

export function parseInstanceSet(record: InstanceSetRecord): ParsedInstanceSet {
  if (record.format === "csv") return { instances: parseCsv(record.content), contentTargetConceptIds: [] };
  const parsed = (record.format === "yaml" ? yaml.load(record.content) : JSON.parse(record.content)) as unknown;
  const data = Array.isArray(parsed) ? { instances: parsed } : parsed && typeof parsed === "object" ? parsed as Record<string, unknown> : {};
  const instances = Array.isArray(data.instances) ? data.instances.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  return { instances, contentTargetConceptIds: normaliseConceptIds(data.concept ?? data.conceptIds) };
}
