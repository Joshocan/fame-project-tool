import { promises as fs } from "node:fs";
import path from "node:path";
import yaml from "js-yaml";
import { DomainVocabulary } from "./models";
import { createStorageId } from "./storage";

/**
 * Vocabularies live in two directories:
 *   - Built-ins:  <repo>/config/domain_vocabulary/*.yaml         (checked in, shared with the CLI)
 *   - Custom:     <fame_web>/storage/vocabularies/*.yaml         (uploaded via the web UI, per-install)
 *
 * When a user selects a vocabulary for a system we store only its
 * `id`; the actual YAML content is loaded at run time from wherever
 * it lives.
 */

const REPO_ROOT = process.env.FAME_REPO_ROOT
  ? path.resolve(process.env.FAME_REPO_ROOT)
  : path.resolve(process.cwd(), "..");

const builtinDir = path.join(REPO_ROOT, "config", "domain_vocabulary");
const customDir  = path.join(process.cwd(), "storage", "vocabularies");

async function ensureCustomDir(): Promise<void> {
  await fs.mkdir(customDir, { recursive: true });
}

async function scanDir(dir: string, source: "builtin" | "custom"): Promise<DomainVocabulary[]> {
  let entries: string[] = [];
  try {
    entries = await fs.readdir(dir);
  } catch {
    return [];
  }
  const out: DomainVocabulary[] = [];
  for (const name of entries) {
    if (!name.endsWith(".yaml") && !name.endsWith(".yml")) continue;
    const full = path.join(dir, name);
    let raw: string;
    try {
      raw = await fs.readFile(full, "utf8");
    } catch {
      continue;
    }
    let parsed: unknown;
    try {
      parsed = yaml.load(raw);
    } catch {
      continue;   // silently skip malformed YAML — the API POST endpoint validates on upload
    }
    if (!parsed || typeof parsed !== "object") continue;
    const p = parsed as Record<string, unknown>;
    const slug = typeof p.id === "string" && p.id.length > 0
      ? p.id
      : path.basename(name, path.extname(name));
    out.push({
      id: slug,
      version: typeof p.version === "string" ? p.version : undefined,
      displayName: typeof p.displayName === "string" ? p.displayName : slug,
      domainId: typeof p.domainId === "string" ? p.domainId : undefined,
      domain: typeof p.domain === "string" ? p.domain : undefined,
      description: typeof p.description === "string" ? p.description : undefined,
      path: full,
      source,
    });
  }
  return out;
}

export async function listVocabularies(): Promise<DomainVocabulary[]> {
  await ensureCustomDir();
  const [b, c] = await Promise.all([
    scanDir(builtinDir, "builtin"),
    scanDir(customDir, "custom"),
  ]);
  // Deduplicate: if a custom vocab shares an id with a builtin, the custom wins.
  const byId = new Map<string, DomainVocabulary>();
  for (const v of [...b, ...c]) byId.set(v.id, v);
  return [...byId.values()].sort((x, y) => x.displayName.localeCompare(y.displayName));
}

export async function getVocabularyById(id: string): Promise<DomainVocabulary | undefined> {
  const all = await listVocabularies();
  return all.find((v) => v.id === id);
}

/**
 * Read and parse a vocabulary's YAML content. Returned as an untyped
 * object so the pipeline / prompt-composer can inject it however it needs.
 */
export async function readVocabularyContent(id: string): Promise<Record<string, unknown> | undefined> {
  const v = await getVocabularyById(id);
  if (!v) return undefined;
  const raw = await fs.readFile(v.path, "utf8");
  return yaml.load(raw) as Record<string, unknown>;
}

export async function readVocabularyText(id: string): Promise<{ vocabulary: DomainVocabulary; yamlText: string } | undefined> {
  const vocabulary = await getVocabularyById(id);
  if (!vocabulary) return undefined;
  return { vocabulary, yamlText: await fs.readFile(vocabulary.path, "utf8") };
}

export async function saveCustomVocabularyText(id: string, yamlText: string): Promise<DomainVocabulary> {
  const vocabulary = await getVocabularyById(id);
  if (!vocabulary) throw new Error("Vocabulary not found.");
  if (vocabulary.source !== "custom") throw new Error("Built-in vocabularies are read-only. Create a custom copy first.");
  let parsed: unknown;
  try {
    parsed = yaml.load(yamlText);
  } catch (error) {
    throw new Error(`Vocabulary is not valid YAML: ${(error as Error).message}`);
  }
  if (!parsed || typeof parsed !== "object") throw new Error("Vocabulary must be a YAML mapping at the top level.");
  const record = parsed as Record<string, unknown>;
  if (record.id !== id) throw new Error("A custom vocabulary cannot change its id after creation.");
  if (record.domainId !== vocabulary.domainId) throw new Error("A custom vocabulary cannot change its domain.");
  await fs.writeFile(vocabulary.path, yamlText, "utf8");
  return vocabulary;
}

export async function cloneBuiltinVocabulary(id: string): Promise<DomainVocabulary> {
  const source = await readVocabularyText(id);
  if (!source) throw new Error("Vocabulary not found.");
  if (source.vocabulary.source !== "builtin") throw new Error("Only built-in vocabularies can be cloned.");
  return saveCustomVocabulary({
    yamlText: source.yamlText,
    preferredId: `${source.vocabulary.id}-custom`,
    displayName: `${source.vocabulary.displayName} (custom copy)`,
    domainId: source.vocabulary.domainId
  });
}

export type SaveCustomInput = {
  /** Optional preferred id; if collides with a builtin we suffix `-custom`. */
  preferredId?: string;
  displayName?: string;
  description?: string;
  domainId?: string;
  yamlText: string;
};

/**
 * Persist a user-uploaded vocabulary to the custom dir. Validates that
 * the payload is well-formed YAML. Returns the resulting DomainVocabulary
 * (with resolved on-disk path).
 */
export async function saveCustomVocabulary(input: SaveCustomInput): Promise<DomainVocabulary> {
  await ensureCustomDir();

  let parsed: unknown;
  try {
    parsed = yaml.load(input.yamlText);
  } catch (err) {
    throw new Error(`Vocabulary is not valid YAML: ${(err as Error).message}`);
  }
  if (!parsed || typeof parsed !== "object") {
    throw new Error("Vocabulary must be a YAML mapping at the top level.");
  }

  const p = parsed as Record<string, unknown>;
  // Prefer: input.preferredId > id in YAML > random slug
  let id =
    input.preferredId?.trim() ||
    (typeof p.id === "string" && p.id.length > 0 ? p.id : "") ||
    `vocab-${createStorageId().slice(0, 8)}`;

  id = id.replace(/[^a-zA-Z0-9._-]/g, "-").toLowerCase();

  // Avoid clobbering a builtin: if id already exists in built-ins, suffix.
  const builtins = await scanDir(builtinDir, "builtin");
  if (builtins.some((b) => b.id === id)) id = `${id}-custom`;

  const displayName =
    input.displayName?.trim() ||
    (typeof p.displayName === "string" ? p.displayName : id);
  const description =
    input.description?.trim() ||
    (typeof p.description === "string" ? p.description : undefined);

  // Merge id/displayName/description back into the YAML content
  const merged: Record<string, unknown> = {
    ...p,
    id,
    displayName,
    ...(input.domainId ? { domainId: input.domainId } : {}),
    ...(description ? { description } : {})
  };
  const outText = yaml.dump(merged, { lineWidth: 100 });

  const filePath = path.join(customDir, `${id}.yaml`);
  await fs.writeFile(filePath, outText, "utf8");

  return {
    id,
    version: typeof merged.version === "string" ? merged.version : undefined,
    displayName,
    domainId: typeof merged.domainId === "string" ? merged.domainId : undefined,
    domain: typeof merged.domain === "string" ? merged.domain : undefined,
    description,
    path: filePath,
    source: "custom"
  };
}
