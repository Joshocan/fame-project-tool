/**
 * Two-tier health checks:
 *   Tier 1 — presence: env var set OR api_keys/*.txt readable (fast, auto).
 *   Tier 2 — reachability: on-demand ping of each provider's free /models
 *   endpoint. Results are cached in storage/logs/api-keys-verified.json and
 *   merged into the report; they are NEVER auto-refreshed.
 */

import { promises as fsp, readFileSync } from "node:fs";
import path from "node:path";

export type ProviderId = "anthropic" | "openai" | "gemini" | "ollama";

export type VerificationStatus = "ok" | "failed" | "pending";

export type VerificationResult = {
  status: VerificationStatus;
  detail: string;
  verifiedAt: string;         // ISO timestamp
};

export type Check = {
  name: string;
  ok: boolean;
  detail: string;
  provider?: ProviderId;      // set on the three API-key rows
  verification?: VerificationResult;
};

export type HealthReport = {
  checks: Check[];
  fetched_at: string;
};

const REPO_ROOT = process.env.FAME_REPO_ROOT
  ? path.resolve(process.env.FAME_REPO_ROOT)
  : path.resolve(process.cwd(), "..");

const CHROMA_URL = (process.env.CHROMA_URL ?? "http://localhost:8000").replace(/\/$/, "");
const OLLAMA_URL = (process.env.OLLAMA_URL ?? "http://localhost:11434").replace(/\/$/, "");
const NEO4J_URL  = (process.env.NEO4J_HTTP_URL ?? "http://localhost:7474").replace(/\/$/, "");

const TIMEOUT_MS = 3000;
const VERIFY_TIMEOUT_MS = 5000;

const VERIFICATIONS_PATH = path.join(process.cwd(), "storage", "logs", "api-keys-verified.json");

// ── provider registry ──────────────────────────────────────────────
type ProviderMeta = {
  name: string;                // human-readable check name
  envVar: string;
  keyFile: string;
  verify: (key: string) => Promise<{ ok: boolean; detail: string }>;
};

const providers: Record<ProviderId, ProviderMeta> = {
  anthropic: {
    name: "Anthropic API key",
    envVar: "ANTHROPIC_API_KEY",
    keyFile: "anthropic_key.txt",
    verify: (key) => verifyAnthropic(key),
  },
  openai: {
    name: "OpenAI API key",
    envVar: "OPENAI_API_KEY",
    keyFile: "openai_key.txt",
    verify: (key) => verifyOpenAI(key),
  },
  gemini: {
    name: "Gemini API key",
    envVar: "GEMINI_API_KEY",
    keyFile: "gemini_key.txt",
    verify: (key) => verifyGemini(key),
  },
  ollama: {
    name: "Ollama API key",
    envVar: "OLLAMA_API_KEY",
    keyFile: "ollama_key.txt",
    verify: (key) => verifyOllama(key),
  },
};

// ── tier 1: presence (sync, cheap) ─────────────────────────────────

function resolveKey(envVar: string, keyFile: string): { key?: string; source: "env" | "file" | "missing" } {
  const envValue = (process.env[envVar] ?? "").trim();
  if (envValue) return { key: envValue, source: "env" };
  try {
    const fileValue = readFileSync(path.join(REPO_ROOT, "api_keys", keyFile), "utf8").trim();
    if (fileValue) return { key: fileValue, source: "file" };
  } catch { /* not readable → missing */ }
  return { source: "missing" };
}

/**
 * Return a configured provider credential for the local subprocess only.
 * Callers must not persist or log the returned value.
 */
export function getProviderApiKey(providerId: ProviderId): string | undefined {
  const meta = providers[providerId];
  return resolveKey(meta.envVar, meta.keyFile).key;
}

function presenceCheck(providerId: ProviderId): Check {
  const meta = providers[providerId];
  const { source } = resolveKey(meta.envVar, meta.keyFile);
  if (source === "env") {
    return { name: meta.name, ok: true, detail: `${meta.envVar} environment variable set`, provider: providerId };
  }
  if (source === "file") {
    return {
      name: meta.name,
      ok: true,
      detail: `${meta.envVar} environment variable not set; loaded from api_keys/${meta.keyFile}`,
      provider: providerId,
    };
  }
  return {
    name: meta.name,
    ok: false,
    detail: `${meta.envVar} environment variable not set and api_keys/${meta.keyFile} missing/empty`,
    provider: providerId,
  };
}

// ── tier 2: reachability (provider-side, on-demand only) ───────────

async function pingModels(url: string, headers: Record<string, string>): Promise<{ ok: boolean; detail: string }> {
  const ctrl = new AbortController();
  const timeout = setTimeout(() => ctrl.abort(), VERIFY_TIMEOUT_MS);
  try {
    const res = await fetch(url, { headers, cache: "no-store", signal: ctrl.signal });
    if (res.ok) return { ok: true, detail: `HTTP 200 from ${new URL(url).host}` };
    let bodySnippet = "";
    try { bodySnippet = (await res.text()).slice(0, 160); } catch { /* ignore */ }
    return { ok: false, detail: `HTTP ${res.status}${bodySnippet ? `: ${bodySnippet.replace(/\s+/g, " ").trim()}` : ""}` };
  } catch (err) {
    const msg = (err as Error).message ?? "network error";
    if (msg.includes("aborted")) return { ok: false, detail: "request timed out (5s)" };
    return { ok: false, detail: msg };
  } finally {
    clearTimeout(timeout);
  }
}

async function verifyAnthropic(key: string): Promise<{ ok: boolean; detail: string }> {
  return pingModels("https://api.anthropic.com/v1/models", {
    "x-api-key": key,
    "anthropic-version": "2023-06-01",
  });
}

async function verifyOpenAI(key: string): Promise<{ ok: boolean; detail: string }> {
  return pingModels("https://api.openai.com/v1/models", {
    Authorization: `Bearer ${key}`,
  });
}

async function verifyGemini(key: string): Promise<{ ok: boolean; detail: string }> {
  return pingModels(`https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(key)}`, {});
}

async function verifyOllama(key: string): Promise<{ ok: boolean; detail: string }> {
  return pingModels("https://ollama.com/api/tags", {
    Authorization: `Bearer ${key}`,
  });
}

// ── tier 2: cache (persist across page reloads) ────────────────────

type VerificationStore = Partial<Record<ProviderId, VerificationResult>>;

async function readStore(): Promise<VerificationStore> {
  try {
    const raw = await fsp.readFile(VERIFICATIONS_PATH, "utf8");
    return JSON.parse(raw) as VerificationStore;
  } catch { return {}; }
}

async function writeStore(store: VerificationStore): Promise<void> {
  await fsp.mkdir(path.dirname(VERIFICATIONS_PATH), { recursive: true });
  await fsp.writeFile(VERIFICATIONS_PATH, JSON.stringify(store, null, 2), "utf8");
}

/** Run reachability against the provider and persist the result. */
export async function verifyProviderKey(providerId: ProviderId): Promise<VerificationResult> {
  const meta = providers[providerId];
  const { key, source } = resolveKey(meta.envVar, meta.keyFile);
  const at = new Date().toISOString();
  if (!key) {
    const result: VerificationResult = {
      status: "failed",
      detail: `no key available (${meta.envVar} unset and api_keys/${meta.keyFile} missing)`,
      verifiedAt: at,
    };
    const store = await readStore();
    store[providerId] = result;
    await writeStore(store);
    return result;
  }
  const outcome = await meta.verify(key);
  const result: VerificationResult = {
    status: outcome.ok ? "ok" : "failed",
    detail: `${outcome.detail} · key from ${source === "env" ? "environment variable" : `api_keys/${meta.keyFile}`}`,
    verifiedAt: at,
  };
  const store = await readStore();
  store[providerId] = result;
  await writeStore(store);
  return result;
}

// ── health report ──────────────────────────────────────────────────

async function probe(name: string, url: string): Promise<Check> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const r = await fetch(url, { signal: ctrl.signal, cache: "no-store" });
    if (r.ok) return { name, ok: true, detail: url };
    return { name, ok: false, detail: `${url} → HTTP ${r.status}` };
  } catch (err) {
    const msg = (err as Error).message;
    if (msg.includes("aborted")) return { name, ok: false, detail: `${url} → timeout` };
    return { name, ok: false, detail: `${url} → not reachable` };
  } finally {
    clearTimeout(t);
  }
}

export async function getHealthReport(): Promise<HealthReport> {
  const [chroma, ollama, neo4j, store] = await Promise.all([
    probe("Chroma", `${CHROMA_URL}/api/v2/heartbeat`),
    probe("Ollama", `${OLLAMA_URL}/api/tags`),
    probe("Neo4j",  `${NEO4J_URL}/`),
    readStore(),
  ]);
  const keyRows: Check[] = (Object.keys(providers) as ProviderId[]).map((id) => {
    const check = presenceCheck(id);
    if (store[id]) check.verification = store[id];
    return check;
  });
  return {
    checks: [chroma, ollama, neo4j, ...keyRows],
    fetched_at: new Date().toISOString(),
  };
}
