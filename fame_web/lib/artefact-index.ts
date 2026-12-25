import { promises as fs } from "node:fs";
import yaml from "js-yaml";
import type { LocatorHint } from "./artefact-kind";

/**
 * Resolve a ProvenanceLink locator against a stored artefact and return
 * the referenced text region. Downstream code (Group 4 — resolve-
 * provenance.ts) uses this to verify that an LLM-supplied `excerpt` is
 * actually a substring of the region it claims to quote.
 *
 * Locator schemes mirror the LocatorKind enum in core.graphql / §3 of
 * the extraction prompt: page | lineRange | jsonPointer | xpath |
 * heading | charOffset.
 */

export type LocatorInput = { kind: LocatorHint | "charOffset"; value: string };

export type ReadResult =
  | { ok: true; region: string }
  | { ok: false; reason: string };

export async function readArtefactRegion(
  storedPath: string,
  locator: LocatorInput
): Promise<ReadResult> {
  try {
    switch (locator.kind) {
      case "page": return await readPage(storedPath, locator.value);
      case "lineRange": return await readLineRange(storedPath, locator.value);
      case "jsonPointer": return await readJsonPointer(storedPath, locator.value);
      case "heading": return await readHeading(storedPath, locator.value);
      case "charOffset": return await readCharOffset(storedPath, locator.value);
      case "xpath": return { ok: false, reason: "xpath locator not yet supported" };
      default: return { ok: false, reason: `unknown locator kind: ${(locator as { kind: string }).kind}` };
    }
  } catch (err) {
    return { ok: false, reason: (err as Error).message };
  }
}

// ── page ────────────────────────────────────────────────────────────
// Reads the sidecar <storedPath>.pages.json produced by the upload
// route (maybeIndexPdfPages). Value is a 1-indexed page number.

async function readPage(storedPath: string, value: string): Promise<ReadResult> {
  const pageNum = Number.parseInt(value, 10);
  if (!Number.isFinite(pageNum) || pageNum < 1) {
    return { ok: false, reason: `invalid page number: ${value}` };
  }
  const indexPath = `${storedPath}.pages.json`;
  let raw: string;
  try {
    raw = await fs.readFile(indexPath, "utf8");
  } catch {
    return { ok: false, reason: "page index missing — PDF was not indexed on upload" };
  }
  const parsed = JSON.parse(raw) as { pages: Array<{ num: number; text: string }> };
  const page = parsed.pages.find((p) => p.num === pageNum);
  if (!page) return { ok: false, reason: `page ${pageNum} not found in index` };
  return { ok: true, region: page.text };
}

// ── lineRange ───────────────────────────────────────────────────────
// Value = "start-end", 1-indexed inclusive.

async function readLineRange(storedPath: string, value: string): Promise<ReadResult> {
  const m = value.match(/^(\d+)-(\d+)$/);
  if (!m) return { ok: false, reason: `invalid lineRange: ${value}` };
  const start = Number.parseInt(m[1], 10);
  const end = Number.parseInt(m[2], 10);
  if (start < 1 || end < start) return { ok: false, reason: `invalid lineRange bounds: ${value}` };
  const text = await fs.readFile(storedPath, "utf8");
  const lines = text.split(/\r?\n/);
  if (start > lines.length) return { ok: false, reason: `start line ${start} exceeds file length ${lines.length}` };
  const slice = lines.slice(start - 1, end).join("\n");
  return { ok: true, region: slice };
}

// ── charOffset ──────────────────────────────────────────────────────
// Value = "start-end", 0-indexed [start, end) — universal fallback.

async function readCharOffset(storedPath: string, value: string): Promise<ReadResult> {
  const m = value.match(/^(\d+)-(\d+)$/);
  if (!m) return { ok: false, reason: `invalid charOffset: ${value}` };
  const start = Number.parseInt(m[1], 10);
  const end = Number.parseInt(m[2], 10);
  if (end < start) return { ok: false, reason: `invalid charOffset bounds: ${value}` };
  const text = await fs.readFile(storedPath, "utf8");
  return { ok: true, region: text.slice(start, end) };
}

// ── jsonPointer ─────────────────────────────────────────────────────
// Value = RFC 6901 pointer against a YAML/JSON document.

async function readJsonPointer(storedPath: string, pointer: string): Promise<ReadResult> {
  const text = await fs.readFile(storedPath, "utf8");
  const doc = storedPath.toLowerCase().endsWith(".json")
    ? JSON.parse(text)
    : yaml.load(text);
  const target = resolveJsonPointer(doc, pointer);
  if (target === undefined) return { ok: false, reason: `pointer not found: ${pointer}` };
  return { ok: true, region: typeof target === "string" ? target : JSON.stringify(target, null, 2) };
}

function resolveJsonPointer(doc: unknown, pointer: string): unknown {
  if (pointer === "") return doc;
  if (!pointer.startsWith("/")) return undefined;
  const parts = pointer.slice(1).split("/").map((s) => s.replace(/~1/g, "/").replace(/~0/g, "~"));
  let cursor: unknown = doc;
  for (const part of parts) {
    if (cursor === null || cursor === undefined) return undefined;
    if (Array.isArray(cursor)) {
      const idx = Number.parseInt(part, 10);
      if (!Number.isFinite(idx)) return undefined;
      cursor = cursor[idx];
    } else if (typeof cursor === "object") {
      cursor = (cursor as Record<string, unknown>)[part];
    } else {
      return undefined;
    }
  }
  return cursor;
}

// ── heading ─────────────────────────────────────────────────────────
// Value = the verbatim heading text (with or without leading "# " markers).
// Returns everything from that heading up to (but not including) the next
// heading of equal or higher level. Markdown-focused; also works for any
// text file that uses `#`-prefixed section headers.

async function readHeading(storedPath: string, heading: string): Promise<ReadResult> {
  const text = await fs.readFile(storedPath, "utf8");
  const lines = text.split(/\r?\n/);
  const needle = heading.replace(/^#+\s*/, "").trim().toLowerCase();
  let startIdx = -1;
  let startLevel = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(#+)\s+(.*?)\s*$/);
    if (m && m[2].trim().toLowerCase() === needle) {
      startIdx = i;
      startLevel = m[1].length;
      break;
    }
  }
  if (startIdx === -1) return { ok: false, reason: `heading not found: ${heading}` };
  let endIdx = lines.length;
  for (let i = startIdx + 1; i < lines.length; i++) {
    const m = lines[i].match(/^(#+)\s+/);
    if (m && m[1].length <= startLevel) {
      endIdx = i;
      break;
    }
  }
  return { ok: true, region: lines.slice(startIdx, endIdx).join("\n") };
}
