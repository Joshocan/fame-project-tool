/**
 * Heuristic mapping from a filename → ArtefactKind, matching the
 * extensible enum in the core metamodel (see CORE-METAMODEL.md §4).
 * Used to auto-populate the registry entries the runner passes into
 * the extraction prompt.
 *
 * Kept intentionally cheap and pure. When we add the per-file kind
 * editor to the UI, `SystemFile.kind` will take precedence and
 * this fallback only runs for files that haven't been manually set.
 */

export type ArtefactKind =
  | "apiDoc"
  | "schema"
  | "requirement"
  | "manual"
  | "workflowDoc"
  | "integrationGuide"
  | "profile"
  | "log";

export const artefactKinds: ArtefactKind[] = ["apiDoc", "schema", "requirement", "manual", "workflowDoc", "integrationGuide", "profile", "log"];
export function isArtefactKind(value: unknown): value is ArtefactKind {
  return typeof value === "string" && artefactKinds.includes(value as ArtefactKind);
}

/**
 * Locator scheme the LLM should prefer for a given artefact. Mirrors
 * the LocatorKind enum in core.graphql / §3 of the extraction prompt.
 * Injected into the registry as `locatorHint` so the LLM picks a
 * resolvable locator per artefact (see rule P2).
 */
export type LocatorHint =
  | "page"         // pdf
  | "heading"      // markdown
  | "jsonPointer"  // yaml / json
  | "xpath"        // xml / xsd
  | "lineRange";   // code / plain text / fallback

/** Detect an ArtefactKind from a filename. Never throws. */
export function detectArtefactKind(filename: string): ArtefactKind {
  const name = filename.toLowerCase();
  const ext = name.slice(name.lastIndexOf(".") + 1);

  // Profile files (FHIR StructureDefinitions, no-basis-*)
  if (/(fhir|profile|no[_-]?basis)/.test(name) && (ext === "json" || ext === "xml")) {
    return "profile";
  }

  // Schema-like formats (DB, XSD, JSON Schema)
  if (["sql", "xsd", "ddl", "graphql", "gql"].includes(ext)) return "schema";
  if (/(schema|model|structure|erd)/.test(name)) return "schema";

  // API docs (OpenAPI / GraphQL SDL / REST reference)
  if (ext === "yaml" || ext === "yml") {
    if (/(openapi|swagger|api|endpoints)/.test(name)) return "apiDoc";
    return "schema";                                   // most YAML-schema files
  }
  if (ext === "json") {
    if (/(openapi|swagger|api)/.test(name)) return "apiDoc";
    return "schema";
  }

  // Workflow / process docs
  if (/(workflow|process|flow|journey)/.test(name)) return "workflowDoc";

  // Integration guides
  if (/(integration|connector|adapter)/.test(name)) return "integrationGuide";

  // Requirements (functional/non-functional spec)
  if (/(requirement|req|spec|user[_-]?story|use[_-]?case|form)/.test(name)) {
    return "requirement";
  }

  // Logs (audit trails, event streams as text)
  if (/(audit|log|event)/.test(name)) return "log";

  // Everything else — manuals / notes / free prose (md/pdf/txt)
  return "manual";
}

/**
 * Derive the recommended LocatorKind for an artefact from its filename
 * extension. Pure heuristic; falls back to "lineRange" for anything
 * text-shaped that we don't recognise (safe: every text file has lines).
 */
export function detectLocatorHint(filename: string): LocatorHint {
  const name = filename.toLowerCase();
  const ext = name.slice(name.lastIndexOf(".") + 1);

  if (ext === "pdf") return "page";
  if (ext === "md" || ext === "markdown") return "heading";
  if (ext === "yaml" || ext === "yml" || ext === "json") return "jsonPointer";
  if (ext === "xml" || ext === "xsd") return "xpath";
  return "lineRange";
}
