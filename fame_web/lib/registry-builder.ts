import path from "node:path";
import yaml from "js-yaml";
import { SystemRecord, SystemFile } from "./models";
import { detectArtefactKind, detectLocatorHint, LocatorHint } from "./artefact-kind";

/**
 * Turn a system's uploaded files into a SourceArtefact registry
 * with the shape expected by the core-metamodel extraction prompt
 * (see prompts/core_structure_metamodel_extraction.txt §1).
 *
 * The registry is auto-derived per run — files that carry a manually
 * set `kind` win over the filename heuristic (see artefact-kind.ts).
 */

export type RegistryEntry = {
  id: string;
  uri: string;
  kind: string;
  locatorHint: LocatorHint;  // preferred LocatorKind for ProvenanceLinks against this artefact
  path: string;              // filesystem path (host-relative to REPO_ROOT if resolvable)
  system: string;            // the system name (helps the LLM group evidence)
};

function slugify(input: string): string {
  return input
    .toLowerCase()
    .replace(/\.[a-z0-9]+$/, "")            // strip extension
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .replace(/--+/g, "-");
}

function systemSlug(system: SystemRecord): string {
  return slugify(system.name || system.id);
}

/** Build the registry entries for one system. */
export function buildRegistryEntries(system: SystemRecord): RegistryEntry[] {
  const sys = systemSlug(system);
  return system.files.map((f: SystemFile) => {
    const stem = slugify(f.filename);
    return {
      id: `${sys}.${stem}`,
      uri: `artefact://systems/${system.id}/${f.filename}`,
      kind: f.kindOverride ?? detectArtefactKind(f.filename),
      locatorHint: detectLocatorHint(f.filename),
      path: f.storedPath,
      system: system.name,
    };
  });
}

/** Serialise the entries into the YAML shape expected by the prompt. */
export function serialiseRegistryYaml(system: SystemRecord, entries: RegistryEntry[]): string {
  return yaml.dump(
    {
      generated_by: "fame_web",
      generated_for_system: system.id,
      generated_at: new Date().toISOString(),
      artefacts: entries,
    },
    { lineWidth: 120, noRefs: true }
  );
}

/** One-shot: system → YAML string. */
export function buildRegistryYaml(system: SystemRecord): string {
  return serialiseRegistryYaml(system, buildRegistryEntries(system));
}
