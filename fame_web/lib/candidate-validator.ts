import { promises as fs } from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import yaml from "js-yaml";
import Ajv from "ajv";
import type { CandidateRecord, CandidateValidation, CandidateValidationCheck, ValidationFinding } from "./models";
import { runWorkspaceDir } from "./python-runner";
import { systemModelSchema } from "./system-model-schema";
import { listInstanceSets, parseInstanceSet } from "./instance-sets";
import type { InstanceSetRecord } from "./models";
import { readArtefactRegion, type LocatorInput } from "./artefact-index";

type Json = Record<string, unknown>;
type ElementEntry = { value: Json; id: string; kind: string; path: string };
type RegistryArtefact = { id: string; filename?: string; path?: string; locatorHint?: string };
type SnapshotArtefact = { id: string; filename: string; snapshotPath: string; sha256: string };
const rows = (value: unknown): Json[] => Array.isArray(value) ? value.filter((item): item is Json => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
const values = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const string = (value: unknown) => typeof value === "string" ? value.trim() : "";
const error = (code: string, message: string, extra: Omit<ValidationFinding, "severity" | "code" | "message"> = {}): ValidationFinding => ({ severity: "error", code, message, ...extra });
const warning = (code: string, message: string, extra: Omit<ValidationFinding, "severity" | "code" | "message"> = {}): ValidationFinding => ({ severity: "warning", code, message, ...extra });

function check(key: string, label: string, findings: ValidationFinding[], notApplicable?: string): CandidateValidationCheck {
  const errors = findings.filter((item) => item.severity === "error");
  const warnings = findings.filter((item) => item.severity === "warning");
  return {
    key, label, findings,
    status: notApplicable ? "not_applicable" : errors.length ? "failed" : warnings.length ? "warning" : "passed",
    summary: notApplicable ?? (errors.length ? `${errors.length} error${errors.length === 1 ? "" : "s"} found.` : warnings.length ? `${warnings.length} warning${warnings.length === 1 ? "" : "s"} found.` : "Passed.")
  };
}

function elements(model: Json): { root?: Json; entries: ElementEntry[] } {
  const root = model.systemModel;
  if (!root || typeof root !== "object" || Array.isArray(root)) return { entries: [] };
  const rootObject = root as Json;
  const entries: ElementEntry[] = [];
  const add = (value: Json, kind: string, itemPath: string) => entries.push({ value, kind, path: itemPath, id: string(value.id) });
  add(rootObject, "SystemModel", "/systemModel");
  rows(rootObject.components).forEach((component, i) => {
    add(component, "Component", `/systemModel/components/${i}`);
    rows(component.exposes).forEach((iface, j) => add(iface, "Interface", `/systemModel/components/${i}/exposes/${j}`));
  });
  rows(rootObject.dataConcepts).forEach((concept, i) => {
    add(concept, "DataConcept", `/systemModel/dataConcepts/${i}`);
    rows(concept.attributes).forEach((attribute, j) => add(attribute, "Attribute", `/systemModel/dataConcepts/${i}/attributes/${j}`));
  });
  rows(rootObject.relationships).forEach((relationship, i) => add(relationship, "Relationship", `/systemModel/relationships/${i}`));
  rows(rootObject.constraintRules).forEach((constraint, i) => add(constraint, "ConstraintRule", `/systemModel/constraintRules/${i}`));
  return { root: rootObject, entries };
}

function datatypeMatches(value: unknown, datatype: string): boolean {
  const kind = datatype.toLowerCase();
  if (!kind || kind === "any" || kind === "string") return typeof value === "string";
  if (/(int|integer)/.test(kind)) return typeof value === "number" ? Number.isInteger(value) : typeof value === "string" && /^-?\d+$/.test(value);
  if (/(decimal|number|float|double)/.test(kind)) return typeof value === "number" || (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value)));
  if (/(bool)/.test(kind)) return typeof value === "boolean" || value === "true" || value === "false";
  if (/(date|time)/.test(kind)) return typeof value === "string" && !Number.isNaN(Date.parse(value));
  if (/(array|list)/.test(kind)) return Array.isArray(value);
  if (/(object|json)/.test(kind)) return Boolean(value) && typeof value === "object" && !Array.isArray(value);
  return true; // Unknown domain datatypes are intentionally not guessed.
}

/** Reusable for candidate validation and non-mutating trusted-snapshot assurance checks. */
export async function validateInstanceSetsForModel(model: Json, systemId: string, providedSets?: InstanceSetRecord[]): Promise<CandidateValidationCheck> {
  const enabled = providedSets ?? (await listInstanceSets(systemId)).filter((set) => set.includeInValidation);
  if (!enabled.length) return check("instance-sets", "Instance-set conformance", [], "Not applicable: no enabled instance sets are associated with this system.");
  const { root } = elements(model);
  const findings: ValidationFinding[] = [];
  if (!root) return check("instance-sets", "Instance-set conformance", [error("instance.model-missing", "Candidate has no SystemModel root for instance conformance.")]);
  const concepts = new Map(rows(root.dataConcepts).map((concept) => [string(concept.id), concept]));
  for (const set of enabled) {
    let parsed;
    try { parsed = parseInstanceSet(set); } catch (reason) { findings.push(error("instance.parse", `Instance set '${set.displayName}' cannot be parsed: ${(reason as Error).message}`, { path: set.id })); continue; }
    const targets = [...new Set([...set.targetConceptIds, ...parsed.contentTargetConceptIds])];
    if (!targets.length) { findings.push(error("instance.target-missing", `Instance set '${set.displayName}' has no target DataConcept id.`, { path: set.id })); continue; }
    if (targets.length > 1) findings.push(warning("instance.multiple-targets", `Instance set '${set.displayName}' targets multiple concepts; the same records are checked against each target.`, { path: set.id }));
    for (const targetId of targets) {
      const concept = concepts.get(targetId);
      if (!concept) { findings.push(error("instance.target-unresolved", `Instance set '${set.displayName}' references unknown DataConcept '${targetId}'.`, { elementId: targetId, path: set.id })); continue; }
      const attributes = rows(concept.attributes);
      const byName = new Map(attributes.map((attribute) => [string(attribute.name), attribute]));
      const uniqueAttributeIds = new Set(rows(root.constraintRules).filter((rule) => rule.kind === "uniqueness").flatMap((rule) => values(rule.constrains).filter((item): item is string => typeof item === "string")));
      parsed.instances.forEach((instance, index) => {
        const prefix = `${set.displayName} record ${index + 1}`;
        for (const attribute of attributes) {
          const name = string(attribute.name); const optional = attribute.optional === true;
          if (!optional && (instance[name] === undefined || instance[name] === null || instance[name] === "")) findings.push(error("instance.required-missing", `${prefix} is missing required attribute '${name}'.`, { elementId: string(attribute.id), path: set.id }));
          if (instance[name] !== undefined && instance[name] !== null && string(attribute.datatype) && !datatypeMatches(instance[name], string(attribute.datatype))) findings.push(error("instance.datatype", `${prefix} attribute '${name}' does not match datatype '${string(attribute.datatype)}'.`, { elementId: string(attribute.id), path: set.id }));
        }
        for (const name of Object.keys(instance)) if (!byName.has(name)) findings.push(warning("instance.unknown-attribute", `${prefix} has attribute '${name}', which is not modelled by '${targetId}'.`, { elementId: targetId, path: set.id }));
      });
      for (const attribute of attributes) {
        if (!uniqueAttributeIds.has(string(attribute.id))) continue;
        const name = string(attribute.name); const seen = new Set<string>();
        parsed.instances.forEach((instance, index) => {
          const value = instance[name]; if (value === undefined || value === null || value === "") return;
          const fingerprint = JSON.stringify(value);
          if (seen.has(fingerprint)) findings.push(error("instance.uniqueness", `Instance set '${set.displayName}' repeats unique attribute '${name}' at record ${index + 1}.`, { elementId: string(attribute.id), path: set.id }));
          seen.add(fingerprint);
        });
      }
    }
  }
  return check("instance-sets", "Instance-set conformance", findings);
}

async function snapshotInstanceSets(candidate: CandidateRecord, sets: InstanceSetRecord[]) {
  const root = path.join(runWorkspaceDir(candidate.runId), "instance-set-validation", candidate.id);
  await fs.mkdir(root, { recursive: true });
  return Promise.all(sets.map(async (set) => {
    const content = `${JSON.stringify(set, null, 2)}\n`;
    const target = path.join(root, `${set.id}.json`);
    await fs.writeFile(target, content, "utf8");
    return { instanceSetId: set.id, displayName: set.displayName, sha256: createHash("sha256").update(content).digest("hex"), path: target };
  }));
}

async function readEvidence(runId: string): Promise<{ registry: RegistryArtefact[]; snapshots: Map<string, SnapshotArtefact>; issue?: string }> {
  const workspace = runWorkspaceDir(runId);
  try {
    const registryDoc = yaml.load(await fs.readFile(path.join(workspace, "artefacts_registry.yaml"), "utf8")) as { artefacts?: unknown };
    const registry = rows(registryDoc?.artefacts).map((item) => ({ id: string(item.id), filename: string(item.filename), path: string(item.path), locatorHint: string(item.locatorHint) })).filter((item) => item.id);
    const manifest = JSON.parse(await fs.readFile(path.join(workspace, "artefacts_manifest.json"), "utf8")) as unknown;
    const snapshots = new Map(rows(manifest).map((item) => [string(item.id), { id: string(item.id), filename: string(item.filename), snapshotPath: string(item.snapshotPath), sha256: string(item.sha256) }]));
    return { registry, snapshots };
  } catch {
    return { registry: [], snapshots: new Map(), issue: "The run does not contain the immutable artefact registry and snapshot manifest required for full evidence verification. Re-run the pipeline to create them." };
  }
}

function locatorFinding(link: Json, registry: RegistryArtefact, entry: ElementEntry): ValidationFinding | undefined {
  const locator = link.locator;
  if (!locator || typeof locator !== "object" || Array.isArray(locator)) return error("provenance.locator-missing", "Evidence link has no locator.", { elementId: entry.id, artefactId: registry.id, path: entry.path });
  const kind = string((locator as Json).kind);
  const value = string((locator as Json).value);
  const patterns: Record<string, RegExp> = { page: /^\d+$/, lineRange: /^\d+-\d+$/, charOffset: /^\d+-\d+$/, jsonPointer: /^(?:\/([^/~]|~0|~1)*)*$/, xpath: /.+/, heading: /.+/ };
  if (!patterns[kind]?.test(value)) return error("provenance.locator-invalid", `Locator '${kind}' has an invalid value.`, { elementId: entry.id, artefactId: registry.id, path: entry.path });
  const [first, second] = value.split("-").map(Number);
  if ((kind === "lineRange" && (first < 1 || first > second)) || (kind === "charOffset" && (first < 0 || first > second))) return error("provenance.locator-range", `Locator '${kind}' has an invalid range.`, { elementId: entry.id, artefactId: registry.id, path: entry.path });
  if (registry.locatorHint && kind !== registry.locatorHint && !(registry.locatorHint === "page" && kind === "charOffset")) return warning("provenance.locator-hint", `Locator '${kind}' differs from the registry's preferred '${registry.locatorHint}' locator.`, { elementId: entry.id, artefactId: registry.id, path: entry.path });
}

const normalize = (value: string) => value.replace(/\s+/g, " ").trim();

async function excerptFinding(link: Json, snapshot: SnapshotArtefact, entry: ElementEntry): Promise<ValidationFinding | undefined> {
  const excerpt = string(link.excerpt);
  if (!excerpt) return error("provenance.excerpt-missing", "Evidence link has no excerpt.", { elementId: entry.id, artefactId: snapshot.id, path: entry.path });
  if (excerpt.length > 200) return error("provenance.excerpt-too-long", "Evidence excerpt exceeds the 200-character limit.", { elementId: entry.id, artefactId: snapshot.id, path: entry.path });
  const locator = link.locator as Json | undefined;
  const kind = string(locator?.kind);
  const value = string(locator?.value);
  const artefactId = snapshot.id;
  const meta = { elementId: entry.id, artefactId, path: entry.path };

  // XPath support is deferred until an XML adapter is added; report as an
  // unverifiable warning rather than an error so the candidate can still pass.
  if (kind === "xpath") {
    return warning("provenance.locator-unverifiable", "XPath locator is not yet supported by the resolver; excerpt was not verified.", meta);
  }

  // Resolve the cited region via the shared artefact-index helper. Handles
  // page (via .pages.json sidecar), lineRange, charOffset, jsonPointer, and
  // heading uniformly against the immutable snapshot.
  const resolved = await readArtefactRegion(snapshot.snapshotPath, { kind, value } as LocatorInput);

  // Read whole-file text for the "excerpt at least exists somewhere" fallback
  // check. Binary artefacts (e.g., PDFs with no .pages.json sidecar) can't be
  // searched this way — we skip and rely purely on the region resolution.
  let wholeText: string | undefined;
  try {
    const content = await fs.readFile(snapshot.snapshotPath);
    if (!content.includes(0)) wholeText = content.toString("utf8");
  } catch {
    return error("provenance.snapshot-unavailable", "Immutable artefact snapshot could not be read.", meta);
  }

  if (resolved.ok) {
    if (normalize(resolved.region).includes(normalize(excerpt))) return undefined;
    // Region resolved cleanly but the excerpt isn't in it. If the excerpt
    // exists elsewhere in the file, flag it as mislocated; otherwise treat
    // it as a hallucinated quote.
    if (wholeText && normalize(wholeText).includes(normalize(excerpt))) {
      return error("provenance.excerpt-outside-locator", "Evidence excerpt exists in the artefact but not at the cited locator.", meta);
    }
    return error("provenance.excerpt-not-found", "Evidence excerpt was not found in the immutable artefact snapshot.", meta);
  }

  // Region couldn't be resolved. Best effort: if the excerpt is anywhere in
  // the file text, the quote is at least real but the locator is bad; report
  // the locator problem. If it's not in the file at all, the excerpt is
  // hallucinated regardless.
  if (wholeText) {
    if (!normalize(wholeText).includes(normalize(excerpt))) {
      return error("provenance.excerpt-not-found", "Evidence excerpt was not found in the immutable artefact snapshot.", meta);
    }
    return warning("provenance.locator-unverifiable", `Locator '${kind}' could not be resolved (${resolved.reason}); excerpt exists elsewhere in the artefact.`, meta);
  }

  // Binary snapshot and locator unresolved (e.g., PDF without a page index).
  return warning("provenance.excerpt-unverifiable", `Excerpt cannot be verified for binary artefact ${snapshot.filename} (${resolved.reason}).`, meta);
}

export async function validateCandidate(candidate: CandidateRecord): Promise<CandidateValidation> {
  const checks: CandidateValidationCheck[] = [];
  const ajv = new Ajv({ allErrors: true });
  const schema = ajv.compile(systemModelSchema);
  schema(candidate.modelJson);
  checks.push(check("schema", "JSON Schema", (schema.errors ?? []).map((item) => error("schema.invalid", `${item.instancePath || "document"} ${item.message ?? "is invalid"}`, { path: item.instancePath || "/" }))));

  const { root, entries } = elements(candidate.modelJson);
  const ids = new Set<string>();
  const structure: ValidationFinding[] = [];
  for (const entry of entries) {
    if (!entry.id) structure.push(error("structure.id-missing", `${entry.kind} has no id.`, { path: entry.path }));
    else if (ids.has(entry.id)) structure.push(error("structure.id-duplicate", `Element id '${entry.id}' is not globally unique.`, { elementId: entry.id, path: entry.path }));
    else ids.add(entry.id);
    if (!string(entry.value.name)) structure.push(error("structure.name-missing", `${entry.kind} has no non-empty name.`, { elementId: entry.id, path: entry.path }));
    if (entry.value.status !== "candidate") structure.push(error("structure.output-status", "Generated model elements must use status 'candidate'; promotion is downstream.", { elementId: entry.id, path: entry.path }));
    ["provides", "decomposesInto", "readsOrWrites"].forEach((field) => {
      if (field in entry.value) structure.push(error("structure.behavioural-field", `'${field}' is behavioural and outside the structural extraction contract.`, { elementId: entry.id, path: `${entry.path}/${field}` }));
    });
  }
  if (root) {
    ["capabilities", "operations"].forEach((field) => {
      if (field in root) structure.push(error("structure.behavioural-element", `'${field}' is outside the structural extraction contract.`, { path: `/systemModel/${field}` }));
    });
    rows(root.relationships).forEach((relationship, index) => ["source", "target"].forEach((field) => {
      const target = string(relationship[field]);
      if (!target || !ids.has(target)) structure.push(error("reference.relationship-unresolved", `Relationship ${field} '${target || "(missing)"}' does not resolve to a model element.`, { elementId: string(relationship.id), path: `/systemModel/relationships/${index}/${field}` }));
    }));
    rows(root.components).forEach((component, i) => rows(component.exposes).forEach((iface, j) => values(iface.exchanges).forEach((target, k) => {
      if (typeof target !== "string" || !ids.has(target)) structure.push(error("reference.exchange-unresolved", `Interface exchange '${String(target)}' does not resolve to a model element.`, { elementId: string(iface.id), path: `/systemModel/components/${i}/exposes/${j}/exchanges/${k}` }));
    })));
    rows(root.constraintRules).forEach((constraint, i) => {
      if (constraint.formal === true && !string(constraint.expression)) structure.push(error("constraint.expression-missing", "Formal constraint has no expression.", { elementId: string(constraint.id), path: `/systemModel/constraintRules/${i}/expression` }));
      values(constraint.constrains).forEach((target, k) => { if (typeof target !== "string" || !ids.has(target)) structure.push(error("reference.constraint-unresolved", `Constraint target '${String(target)}' does not resolve to a model element.`, { elementId: string(constraint.id), path: `/systemModel/constraintRules/${i}/constrains/${k}` })); });
    });
  }
  checks.push(check("core-structure", "Core metamodel structure and references", structure));
  const enabledInstanceSets = (await listInstanceSets(candidate.systemId)).filter((set) => set.includeInValidation);
  const instanceSetSnapshots = await snapshotInstanceSets(candidate, enabledInstanceSets);
  checks.push(await validateInstanceSetsForModel(candidate.modelJson, candidate.systemId, enabledInstanceSets));

  const evidence = await readEvidence(candidate.runId);
  const registryById = new Map(evidence.registry.map((item) => [item.id, item]));
  const provenance: ValidationFinding[] = evidence.issue ? [warning("provenance.snapshot-not-available", evidence.issue)] : [];
  const corroboration: ValidationFinding[] = [];
  for (const entry of entries) {
    const links = rows(entry.value.justifiedBy);
    if (!links.length) { provenance.push(error("provenance.missing", "Element has no provenance links.", { elementId: entry.id, path: entry.path })); continue; }
    if (!links.some((link) => link.role === "primary")) provenance.push(error("provenance.primary-missing", "Element has no primary provenance link.", { elementId: entry.id, path: entry.path }));
    const artefactIds = new Set<string>();
    for (const link of links) {
      const artefactId = string(link.artefact);
      const registry = registryById.get(artefactId);
      if (!artefactId || !registry) { provenance.push(error("provenance.artefact-unresolved", `Cited artefact '${artefactId || "(missing)"}' is absent from the run's artefact registry snapshot.`, { elementId: entry.id, artefactId, path: entry.path })); continue; }
      artefactIds.add(artefactId);
      const locator = locatorFinding(link, registry, entry); if (locator) provenance.push(locator);
      const snapshot = evidence.snapshots.get(artefactId);
      if (snapshot) { const finding = await excerptFinding(link, snapshot, entry); if (finding) provenance.push(finding); }
      else if (!evidence.issue) provenance.push(error("provenance.snapshot-unavailable", "No immutable snapshot is available for this cited artefact.", { elementId: entry.id, artefactId, path: entry.path }));
    }
    const declared = entry.value.corroborationCount;
    if (typeof declared !== "number" || declared < artefactIds.size) corroboration.push(error("corroboration.count", `Declared corroboration count must be at least the ${artefactIds.size} distinct cited artefact source(s).`, { elementId: entry.id, path: entry.path }));
    if (typeof entry.value.confidence === "number" && entry.value.confidence >= 0.7 && artefactIds.size < 2) corroboration.push(error("corroboration.high-confidence", "Confidence of 0.7 or higher requires at least two distinct cited artefact sources.", { elementId: entry.id, path: entry.path }));
    if (links.some((link) => link.role === "contradicting") && entry.value.confidence === 1) corroboration.push(error("corroboration.contradiction-confidence", "Contradicting evidence requires confidence below 1.0.", { elementId: entry.id, path: entry.path }));
    const hashes = new Set([...artefactIds].map((id) => evidence.snapshots.get(id)?.sha256).filter(Boolean));
    if (artefactIds.size >= 2 && hashes.size < artefactIds.size) corroboration.push(warning("corroboration.duplicate-source", "Multiple cited artefacts have identical snapshot content; they may not be independent corroboration.", { elementId: entry.id, path: entry.path }));
  }
  checks.push(check("provenance", "Provenance resolution and excerpt verification", provenance));
  checks.push(check("corroboration", "Corroboration and confidence", corroboration));
  checks.push(check("satisfiability", "Formal constraint satisfiability", [], "Not applicable yet: the current structural JSON contract has no safe executable constraint adapter. A FAME solver adapter will be added when a formal constraint syntax is selected."));

  const findings = checks.flatMap((item) => item.findings);
  const errorCount = findings.filter((item) => item.severity === "error").length;
  const warningCount = findings.filter((item) => item.severity === "warning").length;
  return { status: errorCount ? "failed" : warningCount ? "warning" : "passed", validatedAt: new Date().toISOString(), validatorVersion: "1", checks, errorCount, warningCount, instanceSetSnapshots };
}
