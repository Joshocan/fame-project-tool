import type { CandidateRecord, CompositeScoreDetails } from "./models";

export type EvidenceBreakdown = CompositeScoreDetails["evidence"];
export type ConsensusBreakdown = CompositeScoreDetails["consensus"];
export type CompositeScoreResult = { candidateId: string; compositeScore: number; shortlistRank: number; evidence: EvidenceBreakdown; consensus: ConsensusBreakdown };

type Json = Record<string, unknown>;
type ScoredElement = { id: string; name: string; trace: string; kind: string };
type Signature = { elementNames: Set<string>; edgeKeys: Set<string> };

const rows = (value: unknown): Json[] => Array.isArray(value) ? value.filter((item): item is Json => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
const values = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const text = (value: unknown) => typeof value === "string" ? value.trim() : "";

function tokenise(value: string): Set<string> {
  return new Set(value.toLocaleLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean));
}
function normalise(value: string): string { return [...tokenise(value)].sort().join(" "); }
function jaccardSets(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  const union = new Set([...a, ...b]); let intersection = 0;
  for (const item of a) if (b.has(item)) intersection++;
  return union.size ? intersection / union.size : 0;
}
function bestMatch(query: string, corpus: string[]): number {
  const tokens = tokenise(query); if (!tokens.size || !corpus.length) return 0;
  return corpus.reduce((best, item) => Math.max(best, jaccardSets(tokens, tokenise(item))), 0);
}
function provenanceText(element: Json): string { return rows(element.justifiedBy).map((link) => text(link.excerpt)).filter(Boolean).join(" "); }

/** Flatten the Core Metamodel SystemModel JSON into elements that can be grounded and compared. */
function extractElements(candidate: CandidateRecord): { elements: ScoredElement[]; edges: Array<[string, string, string]> } {
  const root = candidate.modelJson.systemModel;
  if (!root || typeof root !== "object" || Array.isArray(root)) return { elements: [], edges: [] };
  const model = root as Json; const elements: ScoredElement[] = []; const edges: Array<[string, string, string]> = [];
  const add = (element: Json, kind: string) => {
    const id = text(element.id); const name = text(element.name); if (!id || !name) return;
    elements.push({ id, name, kind, trace: [text(element.description), provenanceText(element)].filter(Boolean).join(" ") });
  };
  add(model, "systemModel");
  rows(model.components).forEach((component) => {
    add(component, "component");
    rows(component.exposes).forEach((iface) => {
      add(iface, "interface"); if (text(component.id) && text(iface.id)) edges.push([text(component.id), text(iface.id), "exposes"]);
      values(iface.exchanges).forEach((target) => { if (typeof target === "string" && text(iface.id)) edges.push([text(iface.id), target, "exchanges"]); });
    });
  });
  rows(model.dataConcepts).forEach((concept) => {
    add(concept, "dataConcept"); rows(concept.attributes).forEach((attribute) => { add(attribute, "attribute"); if (text(concept.id) && text(attribute.id)) edges.push([text(concept.id), text(attribute.id), "hasAttribute"]); });
  });
  rows(model.relationships).forEach((relationship) => { add(relationship, "relationship"); if (text(relationship.source) && text(relationship.target)) edges.push([text(relationship.source), text(relationship.target), text(relationship.kind) || "relationship"]); });
  rows(model.constraintRules).forEach((constraint) => { add(constraint, "constraintRule"); values(constraint.constrains).forEach((target) => { if (typeof target === "string" && text(constraint.id)) edges.push([text(constraint.id), target, "constrains"]); }); });
  return { elements, edges };
}

function computeEvidence(elements: ScoredElement[], artefactTexts: string[]): EvidenceBreakdown {
  if (!elements.length) return { tracePresentRate: 0, labelSupportMean: 0, traceSupportMean: 0, evidenceScore: 0 };
  const labels = elements.map((element) => bestMatch(element.name, artefactTexts));
  const traces = elements.map((element) => bestMatch(element.trace, artefactTexts));
  const tracePresentRate = elements.filter((element) => Boolean(element.trace)).length / elements.length;
  const labelSupportMean = labels.reduce((sum, value) => sum + value, 0) / elements.length;
  const traceSupportMean = traces.reduce((sum, value) => sum + value, 0) / elements.length;
  return { tracePresentRate, labelSupportMean, traceSupportMean, evidenceScore: 0.2 * tracePresentRate + 0.4 * labelSupportMean + 0.4 * traceSupportMean };
}

function signature(candidate: CandidateRecord): Signature {
  const { elements, edges } = extractElements(candidate);
  const names = new Map(elements.map((element) => [element.id, normalise(element.name)]));
  return { elementNames: new Set(elements.map((element) => `${element.kind}:${normalise(element.name)}`)), edgeKeys: new Set(edges.map(([source, target, kind]) => `${kind}:${names.get(source) ?? source}→${names.get(target) ?? target}`)) };
}
function computeConsensus(target: Signature, peers: Signature[]): ConsensusBreakdown {
  if (!peers.length) return { applicable: false, elementOverlapMean: 0, edgeOverlapMean: 0, consensusScore: 0 };
  const elementOverlapMean = peers.reduce((sum, peer) => sum + jaccardSets(target.elementNames, peer.elementNames), 0) / peers.length;
  const edgeOverlapMean = peers.reduce((sum, peer) => sum + jaccardSets(target.edgeKeys, peer.edgeKeys), 0) / peers.length;
  return { applicable: true, elementOverlapMean, edgeOverlapMean, consensusScore: 0.6 * elementOverlapMean + 0.4 * edgeOverlapMean };
}

/** Score candidates against their own immutable run artefact snapshots. */
export function scoreCandidates(candidates: CandidateRecord[], artefactTextsByCandidate: ReadonlyMap<string, string[]>): CompositeScoreResult[] {
  const signatures = candidates.map(signature);
  const raw = candidates.map((candidate, index) => {
    const evidence = computeEvidence(extractElements(candidate).elements, artefactTextsByCandidate.get(candidate.id) ?? []);
    const consensus = computeConsensus(signatures[index], signatures.filter((_, peerIndex) => peerIndex !== index));
    const compositeScore = consensus.applicable ? 0.7 * evidence.evidenceScore + 0.3 * consensus.consensusScore : evidence.evidenceScore;
    return { candidateId: candidate.id, ordinal: candidate.ordinal, compositeScore, evidence, consensus };
  });
  return raw.sort((a, b) => b.compositeScore - a.compositeScore || a.ordinal - b.ordinal || a.candidateId.localeCompare(b.candidateId)).map((item, index) => ({ ...item, shortlistRank: index + 1 }));
}
