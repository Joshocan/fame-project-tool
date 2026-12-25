import type { Edge, Node } from "@xyflow/react";

type Json = Record<string, unknown>;
type SystemModel = Json & {
  components?: Json[];
  dataConcepts?: Json[];
  relationships?: Json[];
  constraintRules?: Json[];
};

const asRows = (value: unknown): Json[] => Array.isArray(value) ? value.filter((item): item is Json => Boolean(item) && typeof item === "object") : [];
const asValues = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const text = (value: unknown, fallback: string) => typeof value === "string" && value.trim() ? value : fallback;

export function rootModel(model: Json): SystemModel | undefined {
  const root = model.systemModel;
  return root && typeof root === "object" && !Array.isArray(root) ? root as SystemModel : undefined;
}

export function modelToGraph(model: Json): { nodes: Node[]; edges: Edge[]; warning?: string } {
  const root = rootModel(model);
  if (!root) return { nodes: [], edges: [], warning: "This candidate has no systemModel root to render." };
  const nodes: Node[] = [];
  const edges: Edge[] = [];
  const ids = new Set<string>();
  const addNode = (element: Json, type: string, column: number, row: number) => {
    const id = text(element.id, `${type}-${row}`);
    ids.add(id);
    nodes.push({ id, position: { x: column * 260, y: row * 120 }, data: { label: `${text(element.name, id)}\n${type}${typeof element.kind === "string" ? ` · ${element.kind}` : ""}` }, className: `modelNode ${type.toLowerCase()}` });
    return id;
  };
  const rootId = addNode(root, "System", 0, 0);
  const components = asRows(root.components);
  const concepts = asRows(root.dataConcepts);
  const constraints = asRows(root.constraintRules);
  components.forEach((component, index) => {
    const componentId = addNode(component, "Component", 1, index);
    edges.push({ id: `contains-${rootId}-${componentId}`, source: rootId, target: componentId, label: "contains", type: "smoothstep" });
    asRows(component.exposes).forEach((iface, interfaceIndex) => {
      const interfaceId = addNode(iface, "Interface", 2, index * 3 + interfaceIndex);
      edges.push({ id: `exposes-${componentId}-${interfaceId}`, source: componentId, target: interfaceId, label: "exposes", type: "smoothstep" });
      asValues(iface.exchanges).forEach((conceptId, exchangeIndex) => {
        if (typeof conceptId === "string") edges.push({ id: `exchange-${interfaceId}-${conceptId}-${exchangeIndex}`, source: interfaceId, target: conceptId, label: "exchanges", animated: true, type: "smoothstep" });
      });
    });
  });
  concepts.forEach((concept, index) => {
    const conceptId = addNode(concept, "Data concept", 3, index);
    edges.push({ id: `contains-${rootId}-${conceptId}`, source: rootId, target: conceptId, label: "contains", type: "smoothstep" });
  });
  constraints.forEach((constraint, index) => {
    const constraintId = addNode(constraint, "Constraint", 4, index);
    edges.push({ id: `contains-${rootId}-${constraintId}`, source: rootId, target: constraintId, label: "contains", type: "smoothstep" });
    asValues(constraint.constrains).forEach((target, targetIndex) => {
      if (typeof target === "string") edges.push({ id: `constrains-${constraintId}-${target}-${targetIndex}`, source: constraintId, target, label: "constrains", type: "smoothstep" });
    });
  });
  asRows(root.relationships).forEach((relationship, index) => {
    const source = relationship.source;
    const target = relationship.target;
    if (typeof source === "string" && typeof target === "string") edges.push({ id: text(relationship.id, `relationship-${index}`), source, target, label: text(relationship.name, text(relationship.kind, "relationship")), type: "smoothstep" });
  });
  return { nodes, edges, warning: nodes.length === 1 ? "The candidate contains a root model but no renderable structural elements." : undefined };
}

export type ProvenanceRow = {
  elementId: string;
  elementName: string;
  role: string;
  artefact: string;
  excerpt: string;
  locatorKind?: string;
  locatorValue?: string;
  linkIndex: number;                 // stable ordinal of this link within the element
};

export function collectProvenance(model: Json): ProvenanceRow[] {
  const root = rootModel(model);
  if (!root) return [];
  const result: ProvenanceRow[] = [];
  const visit = (element: Json, fallback: string) => {
    const elementId = text(element.id, fallback);
    const elementName = text(element.name, elementId);
    asRows(element.justifiedBy).forEach((link, linkIndex) => {
      const locator = link.locator && typeof link.locator === "object" && !Array.isArray(link.locator) ? link.locator as Json : undefined;
      result.push({
        elementId,
        elementName,
        role: text(link.role, "unknown"),
        artefact: text(link.artefact, "unknown"),
        excerpt: text(link.excerpt, "No excerpt supplied."),
        locatorKind: locator ? text(locator.kind, "unknown") : undefined,
        locatorValue: locator ? text(locator.value, "") : undefined,
        linkIndex,
      });
    });
  };
  visit(root, "systemModel");
  asRows(root.components).forEach((component) => { visit(component, "component"); asRows(component.exposes).forEach((iface) => visit(iface, "interface")); });
  asRows(root.dataConcepts).forEach((concept) => { visit(concept, "dataConcept"); asRows(concept.attributes).forEach((attribute) => visit(attribute, "attribute")); });
  asRows(root.relationships).forEach((relationship) => visit(relationship, "relationship"));
  asRows(root.constraintRules).forEach((constraint) => visit(constraint, "constraint"));
  return result;
}

export type DiffOptions = { descriptions: boolean; scope: boolean; attributes: boolean; interfaces: boolean; constraints: boolean; provenance: boolean };
export function prepareForDiff(model: Json, options: DiffOptions): Json {
  const value = structuredClone(model) as Json;
  const root = rootModel(value);
  if (!root) return value;
  const stripElement = (element: Json) => {
    if (!options.descriptions) delete element.description;
    if (!options.provenance) delete element.justifiedBy;
  };
  if (!options.scope) delete root.scope;
  stripElement(root);
  asRows(root.components).forEach((component) => { stripElement(component); if (!options.interfaces) delete component.exposes; else asRows(component.exposes).forEach(stripElement); });
  asRows(root.dataConcepts).forEach((concept) => { stripElement(concept); if (!options.attributes) delete concept.attributes; else asRows(concept.attributes).forEach(stripElement); });
  asRows(root.relationships).forEach(stripElement);
  if (!options.constraints) delete root.constraintRules; else asRows(root.constraintRules).forEach(stripElement);
  return value;
}
