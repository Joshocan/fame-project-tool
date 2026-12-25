/**
 * The browser-side contract for the structural SystemModel emitted by the
 * core-metamodel prompt.  This is intentionally a display/preflight schema:
 * Phase 2.5 adds the complete semantic validation rules.
 */
export const systemModelSchema = {
  $id: "https://fame.local/schemas/system-model-inspector.schema.json",
  type: "object",
  required: ["$schema", "systemModel"],
  additionalProperties: true,
  properties: {
    $schema: { type: "string" },
    systemModel: {
      type: "object",
      required: ["id", "name", "confidence", "corroborationCount", "status", "justifiedBy"],
      additionalProperties: true,
      properties: {
        id: { type: "string", minLength: 1 },
        name: { type: "string", minLength: 1 },
        confidence: { type: "number", minimum: 0, maximum: 1 },
        corroborationCount: { type: "integer", minimum: 0 },
        status: { enum: ["candidate", "validated", "trusted", "rejected"] },
        justifiedBy: { type: "array", minItems: 1, items: { $ref: "#/$defs/provenance" } },
        components: { type: "array", items: { $ref: "#/$defs/component" } },
        dataConcepts: { type: "array", items: { $ref: "#/$defs/concept" } },
        relationships: { type: "array", items: { $ref: "#/$defs/relationship" } },
        constraintRules: { type: "array", items: { $ref: "#/$defs/constraint" } }
      }
    }
  },
  $defs: {
    provenance: {
      type: "object", required: ["role", "artefact", "locator", "excerpt"], additionalProperties: true,
      properties: { role: { enum: ["primary", "corroborating", "contradicting"] }, artefact: { type: "string", minLength: 1 }, locator: { $ref: "#/$defs/locator" }, excerpt: { type: "string", minLength: 1, maxLength: 200 } }
    },
    locator: { type: "object", required: ["kind", "value"], additionalProperties: true, properties: { kind: { enum: ["page", "heading", "jsonPointer", "xpath", "lineRange", "charOffset"] }, value: { type: "string", minLength: 1 } } },
    element: {
      type: "object", required: ["id", "name", "confidence", "corroborationCount", "status", "justifiedBy"], additionalProperties: true,
      properties: { id: { type: "string", minLength: 1 }, name: { type: "string", minLength: 1 }, confidence: { type: "number", minimum: 0, maximum: 1 }, corroborationCount: { type: "integer", minimum: 0 }, status: { enum: ["candidate", "validated", "trusted", "rejected"] }, justifiedBy: { type: "array", minItems: 1, items: { $ref: "#/$defs/provenance" } } }
    },
    component: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", required: ["kind"], properties: { kind: { type: "string" }, exposes: { type: "array", items: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", required: ["kind"], properties: { kind: { type: "string" }, exchanges: { type: "array", items: { type: "string" } } } }] } } } }] },
    concept: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", required: ["kind"], properties: { kind: { type: "string" }, attributes: { type: "array", items: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", properties: { datatype: { type: "string" }, optional: { type: "boolean" } } }] } } } }] },
    relationship: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", required: ["kind", "source", "target"], properties: { kind: { enum: ["association", "dependency", "composition", "specialization", "dataflow"] }, source: { type: "string" }, target: { type: "string" } } }] },
    constraint: { allOf: [{ $ref: "#/$defs/element" }, { type: "object", required: ["kind", "formal", "constrains"], properties: { kind: { enum: ["invariant", "precondition", "postcondition", "cardinality", "uniqueness"] }, expression: { type: "string" }, formal: { type: "boolean" }, constrains: { type: "array", minItems: 1, items: { type: "string" } } } }] }
  }
} as const;
