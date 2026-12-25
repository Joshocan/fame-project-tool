# Serve the running-example models locally

Small Node script that loads M1/M2/M3, auto-generates a GraphQL
`Query` root from every `@dataConcept` type, and resolves against
the `instances/*.sample.json` bundles.

## Install (once)

```bash
cd archive/synthetic-running-example/scripts/serve_model
npm install
```

## Run

```bash
# Serve S1 only (default), :4000
node serve.mjs

# Serve a specific system
node serve.mjs --system S2
node serve.mjs --system S3

# Merge M1 + M2 + M3 into a single schema (useful for cross-system queries)
node serve.mjs --system all

# Custom port
node serve.mjs --system all --port 4001
```

Open [http://localhost:4000/graphql](http://localhost:4000/graphql) for
GraphiQL (tab-completion + docs pane).

## What gets auto-generated

For every `type X @dataConcept(...)` in the loaded model(s), two
root fields are added:

```graphql
xById(id: ID!): X       # returns one instance by id (or null)
allXs: [X!]!            # returns every instance of type X
```

Plus two meta helpers:

```graphql
systems: [String!]!     # which systems were loaded
loadedTypes: [String!]! # which domain types are queryable
```

## Terminal queries (curl)

```bash
# List all patients (works whether you launched --system S1 or --system all)
curl -s -X POST localhost:4000/graphql \
     -H 'content-type: application/json' \
     -d '{"query":"{ allPatients { id familyName nhsNumber } }"}' | jq

# Fetch by id
curl -s -X POST localhost:4000/graphql \
     -H 'content-type: application/json' \
     -d '{"query":"{ patientById(id:\"S1-PAT-000042\") { familyName dateOfBirth } }"}' | jq

# Cross-system (start with `--system all`) — inspect the same NHS number on S1 and S3
curl -s -X POST localhost:4000/graphql \
     -H 'content-type: application/json' \
     -d '{"query":"{ allPatients { id nhsNumber familyName } }"}' | jq

# Introspect the schema
curl -s -X POST localhost:4000/graphql \
     -H 'content-type: application/json' \
     -d '{"query":"{ __schema { queryType { fields { name type { name kind } } } } }"}' | jq
```

## Notes

- The per-system `M*.graphql` files declare a placeholder
  `type Query { _ping }`; the server strips it and injects the
  generated Query root, so all root fields come from the
  auto-generated code path.
- The metamodel directives (`@justifiedBy`, `@component`,
  `@dataConcept`, `@fhirResource`, etc.) are declared to the runtime
  but not enforced at query time — they're pure metadata carried by
  the schema.
- `_provenance` blocks on instances are visible on any type that has
  a matching field. The current models do not declare `_provenance`
  as a queryable field, so it is dropped from responses. Add
  `_provenance: [ProvenanceRef!]` to a model type if you want to
  surface it via GraphQL.
