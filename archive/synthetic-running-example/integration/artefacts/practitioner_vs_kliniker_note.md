# Field note — Practitioner (S1) vs Kliniker (S3)

Author: Integration engineer (interoperability team)
Date: 2026-05-14

## What I looked at

- `S1_gp/artefacts/fhir_profile_practitioner.json` — S1's FHIR
  Practitioner profile
- `S1_gp/artefacts/requirements.md` (FR-2) — S1's own definition of a
  Practitioner
- `S3_ehr/artefacts/record_data_model.md` — S3's narrative on the
  Kliniker concept
- `S3_ehr/artefacts/api_graphql_schema.graphql` — S3's public GraphQL
  API declaring `type Kliniker`
- `S3_ehr/artefacts/requirements_reporting.md` — S3's reporting reqs

## What I observed

The two systems use similar-sounding words for the actor on the
record, but the scope differs.

- **S1.Practitioner** — required to hold an HPR-nummer
  (Helsepersonellregisteret). The S1 profile constrains
  `Practitioner.identifier` slice `hpr` to `min=1`. S1.requirements
  is explicit: administrative staff (helsesekretær, merkantile
  ansatte) are NOT Practitioners in this system.

- **S3.Kliniker** — deliberately broader. S3 admits anyone with
  write permission on the record; `hprNummer` is optional on the
  GraphQL type. S3.record_data_model spells out that
  helsesekretær-authored entries are legal (arrival/discharge
  timestamps etc.).

## What this means for correspondence

The lexical similarity is misleading. Any equivalence claim across
the two would over-generate: many S3 Klinikere have no S1 mapping.

Recommend classifying the relation as **mismatch** (undirected).

## Open concern

When an S3 helsesekretær authors an Observation that lands in an
S1 encounter view, the S1 UI cannot attribute it. Known bug/ticket
INT-2019 tracks the fallback "ukjent forfatter" label. Not a
modelling issue — a UI reconciliation issue.
