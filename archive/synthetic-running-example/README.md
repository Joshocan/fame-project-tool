# Running Example — Semantic Interoperability in Norwegian Healthcare

> **Archived synthetic fixture:** this is a hand-authored scenario for controlled
> development and testing. It is not a real-system corpus. The curated source
> corpus used by the project is maintained in the `corpora/fame-corpus` submodule.

This folder is the Norwegian healthcare-scenario running example
for the FAME thesis. It provides ground-truth artefacts, models,
and correspondences that the FAME pipelines are expected to
reconstruct.

Prose is written in English so readers who don't speak Norwegian
can follow along; Norwegian institutional terminology
(fødselsnummer, fastlegekontor, sykehusjournal, HPR-nummer,
Helsenorge, Norsk Helsenett) is used throughout so the pipeline
sees the domain vocabulary of a real Norwegian healthcare stack.

## Layers

```
                    Correspondence Layer
                 C_S1_S2_S3.yaml (C1..C5)
                          ▲
                          │ relates
        Semantic Abstraction Layer (M1, M2, M3)
        systems/*/model/*.graphql
                          ▲
                          │ justifiedBy (ProvenanceLink)
              Systems Artefact Layer
              systems/*/artefacts/*
              artefacts_registry.yaml
```

- **Artefact layer** — one bundle per system (`S1_gp` for the
  fastlegekontor, `S2_lab` for the sykehuslaboratorium, `S3_ehr`
  for the sykehusjournal). Realistic-shaped documents (API specs,
  DB schemas, no-basis-* FHIR profiles, requirements, workflow
  docs). These are the *inputs* the FAME pipelines consume.
- **Semantic abstraction layer** — one GraphQL SDL model per
  system, capturing only the **static structure** side of the
  metamodel (Component / Interface / DataConcept / Attribute /
  Relationship / ConstraintRule). Behavioural elements (Capability,
  Operation) are out of scope for this v1.
- **Correspondence layer** — a single `CorrespondenceModel`
  instance declaring C1..C5 across M1/M2/M3, typed as equivalence,
  refinement, overlap, or mismatch, and conditioned by explicit
  compatibility conditions where relevant.

## Directory layout

Two artefact ownership layers now — **systems** (each owns its own docs)
and **integration** (integrator-authored cross-system evidence):

```
archive/synthetic-running-example/
├── README.md                          (this file)
├── metamodel/
│   ├── directives.graphql             shared @justifiedBy, @confidence, @status
│   ├── core.graphql                   SystemModel + structural types
│   ├── correspondence.graphql         CorrespondenceModel + Correspondence
│   └── extensions/
│       ├── fhir_hl7.graphql           international HL7 / FHIR overlay
│       └── fhir_norway.graphql        Norwegian no-basis-*, fødselsnummer,
│                                      HPR-nummer, HER-id, Kjernejournal, Helsenorge
├── artefacts_registry.yaml            canonical SourceArtefact list (systems)
├── systems/                           ── system-owned artefacts + models ──
│   ├── S1_gp/                         Fastlegekontor (GP practice)
│   │   ├── artefacts/                 (6 files — no integration notes here)
│   │   └── model/M1.graphql
│   ├── S2_lab/                        Sykehuslaboratorium (hospital lab)
│   │   ├── artefacts/                 (7 files)
│   │   └── model/M2.graphql
│   └── S3_ehr/                        Sykehusjournal (DIPS-style hospital EHR)
│       ├── artefacts/                 (7 files)
│       └── model/M3.graphql
├── integration/                       ── integrator-authored bundle ──
│   ├── artefacts/                     cross-system field notes (evidence, not answer key)
│   ├── artefacts_registry.yaml        canonical SourceArtefact list (integration)
│   └── relates.yaml                   declares which SystemModels this bundle spans
├── correspondences/
│   └── C_S1_S2_S3.yaml                CorrespondenceModel ground truth (C1..C5)
├── instances/
│   ├── seed.yaml                      hand-authored scenarios (8 patients + edge cases)
│   ├── S1_gp.sample.json              (generated from seed)
│   ├── S2_lab.sample.json             (generated from seed)
│   └── S3_ehr.sample.json             (generated from seed)
└── scripts/
    ├── instantiate_models.py          regenerates instances/*.json from seed
    └── serve_model/                   Node local GraphQL server (see its README)
```

## Artefact ownership — who authored what

Two distinct construction tasks consume different artefact bundles:

| Task                              | Produces          | Consumes                                           |
|-----------------------------------|-------------------|----------------------------------------------------|
| Construct a SystemModel per system| M1 / M2 / M3      | That system's `artefacts/` — API docs, schemas,    |
|                                   |                   | profiles, requirements, workflow — authored by     |
|                                   |                   | the system's own engineering team                  |
| Construct a CorrespondenceModel   | C_S1_S2_S3        | `integration/artefacts/` — field notes, mapping    |
|                                   |                   | rationale, reconciliation rules — authored by the  |
|                                   |                   | integration engineer                               |

The distinction matters for provenance. `integration_notes.md` is
deliberately absent from any `systems/S*/artefacts/` directory —
cross-system knowledge is authored by the integrator and lives in
the integration bundle, not inside any one system's docs.

## Provenance model

Every element in a system model or correspondence carries
`@justifiedBy` directives pointing to entries in
`artefacts_registry.yaml`, with:

- `artefact` — id from the registry (e.g. `S1.api_openapi`)
- `role` — `primary | corroborating | contradicting` (`ProvenanceRole`)
- `excerpt` — a free-text quote from the artefact that supports the element

This mirrors `ModelElement.justifiedBy: ProvenanceLink[]` from the
core metamodel. The pipeline is expected to produce similarly-shaped
provenance; the validator (future) will compare on element
existence, correspondence kind, compatibility condition
satisfaction, and provenance overlap.

## Norwegian identifier authorities

| Identifier | Authority (OID) | Notes |
|---|---|---|
| Fødselsnummer | `urn:oid:2.16.578.1.12.4.1.4.1` (Folkeregisteret) | 11 digits with dobbelt-Mod-11 checksum |
| HPR-nummer | `urn:oid:2.16.578.1.12.4.1.4.4` (Helsepersonellregisteret) | Only HPR-registered clinical staff |
| HER-id | Helsetjenestens katalog | Facility identifier used in meldingsutveksling |
| Organisasjonsnummer | Brønnøysund registry | 9-digit organisation number |

All fødselsnummer values in `instances/seed.yaml` are synthetic but
Mod-11-valid — they pass the dobbelt-Mod-11 algorithm used by
Skatteetaten, so external validators won't reject them. They were
generated to avoid matching any real person.

## Ground-truth correspondences (summary)

Matches the running-example diagram (5 typed cross-system correspondences):

| ID | Kind        | Ends                                                             | Condition                                                                          |
|----|-------------|------------------------------------------------------------------|------------------------------------------------------------------------------------|
| C1 | mismatch    | S1.Practitioner ↔ S3.Kliniker                                    | Same-sounding role, distinct semantics (S3 includes helsesekretær)                 |
| C2 | refinement  | S1.LabRequest → (S2.TestOrder, S2.Specimen)                      | `TestOrder.externalOrderId == LabRequest.externalRef`                              |
| C3 | equivalence | S1.RequestedTest ≡ S2.LaboratoryTest                             | Matching `testCode` under the same `externalOrderId`                               |
| C4 | equivalence | S1.Patient ≡ S2.SubjectOfCare ≡ S3.PatientRecord (**3-way**)     | All three carry `fødselsnummer` under Folkeregisteret + dobbelt-Mod-11 valid       |
| C5 | equivalence | S2.ValidatedTest ≡ S3.Observation                                | `ValidatedTest.status = 'final'` and matching testCode + fødselsnummer             |

## Domain concepts

Per-system concept catalogue matching the diagram.

**S1 — Fastlegekontor:** `Patient`, `Practitioner` (HPR-registered),
`Appointment`, `Encounter`, `Symptom`, `LabRequest` (rekvisisjon —
opaque), `RequestedTest` (individual analysis inside a rekvisisjon).

**S2 — Sykehuslaboratorium:** `SubjectOfCare` (S2's patient-mirror),
`LabTechnician` (bioingeniør), `TestOrder`, `Specimen` (prøve),
`LaboratoryTest` (the analysis run on a specimen), `ResultValue`
(raw measurement), `ValidatedTest` (svar).

**S3 — Sykehusjournal:** `Patient`, `PatientRecord` (journal),
`Kliniker` (broad — may include helsesekretær), `Encounter`,
`Observation`, `DiagnosticReport` (prøvesvar-rapport).

## Edge cases in the seed

| Patient | Scenario | What it exercises |
|---|---|---|
| PAT-A (Ola Nordmann) | routine bloods, all final | Baseline: all correspondences hold |
| PAT-B (Kari Hansen) | `entered_in_error` outcome | **C5 falsifier** — non-final ValidatedTest, no S3.Observation |
| PAT-C (Ingrid Berg) | `s3Only`, no fødselsnummer | **C3 falsifier** — patient exists on S3 by MRN only |
| PAT-D (Yusuf Ahmed) | `cancelled_lab_request` | **C2 falsifier** — S1.LabRequest with no downstream TestOrders |
| PAT-E (Nora Larsen) | routine, single test | Extra clean case |
| PAT-F (Anders Solheim) | two encounters, two rekvisisjoner | Multi-encounter |
| PAT-G (Fatima El-Sayed) | routine, elevated creatinine | Result variety |
| PAT-H (Signe Bjørk) | routine, single test | Extra clean case |

## Running

Regenerate the instance JSON from the seed:

```bash
.venv/bin/python archive/synthetic-running-example/scripts/instantiate_models.py
```

Start a local GraphQL server over the loaded models + instances:

```bash
cd archive/synthetic-running-example/scripts/serve_model
npm install                        # first time only
node serve.mjs --system all --port 4200
```

Then hit `http://localhost:4200/graphql` (GraphiQL) or curl:

```bash
curl -s -X POST localhost:4200/graphql -H 'content-type: application/json' \
     -d '{"query":"{ s1Patients { id fodselsnummer familyName } }"}' | jq
```

## Intended usage

1. **Pipeline input:** point a FAME pipeline (e.g. via `fame_web`)
   at one system's `artefacts/` directory; expect it to reconstruct
   a model comparable to that system's `model/*.graphql`.
2. **Correspondence recovery:** cross-model reasoning over multiple
   pipeline outputs should recover correspondences comparable to
   `C_S1_S2_S3.yaml`.
3. **Instance validation:** `instances/*.sample.json` provides
   concrete instance data conformant to each model — used to check
   that correspondence compatibility conditions actually hold on
   real values, and to detect pipeline output that over-asserts
   correspondences the data doesn't support (falsifiers).
