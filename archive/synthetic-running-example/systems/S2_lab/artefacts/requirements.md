# Sykehuslaboratorium — Functional Requirements (excerpt)

## FR-1 Test order intake
The system SHALL accept lab orders via HL7 v2 (OML^O21) messages
over Norsk Helsenett or via the REST `POST /test-orders` endpoint.
A single external order MAY contain multiple analyses. Each
requested analysis is stored as a separate `TestOrder` record so
that specimen handling and result reporting can be tracked
independently.

## FR-2 Specimen tracking
For every `TestOrder`, a `Specimen` record SHALL be created at the
moment the physical sample (prøve) is drawn. The specimen record
captures `specimenType`, `collectedAt`, `collectedBy` (bioingeniør
id), and container details. A TestOrder without a Specimen MUST NOT
proceed to analysis.

## FR-3 Result production
The analyser produces a `TestResult` per (TestOrder, Specimen)
pair. Results are held in a preliminary state until reviewed.

## FR-4 Result validation (godkjenning av svar)
A qualified laboratory scientist (bioingeniør / lab-medisiner)
SHALL review each `TestResult` and, if acceptable, promote it to a
`ValidatedTest` with `status = final`. Only `ValidatedTest` records
with `status = final` are eligible for export to external systems.

## FR-5 Export
Validated final results (svar) SHALL be pushed to the hospital
sykehusjournal via HL7 v2 (ORU^R01) over Norsk Helsenett or, on
request, retrieved via the REST `GET /validated-tests` endpoint.

## Concept model summary

The laboratory system distinguishes four separate concepts that
external ordering systems often collapse into a single "lab
request" (rekvisisjon):

| Lab concept     | Meaning                                                  |
|-----------------|----------------------------------------------------------|
| `TestOrder`     | Request to run one specific analysis.                    |
| `Specimen`      | The physical sample (prøve) the analysis is run on.      |
| `TestResult`    | Raw value produced by the analyser (may be preliminary). |
| `ValidatedTest` | A `TestResult` that a bioingeniør has reviewed and released (svar).|

External systems (e.g. the fastlegekontor) frequently treat a
single "rekvisisjon" as one opaque item; internally, that one
request maps to one-or-more TestOrders + Specimens + TestResults +
ValidatedTests.
