# Field note — Message flow across S1, S2, S3 (over Norsk Helsenett)

Author: Integration engineer
Date: 2026-06-02

## Purpose

Document the actual message paths I confirmed between the three
systems. Written after two weeks of packet-tracing on the test
environment.

## Message paths I observed

### 1. Fastlege → Lab (rekvisisjon)

Primary path: HTTPS REST on Norsk Helsenett.
- S1 sends `POST /test-orders` to `lab.local` (S2 endpoint).
- Fallback path exists via HL7 v2 OML^O21 over the NHN
  messaging service. Older lab clients rely on it.

### 2. Lab → Sykehusjournal (svar)

Primary path: HL7 v2 ORU^R01 over the NHN messaging service.
- S2 emits ORU only when `ValidatedTest.status = 'final'` (see
  svar_export_status_rule note).
- The receiving system on S3 parses PID-3 for the patient
  identifier, matches to an existing PatientRecord via
  fødselsnummer, and stores the OBX values as Observations.

REST alternative: `GET /validated-tests?externalOrderId=...` on the
S2 REST API, used by S3's ingestion service when it needs to
reconcile after a message-queue outage.

### 3. Sykehusjournal → Fastlege (result visibility)

No direct S3 → S1 push. Results are surfaced to S1's encounter
view via a read-only iframe embedded from Helsenorge — S1 does not
store the results locally. Reconciliation between the S1 encounter
and the S3 observation is done client-side using
`LabRequest.external_ref` ↔ `Observation.externalOrderId`.

## What this means for correspondence

Not a correspondence per se, but essential *context*: the
correspondences derived from the metamodel (equivalence /
refinement) hold only if these message paths are functioning.

The message-flow evidence is what makes the C4 patient-identity
equivalence testable in practice — without a working PID-3 carry-
through, no automated matching happens.

## Also relevant to the Component / Interface layer

S2 exposes TWO interfaces (REST + HL7 v2). Both are visible in
`S2_lab/artefacts/api_reference.md` and `hl7_message_spec.md`
respectively. This IS an S2-owned fact and appears in M2 as two
Interfaces. My note here just cross-references it.
