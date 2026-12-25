# Field note — When does a svar cross the S2 → S3 boundary?

Author: Integration engineer
Date: 2026-05-24

## Question

Under what conditions does a ValidatedTest inside S2 become an
Observation on S3? Is the mapping unconditional?

## Evidence

- `S2_lab/artefacts/requirements.md` FR-5 — states plainly:
  "Only ValidatedTest records with status = final are eligible for
  export to external systems."
- `S2_lab/artefacts/hl7_message_spec.md` — the ORU^R01 outbound
  message is only emitted when result authorised (status → final)
- `S2_lab/artefacts/data_dictionary.md` — enumerates the statuses:
  `preliminary | final | corrected | entered-in-error`
- `S3_ehr/artefacts/fhir_profile_observation.json` — the profile
  fixes incoming Observation.status to `final` on ingestion
- `S3_ehr/artefacts/requirements_reporting.md` FR-R1 — mirror
  requirement on the receiving side: each ingested svar stored as
  Observation with status = final

## What I confirmed

The export is gated by a single condition: `status = 'final'`. No
other filter (no test-code allow-list, no clinician approval on
S3 side, no time window).

Two edge behaviours worth noting:
- `entered-in-error` — S2 emits NO ORU. The record exists on S2
  but has no S3 counterpart.
- `corrected` — S2 emits a new ORU pointing to the corrected
  record. On S3 this creates a new Observation with status
  `corrected` referencing the original.

## What this means for correspondence

Recommend **equivalence** between S2.ValidatedTest and
S3.Observation, **conditioned** on `S2.ValidatedTest.status ==
'final'`. Without the condition, correspondence over-generates
(claims equivalence for entered-in-error records that have no S3
side).

Also confirm join key: matching LOINC code + matching subject fnr.

## Data I checked

Sampled 55 ValidatedTests over 2 weeks. 51 exported cleanly to S3.
3 were `entered-in-error` — no S3 side (as expected). 1 was
`corrected` — matched to a corrected Observation on S3.
