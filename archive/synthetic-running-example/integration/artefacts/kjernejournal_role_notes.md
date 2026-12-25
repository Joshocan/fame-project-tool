# Field note — Kjernejournal producer / consumer roles

Author: Integration engineer
Date: 2026-06-04

## Question

The three systems all interact with Kjernejournal (the national
patient summary). Who produces what, who reads what, and does any
of it matter for cross-system correspondences?

## Evidence

- `S1_gp/artefacts/requirements.md` and `patient_intake_form.md` —
  S1 records consent (`consent_share`) for sharing to the national
  record but does not itself produce Kjernejournal content.
- `S3_ehr/artefacts/record_data_model.md` — S3 produces some
  entries (e.g. discharge summaries when a hospitalisation
  concludes) and reads Kjernejournal for critical alerts.
- `S2_lab/artefacts/hl7_message_spec.md` — S2 does not talk to
  Kjernejournal directly. Lab results reach the national summary
  through S3's export pipeline.

## What I observed

- **S1** — consumer only. Reads Kjernejournal for critical
  allergies / medications when opening a Patient record.
- **S2** — neither producer nor consumer directly. Indirect via S3.
- **S3** — both. Consumer for critical-alert display; producer for
  hospitalisation summaries.

## Relevance to the correspondence model

Not a correspondence in the equivalence / refinement sense. But
worth documenting as **context**: any downstream tool that infers
data provenance based on which systems touch Kjernejournal will
need this mapping.

## Modelling recommendation

None at the CorrespondenceModel level. If the metamodel had a
richer notion of national services in the extension, the
`@kjernejournal(role: ...)` directive could be attached to the
Component or DataConcept in each system model. Currently that
directive is defined in `metamodel/extensions/fhir_norway.graphql`
and applied to S3.Patient and S3.PatientRecord only.
