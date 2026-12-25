# Helsenorge Portal Integration Guide

The patient-facing portal (Helsenorge.no) reads from the
sykehusjournal using the public GraphQL API. This guide describes
the fields the portal displays and the assumptions it makes about
the data.

## Data displayed

The portal shows a patient their:
- Basic demographics (family name, given name, date of birth,
  fødselsnummer).
- Upcoming encounters (from `Encounter`).
- Lab results (svar), presented as a list of `Observation` items
  grouped by `externalOrderId` when available (so results from the
  same originating rekvisisjon are shown together).
- Diagnostic reports (prøvesvar-rapporter), when a clinician has
  produced one.

## Assumptions the portal makes

1. `Observation.status = 'final'` for every lab observation. The
   portal filters out anything that is not final. Preliminary
   observations are never exposed to patients.
2. `Observation.code` is a LOINC code. The portal maps codes to
   patient-friendly labels via a lookup table maintained by the
   patient-experience team (kundeteamet).
3. `Observation.observedAt` is when the sample was drawn, not when
   the result was released. This distinction matters for trending.

## Cross-system reconciliation

The portal itself does not talk to the fastlegekontor system. When
a patient asks their fastlege why a result is not visible in the
portal, the fastlegekontor reconciles by matching
`LabRequest.external_ref` (their side) against
`Observation.externalOrderId` (the sykehusjournal side).

## Known portal limitations

- The portal does not display Observation.interpretation flags.
  Clinician-level detail is only visible in the DiagnosticReport
  narrative conclusion.
- The `Kliniker` linked to an Observation may be a bioingeniør
  rather than a clinician the patient recognises. The portal
  therefore does not display the responsible clinician against
  individual Observations, only against DiagnosticReports.
