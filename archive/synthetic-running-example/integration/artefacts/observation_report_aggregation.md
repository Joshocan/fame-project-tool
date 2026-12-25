# Field note — Observation → DiagnosticReport aggregation on S3

Author: Integration engineer
Date: 2026-05-27

## What I'm mapping

Individual lab results (svar) arriving as Observations on S3
against the clinician-authored DiagnosticReports (prøvesvar-
rapporter) that group them.

## Evidence

- `S3_ehr/artefacts/fhir_profile_diagnosticreport.json` — the S3
  DiagnosticReport profile requires `result` (Observations) `min=1`,
  `max=*`, and allows an optional `conclusion` narrative
- `S3_ehr/artefacts/record_data_model.md` — narrative:
  "A single Observation may appear in multiple DiagnosticReports"
- `S3_ehr/artefacts/requirements_reporting.md` FR-R3 — explicit
  requirement that a clinician (overlege/spesialist) SHALL be able
  to author a report grouping related observations

## What I observed

- Observations exist independently of reports. Not every
  Observation ends up in a report.
- Reports are typically produced from panels that share an
  ordering event (same rekvisisjon / externalOrderId).
- A single Observation MAY appear in multiple reports over time
  (longitudinal trend reports).

## What this means for correspondence

**This is not a cross-system correspondence.** DiagnosticReport
aggregation is an intra-S3 relationship (Observation belongs to
PatientRecord and MAY belong to DiagnosticReport).

However, worth noting: the DiagnosticReport is the artefact a
clinician actually reads. When designing cross-system UI
integration on the S1 side, the report — not the raw Observations
— is often the more useful surface.

## Not a correspondence, but relevant

I don't recommend a cross-system correspondence for this relation.
Belongs to M3's internal composition, already captured by the
`ReportAggregatesObservations` relationship in M3.
