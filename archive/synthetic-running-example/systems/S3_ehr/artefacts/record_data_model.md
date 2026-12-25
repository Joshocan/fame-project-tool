# Hospital Sykehusjournal — Record Data Model (excerpt)

Narrative description of the core data model exposed by the hospital
electronic health record (DIPS-style). Written for engineers
integrating with the sykehusjournal from outside the hospital.

## Patient

Patients in the sykehusjournal are identified primarily by
fødselsnummer (Folkeregisteret, OID
urn:oid:2.16.578.1.12.4.1.4.1) and secondarily by a
hospital-local identifier (PAS-id / journalnummer). Patient
records are created through several channels (akuttmottak,
henvisning from fastlege, private booking) but always resolve to a
single logical Patient identified by fødselsnummer.

## Encounter

An Encounter records a visit or contact between a patient and the
hospital. Encounters are created by clinical or administrative
staff and reference the responsible Kliniker.

## Kliniker

Anyone with permission to enter into the record is modelled as a
`Kliniker`. This includes HPR-registered clinical staff
(allmennleger, sykepleiere, overleger) as well as administrative
staff (helsesekretærer) who record factual information such as
arrival and discharge times. The `role` field distinguishes among
these categories, and an `hprNummer` is recorded only where
applicable.

This broad definition is deliberate and is documented so
integrating systems do not confuse sykehusjournal `Kliniker` with
more restrictive external concepts of "clinician" or
"practitioner".

## Observation

An `Observation` is a discrete clinical fact linked to a patient.
Most Observations in the record originate from the
sykehuslaboratorium, arriving via HL7 ORU^R01 or the lab REST API.
For those Observations, `externalOrderId` carries the placer order
number from the original requesting system so downstream systems
(e.g. the fastlegekontor) can reconcile results (svar) back to the
original rekvisisjon.

Observations have their own status (`final`, `amended`,
`corrected`) and are stored regardless of whether a
`DiagnosticReport` is later produced.

## DiagnosticReport

A `DiagnosticReport` (prøvesvar-rapport) aggregates one or more
related Observations into a single clinician-facing report,
optionally with a narrative `conclusion` by an overlege or
spesialist. Reports are created by clinicians reviewing panels of
observations; there is no automatic report generation from raw
observations.

A single Observation may appear in multiple DiagnosticReports (e.g.
a longitudinal creatinine trend appearing in successive
nefrologisk review reports).
