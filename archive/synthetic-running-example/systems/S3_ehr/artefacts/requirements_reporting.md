# Hospital Sykehusjournal — Reporting Requirements (excerpt)

## FR-R1 Observation ingestion
The sykehusjournal SHALL ingest laboratory observations arriving
via HL7 ORU^R01 messages over Norsk Helsenett or via the
laboratory REST API (`GET /validated-tests`). Each incoming
validated test (svar) SHALL be stored as one `Observation` with
`status = final`.

## FR-R2 External order traceability
Every ingested `Observation` SHALL carry an `externalOrderId`
identifier equal to the placer order number from the originating
system. This identifier is used to reconcile results back to the
requesting system (typically the fastlegekontor).

## FR-R3 DiagnosticReport aggregation
A clinician (overlege / spesialist) SHALL be able to produce a
`DiagnosticReport` (prøvesvar-rapport) grouping one or more related
Observations for the same Patient, optionally with a narrative
conclusion.

## FR-R4 Observation immutability
An `Observation` MUST NOT be edited in place after ingestion. Errors
are handled by creating a new Observation with
`status = 'corrected'` and linking to the original.

## FR-R5 Clinician association
Every `DiagnosticReport` SHALL be associated with the `Kliniker`
who produced it. Observations sourced from the laboratory MAY be
associated with the bioingeniør who validated them.

## Concept boundaries

The sykehusjournal deliberately uses the term `Kliniker` broadly:
> Anyone with permission to enter into the record is modelled as a
> Kliniker. This includes HPR-registered clinical staff
> (allmennleger, sykepleiere, overleger) as well as administrative
> staff (helsesekretærer) who record factual information.

This is documented explicitly so that integrating systems can align
their models. It is known that the fastlegekontor system uses a
narrower `Practitioner` concept covering only HPR-registered
clinical staff.
