# Fastlegekontor System — Functional Requirements (excerpt)

Version 2.4 — maintained by the practice IT lead.

## FR-1 Patient registration
The system SHALL allow reception staff to register a new patient
using the patient intake form. Registration produces a `Patient`
record identified by a practice-local id and cross-referenced by
fødselsnummer (Folkeregisteret).

## FR-2 Practitioner management
The system SHALL maintain a `Practitioner` record for every
clinician authorised to conduct encounters. Each Practitioner is
identified by HPR-nummer (Helsepersonellregisteret).

**Note:** In this system, a `Practitioner` denotes a clinician with
an HPR-registered role (allmennlege, sykepleier, spesialist).
Administrative staff (helsesekretær, merkantile ansatte) are not
modelled as practitioners and cannot be assigned to encounters.

## FR-3 Appointment booking
An `Appointment` (time) SHALL be booked between a Patient and a
Practitioner for a specified date and time. Overlapping appointments
for the same Practitioner are rejected.

## FR-4 Encounter (konsultasjon)
When a patient attends an appointment, an `Encounter` is created
that references the originating Appointment, the Patient, and the
Practitioner. An Encounter may produce one or more lab requests.

## FR-5 Lab requesting (rekvisisjon)
During or after an Encounter, the Practitioner MAY create a
`LabRequest`. The practice treats a lab request as a single referral
to the external laboratory; the practice does not decide which
specific analyses are performed or how specimens (prøver) are
collected. That is the responsibility of the receiving laboratory
system.

## FR-6 Result viewing (svar)
Validated lab results are surfaced back to the Encounter view via
an integration with the hospital electronic health record. Results
are not stored locally. The exact integration surface (protocol,
identifier mapping, timing) is out of scope for this document — it
lives in the integration bundle maintained by the interoperability
engineer.

## Out of scope
Billing to Helfo, e-prescriptions (e-resept), and Helsenorge patient
portal features are not part of this system version.
