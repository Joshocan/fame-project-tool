# Appointment → Encounter → Lab Request Workflow

The practice's day-to-day workflow is centred on the sequence
**Appointment (time) → Encounter (konsultasjon) → (optional)
LabRequest (rekvisisjon)**.

## Step 1 — Book appointment
- Reception staff (helsesekretær) select a Patient and a
  Practitioner (fastlege / sykepleier), then choose an available time
  slot.
- An `Appointment` is created with `patientId`, `practitionerId`, and
  `scheduledFor`.
- Overlapping appointments for the same Practitioner are rejected by
  the system.

## Step 2 — Patient arrives; start encounter
- On arrival, reception marks the Patient as present.
- The Practitioner clicks "Start konsultasjon", which creates an
  `Encounter` linked to the originating `Appointment`, and records
  `startedAt`.

## Step 3 — Practitioner conducts consultation
- Journal notes, observations, and any prescriptions are captured in
  a separate clinical-notes subsystem (out of scope for this
  document).

## Step 4 — Request labs (optional)
- If lab work is needed, the Practitioner creates a `LabRequest`
  (rekvisisjon) for the current Encounter.
- The practice treats the LabRequest as a **single opaque
  referral**. It carries a clinical-context free-text field but does
  NOT enumerate individual analyses or specimen collection
  instructions. That decomposition is done in the laboratory system.
- Once the laboratory system accepts the request, it returns an
  external reference id which the practice records in
  `lab_request.external_ref`.

## Step 5 — End encounter
- The Practitioner clicks "Avslutt konsultasjon", setting `endedAt`.
- If lab results (svar) are later received (via the hospital
  journal integration), they are surfaced against the Encounter but
  not stored locally.
