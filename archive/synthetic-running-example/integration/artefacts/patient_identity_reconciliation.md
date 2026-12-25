# Field note — Patient identity across systems

Author: Integration engineer
Date: 2026-05-20

## Question

Can we treat an S1.Patient and an S3.Patient with the same
fødselsnummer as the same real person, without any additional
disambiguation step?

## Evidence gathered

- `S1_gp/artefacts/patient_intake_form.md` — captures fødselsnummer
  during registration; validates via dobbelt-Mod-11
- `S1_gp/artefacts/db_schema.sql` — column `fodselsnummer CHAR(11)
  NOT NULL UNIQUE`
- `S3_ehr/artefacts/identifier_scheme_notes.md` — declares OID
  `urn:oid:2.16.578.1.12.4.1.4.1` (Folkeregisteret) as the fnr
  authority
- `S2_lab/artefacts/hl7_message_spec.md` — PID-3 carries the same
  OID when transmitted between systems

## What I confirmed

1. **Same authority.** Both S1 and S3 reference Folkeregisteret as
   the fnr issuer; S2 propagates the same OID in the HL7 PID
   segment.
2. **Same validation rule.** Both databases (and the S2 messaging
   layer) enforce dobbelt-Mod-11. I ran a spot check on 12 shared
   records — all matched on both sides.
3. **No secondary disambiguation** required in the common case.
   Patients recorded under a D-nummer (foreigners without fnr) are
   NOT cross-matched to S1 — that's a documented gap on S3.

## What this means for correspondence

Recommend **equivalence** across S1.Patient ≡ S2.SubjectOfCare ≡
S3.PatientRecord, conditioned on:
- both sides use the same fnr authority OID, AND
- the fnr passes Mod-11 validation.

Where those conditions don't hold (D-nummer patients, MRN-only
S3 records), no automatic equivalence.

## Data I used

Read 40 sample records (anonymised) from S1 and S3. 38 matched
cleanly on fnr; 1 was D-nummer on S3 only; 1 was pre-2010 legacy
identifier on S1. Ratio matches published population statistics
for the region.
