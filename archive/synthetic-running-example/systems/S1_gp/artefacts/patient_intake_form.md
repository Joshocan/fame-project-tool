# Patient Intake Form Specification

Reception staff (helsesekretær) use this form when a new patient
registers at the practice. Fields marked (required) must be captured
before an appointment can be booked.

## Fields

| Field                | Type      | Required | Notes                                            |
|----------------------|-----------|----------|--------------------------------------------------|
| Family name          | text      | yes      | Etternavn as it appears on official ID.          |
| Given name           | text      | yes      | Fornavn; middle names optional.                  |
| Date of birth        | date      | yes      | ISO 8601 (YYYY-MM-DD).                           |
| Fødselsnummer        | text      | yes      | 11 digits from Folkeregisteret, Mod-11 validated.|
| Address              | text      | yes      | Full postal address including postnummer.        |
| Preferred phone      | text      | no       | Any format; not validated by system.             |
| Preferred pronouns   | text      | no       | Free text.                                       |
| Emergency contact    | text      | no       | Name + phone.                                    |
| Consent to share     | boolean   | yes      | Consent for sharing with the hospital journal.   |

## Validation rules

- The fødselsnummer must pass the two Mod-11 check-digit calculations
  (dobbelt-Mod-11). Records without a valid fødselsnummer cannot be
  created; use the D-nummer workflow for foreigners without a
  fødselsnummer.
- Family name and given name are stored as separate fields; do not
  concatenate at capture time.
- Date of birth is captured as a date, not a timestamp. Timezone is
  not recorded.
- The date of birth encoded in the first 6 digits of the fødselsnummer
  MUST match the separately captured date of birth field.

## Downstream use

- The `Patient` record created here is used to book Appointments.
- The fødselsnummer is the national identifier shared with the
  hospital electronic health record system for cross-system
  correspondence and Kjernejournal look-ups.
