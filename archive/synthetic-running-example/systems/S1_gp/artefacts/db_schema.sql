-- Fastlegekontor System — relational schema (excerpt).
-- Postgres 14. Only tables that back the domain model are shown here.

CREATE TABLE patient (
    id              UUID        PRIMARY KEY,
    family_name     TEXT        NOT NULL,       -- etternavn
    given_name      TEXT        NOT NULL,       -- fornavn
    date_of_birth   DATE        NOT NULL,
    fodselsnummer   CHAR(11)    NOT NULL UNIQUE,-- Folkeregisteret national id
    address         TEXT        NOT NULL,
    consent_share   BOOLEAN     NOT NULL DEFAULT FALSE
);

CREATE TABLE practitioner (
    id              UUID        PRIMARY KEY,
    family_name     TEXT        NOT NULL,
    hpr_nummer      TEXT        NOT NULL UNIQUE,-- Helsepersonellregisteret id
    role            TEXT        NOT NULL
        CHECK (role IN ('allmennlege', 'sykepleier', 'spesialist'))
);

CREATE TABLE appointment (
    id              UUID        PRIMARY KEY,
    patient_id      UUID        NOT NULL REFERENCES patient(id),
    practitioner_id UUID        NOT NULL REFERENCES practitioner(id),
    scheduled_for   TIMESTAMPTZ NOT NULL,
    UNIQUE (practitioner_id, scheduled_for)
);

CREATE TABLE encounter (
    id              UUID        PRIMARY KEY,
    patient_id      UUID        NOT NULL REFERENCES patient(id),
    practitioner_id UUID        NOT NULL REFERENCES practitioner(id),
    appointment_id  UUID        NOT NULL REFERENCES appointment(id),
    started_at      TIMESTAMPTZ NOT NULL,
    ended_at        TIMESTAMPTZ
);

-- Lab requests (rekvisisjoner) are opaque referrals; the practice
-- does not model individual analyses or specimens. The external_ref
-- column holds the id returned by the laboratory system once the
-- request has been accepted.
CREATE TABLE lab_request (
    id                UUID        PRIMARY KEY,
    encounter_id      UUID        NOT NULL REFERENCES encounter(id),
    requested_by      UUID        NOT NULL REFERENCES practitioner(id),
    requested_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    clinical_context  TEXT,
    external_ref      TEXT        -- id assigned by S2 (laboratory)
);
