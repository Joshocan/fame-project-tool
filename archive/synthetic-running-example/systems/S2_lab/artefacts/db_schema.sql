-- Sykehuslaboratorium — relational schema (excerpt).
-- Oracle 19c. Only tables directly backing the domain model are shown.

CREATE TABLE test_order (
    id                VARCHAR2(36)   PRIMARY KEY,
    external_order_id VARCHAR2(64)   NOT NULL,  -- placer order (e.g. S1 rekvisisjon id)
    patient_ext_id    VARCHAR2(20)   NOT NULL,  -- external patient id (fødselsnummer)
    ordered_at        TIMESTAMP      NOT NULL,
    ordering_facility VARCHAR2(64)   NOT NULL,  -- e.g. "LEGEKONTOR-01" (HER-id)
    test_code         VARCHAR2(32)   NOT NULL,  -- LOINC code
    priority          VARCHAR2(16)   NOT NULL,  -- routine | urgent | stat
    CONSTRAINT test_order_priority_ck CHECK (priority IN ('routine','urgent','stat'))
);

CREATE TABLE specimen (
    id               VARCHAR2(36)   PRIMARY KEY,
    test_order_id    VARCHAR2(36)   NOT NULL REFERENCES test_order(id),
    specimen_type    VARCHAR2(32)   NOT NULL,   -- e.g. serum, plasma, urine
    collected_at     TIMESTAMP      NOT NULL,
    collected_by     VARCHAR2(64),               -- bioingeniør id
    container_type   VARCHAR2(32),
    volume_ml        NUMBER(6,2)
);

CREATE TABLE test_result (
    id               VARCHAR2(36)   PRIMARY KEY,
    test_order_id    VARCHAR2(36)   NOT NULL REFERENCES test_order(id),
    specimen_id      VARCHAR2(36)   NOT NULL REFERENCES specimen(id),
    value_numeric    NUMBER(18,6),
    value_string     VARCHAR2(200),
    unit             VARCHAR2(32),
    reference_range  VARCHAR2(64),
    produced_at      TIMESTAMP      NOT NULL
);

-- ValidatedTest is a test_result that has been reviewed and released
-- (svar). The lab NEVER emits an ORU^R01 for a test_result whose
-- status is not "final". See hl7_message_spec.md.
CREATE TABLE validated_test (
    id               VARCHAR2(36)   PRIMARY KEY,
    test_result_id   VARCHAR2(36)   NOT NULL REFERENCES test_result(id) UNIQUE,
    validated_by     VARCHAR2(64)   NOT NULL,   -- lab scientist id
    validated_at     TIMESTAMP      NOT NULL,
    status           VARCHAR2(16)   NOT NULL,
    interpretation   VARCHAR2(200),
    CONSTRAINT validated_test_status_ck CHECK (status IN ('final','corrected','entered-in-error'))
);
