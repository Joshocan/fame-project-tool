#!/usr/bin/env python3
"""
Expand `archive/synthetic-running-example/instances/seed.yaml` into
cross-system instance JSON bundles under `archive/synthetic-running-example/instances/`.

Reads:
  instances/seed.yaml
Writes:
  instances/S1_gp.sample.json
  instances/S2_lab.sample.json
  instances/S3_ehr.sample.json

Every element carries a `_provenance` block referencing entries in
artefacts_registry.yaml.

Correspondence coverage (see correspondences/C_S1_S2_S3.yaml):

  * C1 mismatch      — deliberately mixed S3 Clinicians (some without
                       gmcNumber) to sharpen the signal.
  * C2 refinement    — each `routine_bloods` scenario emits 1 S1
                       LabRequest that decomposes into N S2 TestOrders
                       + N S2 Specimens.
                       FALSIFIER: `cancelled_lab_request` scenarios
                       emit the S1 LabRequest but no downstream S2.
  * C3 equivalence   — every patient with a shared NHS number appears
                       on both S1 and S3 with the same value.
                       FALSIFIER: `nhsNumber: null` + `s3Only: true`
                       — patient exists on S3 by MRN alone.
  * C4 refinement    — every scenario with `outcome: all_final` emits
                       one S3 DiagnosticReport aggregating its Observations.
  * C5 equivalence   — `outcome: all_final` emits S2 ValidatedTest
                       (status='final') AND S3 Observation.
                       FALSIFIER: `outcome: entered_in_error` emits
                       S2 ValidatedTest (status='entered-in-error')
                       with NO S3 counterpart.

Requires PyYAML.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml  # type: ignore
except ImportError:
    sys.exit(
        "PyYAML is required. Install with: pip install pyyaml"
    )

BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCES_DIR = BASE_DIR / "instances"
SEED_FILE = INSTANCES_DIR / "seed.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prov(artefact: str, role: str, excerpt: str) -> Dict[str, str]:
    return {"artefact": artefact, "role": role, "excerpt": excerpt}


def _at(date_str: str, offset_min: int) -> str:
    """Convert YYYY-MM-DD + offset minutes into an ISO 8601 UTC timestamp."""
    base = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    ts = base + timedelta(minutes=offset_min)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _test_code_specimen_type(test_code: str) -> str:
    # Minimal mapping matching test_catalog.yaml.
    return {
        "718-7":  "whole_blood",
        "2160-0": "serum",
        "2345-7": "serum",
        "6690-2": "whole_blood",
    }.get(test_code, "serum")


def _test_code_container(test_code: str) -> str:
    return {
        "718-7":  "EDTA",
        "6690-2": "EDTA",
    }.get(test_code, "SST")


def _loinc_display(test_code: str) -> str:
    return {
        "718-7":  "Hemoglobin [Mass/volume] in Blood",
        "2160-0": "Creatinine [Mass/volume] in Serum or Plasma",
        "2345-7": "Glucose [Mass/volume] in Serum or Plasma",
        "6690-2": "Leukocytes [#/volume] in Blood by Automated count",
    }.get(test_code, test_code)


# --- Fødselsnummer validation (dobbelt Modulus-11) --------------------------
# See Wikipedia "Fødselsnummer" — same algorithm used by Skatteetaten.
_FNR_W1 = [3, 7, 6, 1, 8, 9, 4, 5, 2]
_FNR_W2 = [5, 4, 3, 2, 7, 6, 5, 4, 3, 2]

def is_valid_fodselsnummer(fnr: str) -> bool:
    if not fnr or len(fnr) != 11 or not fnr.isdigit():
        return False
    d = [int(c) for c in fnr]
    k1 = 11 - (sum(w * v for w, v in zip(_FNR_W1, d[:9])) % 11)
    k1 = 0 if k1 == 11 else k1
    if k1 == 10 or k1 != d[9]:
        return False
    k2 = 11 - (sum(w * v for w, v in zip(_FNR_W2, d[:10])) % 11)
    k2 = 0 if k2 == 11 else k2
    return k2 != 10 and k2 == d[10]


# ---------------------------------------------------------------------------
# Per-scenario expanders
# ---------------------------------------------------------------------------

def expand_patient_s1(seed: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if seed.get("s3Only"):
        return None                       # S3-only patient — no S1 record
    return {
        "id": f"S1-{seed['id']}",
        "familyName": seed["familyName"],
        "givenName":  seed["givenName"],
        "dateOfBirth": seed["dateOfBirth"],
        "fodselsnummer":  seed["fodselsnummer"],
        "address":    seed.get("address"),
        "_provenance": [
            _prov("S1.api_openapi", "primary",
                  "Patient: required [id, familyName, givenName, dateOfBirth, fodselsnummer]"),
            _prov("S1.patient_intake_form", "corroborating",
                  "Fødselsnummer 11 digits from Folkeregisteret, Mod-11 validated."),
        ],
    }


def expand_patient_s3(seed: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": f"S3-{seed['id']}",
        "fodselsnummer":   seed.get("fodselsnummer"),   # may be null (C3 falsifier)
        "familyName":  seed["familyName"],
        "givenName":   seed["givenName"],
        "dateOfBirth": seed["dateOfBirth"],
        "hospitalMrn": seed.get("hospitalMrn"),
        "_provenance": [
            _prov("S3.identifier_scheme_notes", "primary",
                  "The fastlegekontor and the hospital sykehusjournal both use fødselsnummer as the primary patient identifier under the same authority (Folkeregisteret)."),
        ],
    }


def expand_subject_of_care_s2(seed: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """S2's own concept of 'the patient'. Only created for patients
    with at least one non-cancelled routine_bloods scenario, i.e.
    those the lab has ever actually seen. S3-only, cancelled-only,
    and no-fnr patients get NO SubjectOfCare."""
    if seed.get("s3Only"):
        return None
    if not seed.get("fodselsnummer"):
        return None
    has_lab_activity = any(
        s.get("kind") == "routine_bloods" for s in seed.get("scenarios", [])
    )
    if not has_lab_activity:
        return None
    return {
        "id": f"S2-SOC-{seed['id']}",
        "fodselsnummer": seed["fodselsnummer"],
        "displayName": f"{seed['givenName']} {seed['familyName']}",
        "_provenance": [
            _prov("S2.hl7_message_spec", "primary",
                  "PID-3 - external patient identifier (typically fødselsnummer from Folkeregisteret, OID: urn:oid:2.16.578.1.12.4.1.4.1)"),
        ],
    }


def expand_patient_record_s3(seed: Dict[str, Any], date_hint: str) -> Dict[str, Any]:
    """The DIPS journal per patient. One PatientRecord per S3.Patient."""
    return {
        "id": f"S3-REC-{seed['id']}",
        "patientId": f"S3-{seed['id']}",
        "fodselsnummer": seed.get("fodselsnummer"),
        "hospitalMrn": seed.get("hospitalMrn"),
        "openedAt": _at(date_hint, 8 * 60),
        "_provenance": [
            _prov("S3.record_data_model", "primary",
                  "Patients in the sykehusjournal are identified primarily by fødselsnummer (Folkeregisteret, OID urn:oid:2.16.578.1.12.4.1.4.1) and secondarily by a hospital-local identifier (PAS-id / journalnummer)."),
        ],
    }


def expand_scenario(
    patient: Dict[str, Any],
    scen_idx: int,
    scen: Dict[str, Any],
    stores: Dict[str, Dict[str, List[Dict[str, Any]]]],
) -> None:
    """Populate stores['S1'|'S2'|'S3'] with instances for one scenario."""
    pid = patient["id"]
    date = scen["date"]
    kind = scen["kind"]

    # -------- S1: Appointment + Encounter always exist for kinds that
    # involve a practitioner. `consultation_only` skips S1 entirely for
    # s3Only patients (Rosa case).
    if not patient.get("s3Only"):
        prac = scen["practitionerId"]
        appt_id = f"S1-APT-{pid}-{scen_idx}"
        enc_id  = f"S1-ENC-{pid}-{scen_idx}"

        stores["S1"].setdefault("Appointment", []).append({
            "id": appt_id,
            "patientId": f"S1-{pid}",
            "practitionerId": prac,
            "scheduledFor": _at(date, 9 * 60),   # 09:00
            "_provenance": [
                _prov("S1.workflow_appointment", "primary",
                      "An Appointment is created with patientId, practitionerId, and scheduledFor."),
            ],
        })

        stores["S1"].setdefault("Encounter", []).append({
            "id": enc_id,
            "patientId": f"S1-{pid}",
            "practitionerId": prac,
            "appointmentId": appt_id,
            "startedAt": _at(date, 9 * 60 + 2),
            "endedAt":   _at(date, 9 * 60 + 24),
            "_provenance": [
                _prov("S1.workflow_appointment", "primary",
                      "The Practitioner clicks 'Start konsultasjon', which creates an Encounter linked to the originating Appointment"),
            ],
        })

    # -------- S3 sykehusjournal-side Encounter (always present, uses S3 kliniker)
    s3_clinician = scen.get("s3EncounterClinicianId")
    if s3_clinician:
        stores["S3"].setdefault("Encounter", []).append({
            "id": f"S3-ENC-{pid}-{scen_idx}",
            "patientId": f"S3-{pid}",
            "klinikerId": s3_clinician,
            "startedAt": _at(date, 14 * 60),     # 14:00
            "endedAt":   _at(date, 14 * 60 + 15),
            "_provenance": [
                _prov("S3.record_data_model", "primary",
                      "An Encounter records a visit or contact between a patient and the hospital."),
            ],
        })

    # -------- If no lab work, we're done for this scenario
    if kind == "consultation_only":
        return

    # -------- S1: Symptom (if the scenario carries one)
    symptom_text = scen.get("symptom")
    sym_id = None
    if symptom_text and not patient.get("s3Only"):
        sym_id = f"S1-SYM-{pid}-{scen_idx}"
        stores["S1"].setdefault("Symptom", []).append({
            "id": sym_id,
            "encounterId": f"S1-ENC-{pid}-{scen_idx}",
            "patientId": f"S1-{pid}",
            "code": None,
            "description": symptom_text,
            "_provenance": [
                _prov("S1.workflow_appointment", "primary",
                      "Journal notes, observations, and any prescriptions are captured in a separate clinical-notes subsystem"),
            ],
        })

    # -------- S1: LabRequest (for both routine_bloods and cancelled_lab_request)
    lr_id = f"S1-LR-{pid}-{scen_idx}"
    stores["S1"].setdefault("LabRequest", []).append({
        "id": lr_id,
        "encounterId": f"S1-ENC-{pid}-{scen_idx}",
        "patientId": f"S1-{pid}",
        "requestedBy": scen["practitionerId"],
        "requestedAt": _at(date, 9 * 60 + 20),
        "clinicalContext": scen.get("clinicalContext"),
        # externalRef is populated only when the request was accepted by S2
        "externalRef": lr_id if kind != "cancelled_lab_request" else None,
        "_provenance": [
            _prov("S1.workflow_appointment", "primary",
                  "The practice treats the LabRequest as a single opaque referral."),
        ],
    })

    # -------- S1: RequestedTest per requested test code (both kinds)
    for test_idx, tcode in enumerate(scen.get("tests", []), start=1):
        stores["S1"].setdefault("RequestedTest", []).append({
            "id": f"S1-RT-{pid}-{scen_idx}-{test_idx}",
            "labRequestId": lr_id,
            "testCode": tcode,
            "display": _loinc_display(tcode),
            "justifiedBySymptomId": sym_id,
            "_provenance": [
                _prov("S1.workflow_appointment", "primary",
                      "The practice treats the LabRequest as a single opaque referral"),
            ],
        })

    # If cancelled, no downstream S2/S3 (C2 falsifier)
    if kind == "cancelled_lab_request":
        return

    # -------- S2/S3 chain for routine_bloods
    if kind != "routine_bloods":
        return

    outcome = scen.get("outcome", "all_final")
    tests: List[str] = scen["tests"]
    results = scen.get("results", {})
    fnr = patient["fodselsnummer"] or ""
    soc_id = f"S2-SOC-{pid}"                          # C4 join anchor on S2

    observations_for_report: List[str] = []

    for test_idx, tcode in enumerate(tests, start=1):
        suffix = f"{pid}-{scen_idx}-{test_idx}"

        to_id  = f"TO-{suffix}"
        spm_id = f"SPM-{suffix}"
        lt_id  = f"LT-{suffix}"        # LaboratoryTest
        rv_id  = f"RV-{suffix}"        # ResultValue
        vt_id  = f"VT-{suffix}"
        obs_id = f"OBS-{suffix}"

        stores["S2"].setdefault("TestOrder", []).append({
            "id": to_id,
            "externalOrderId": lr_id,
            "subjectOfCareId": soc_id,             # C4 link (SubjectOfCare)
            "patientExternalId": fnr,
            "orderingFacility": "LEGEKONTOR-01",   # HER-id of the ordering facility
            "testCode": tcode,
            "priority": "routine",
            "orderedAt": _at(date, 9 * 60 + 22),
            "_provenance": [
                _prov("S2.data_dictionary", "primary",
                      "TestOrder - Internal record representing exactly one analysis to be performed."),
            ],
        })

        stores["S2"].setdefault("Specimen", []).append({
            "id": spm_id,
            "testOrderId": to_id,
            "specimenType": _test_code_specimen_type(tcode),
            "collectedAt":  _at(date, 9 * 60 + 34),
            "collectedBy":  "S2-BIO-014",          # LabTechnician id
            "containerType": _test_code_container(tcode),
            "volumeMl": 5.0,
            "_provenance": [
                _prov("S2.requirements", "primary",
                      "For every TestOrder, a Specimen record SHALL be created at the moment the physical sample (prøve) is drawn."),
            ],
        })

        stores["S2"].setdefault("LaboratoryTest", []).append({
            "id": lt_id,
            "testOrderId": to_id,
            "specimenId":  spm_id,
            "testCode":    tcode,
            "runAt": _at(date, 10 * 60 + 45),
            "_provenance": [
                _prov("S2.data_dictionary", "primary",
                      "TestOrder - Internal record representing exactly one analysis to be performed."),
            ],
        })

        result = results.get(tcode, {})
        stores["S2"].setdefault("ResultValue", []).append({
            "id": rv_id,
            "laboratoryTestId": lt_id,
            "valueNumeric": result.get("value"),
            "valueString":  None,
            "unit":           result.get("unit"),
            "referenceRange": result.get("range"),
            "producedAt": _at(date, 11 * 60 + 12),
            "_provenance": [
                _prov("S2.requirements", "primary",
                      "The analyser produces a TestResult per (TestOrder, Specimen) pair. Results are held in a preliminary state until reviewed."),
            ],
        })

        # ValidatedTest (svar) — status decides whether S3.Observation is emitted
        vt_status = "final" if outcome == "all_final" else "entered-in-error"
        stores["S2"].setdefault("ValidatedTest", []).append({
            "id": vt_id,
            "resultValueId": rv_id,
            "validatedByTechnicianId": "S2-BIO-007",   # LabTechnician who released the svar
            "validatedAt":  _at(date, 13 * 60 + 2),
            "status":       vt_status,
            "interpretation": result.get("interpretation"),
            "_provenance": [
                _prov("S2.requirements", "primary",
                      "Only ValidatedTest records with status = final are eligible for export to external systems."),
            ],
        })

        if outcome == "all_final":
            stores["S3"].setdefault("Observation", []).append({
                "id": obs_id,
                "patientId": f"S3-{pid}",
                "patientRecordId": f"S3-REC-{pid}",   # Observation belongsTo PatientRecord
                "externalOrderId": lr_id,             # C2 + C5 join key
                "code":  tcode,
                "valueNumeric": result.get("value"),
                "valueString":  None,
                "unit":         result.get("unit"),
                "status": "final",
                "observedAt": _at(date, 9 * 60 + 34),
                "_provenance": [
                    _prov("S3.requirements_reporting", "primary",
                          "Each incoming validated test (svar) SHALL be stored as one Observation with status = final."),
                ],
            })
            observations_for_report.append(obs_id)

    # Emit S3.DiagnosticReport (prøvesvar-rapport) if there are any
    # Observations to aggregate
    reporting_clinician = scen.get("reportingClinicianId")
    if observations_for_report and reporting_clinician:
        stores["S3"].setdefault("DiagnosticReport", []).append({
            "id": f"S3-DR-{pid}-{scen_idx}",
            "patientId": f"S3-{pid}",
            "encounterId": f"S3-ENC-{pid}-{scen_idx}",  # Encounter contains DiagnosticReport
            "klinikerId": reporting_clinician,
            "status": "final",
            "observationIds": observations_for_report,
            "conclusion": scen.get("clinicalContext"),
            "producedAt": _at(date, 15 * 60),
            "_provenance": [
                _prov("S3.fhir_diagnosticreport", "primary",
                      "A DiagnosticReport (prøvesvar-rapport) groups one or more related Observations into a single clinician-facing report."),
            ],
        })


# ---------------------------------------------------------------------------
# Build S1 practitioners and S3 clinicians from the seed
# ---------------------------------------------------------------------------

def build_practitioners(seed_pracs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for p in seed_pracs:
        out.append({
            "id": p["id"],
            "familyName": p["familyName"],
            "hprNummer":  p["hprNummer"],
            "role":       p["role"],
            "_provenance": [
                _prov("S1.fhir_practitioner", "primary",
                      "HPR-nummer from Helsepersonellregisteret; required for all Practitioners in this system."),
            ],
        })
    return out


def build_technicians(seed_techs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for t in seed_techs:
        out.append({
            "id": t["id"],
            "familyName": t["familyName"],
            "hprNummer":  t["hprNummer"],
            "role":       t["role"],
            "_provenance": [
                _prov("S2.requirements", "primary",
                      "A qualified laboratory scientist (bioingeniør / lab-medisiner) SHALL review each TestResult and, if acceptable, promote it to a ValidatedTest with status = final."),
            ],
        })
    return out


def build_clinicians(seed_clins: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for c in seed_clins:
        prov = _prov("S3.record_data_model", "primary",
                     "Anyone with permission to enter into the record is modelled as a Kliniker.")
        if c["hprNummer"] is None:
            prov = _prov("S3.record_data_model", "primary",
                         "This includes HPR-registered clinical staff (allmennleger, sykepleiere, overleger) as well as administrative staff (helsesekretærer) who record factual information such as arrival and discharge times.")
        out.append({
            "id":         c["id"],
            "familyName": c["familyName"],
            "role":       c["role"],
            "hprNummer":  c["hprNummer"],
            "_provenance": [prov],
        })
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(stores: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> List[str]:
    """Referential + correspondence-consistency checks."""
    errors: List[str] = []

    s1 = stores["S1"]
    s2 = stores["S2"]
    s3 = stores["S3"]

    # Structural: every instance has id + _provenance
    for sys_key, sys in stores.items():
        for concept, items in sys.items():
            for i, item in enumerate(items):
                if not item.get("id"):
                    errors.append(f"{sys_key}.{concept}[{i}] missing 'id'")
                if not item.get("_provenance"):
                    errors.append(f"{sys_key}.{concept}[{i}] missing '_provenance'")

    # Fødselsnummer format + Mod-11 check (skip when null: C3 falsifier)
    for pat in s1.get("Patient", []):
        fnr = pat.get("fodselsnummer")
        if fnr is not None and not is_valid_fodselsnummer(fnr):
            errors.append(f"S1.Patient {pat['id']} has invalid fodselsnummer {fnr!r} (Mod-11 check failed)")
    for pat in s3.get("Patient", []):
        fnr = pat.get("fodselsnummer")
        if fnr is not None and not is_valid_fodselsnummer(fnr):
            errors.append(f"S3.Patient {pat['id']} has invalid fodselsnummer {fnr!r} (Mod-11 check failed)")

    # Every S2.TestOrder.externalOrderId must resolve to an S1.LabRequest
    lr_ids = {lr["id"] for lr in s1.get("LabRequest", [])}
    for to in s2.get("TestOrder", []):
        if to["externalOrderId"] not in lr_ids:
            errors.append(f"S2.TestOrder {to['id']} externalOrderId {to['externalOrderId']} not found in S1.LabRequest")

    # Every S3.Observation.externalOrderId must resolve to an S1.LabRequest
    for obs in s3.get("Observation", []):
        if obs["externalOrderId"] not in lr_ids:
            errors.append(f"S3.Observation {obs['id']} externalOrderId {obs['externalOrderId']} not found in S1.LabRequest")

    # C5: every S3.Observation must have a corresponding S2.ValidatedTest
    # (same externalOrderId, same code, status='final').
    # Chain: ValidatedTest -> ResultValue -> LaboratoryTest -> TestOrder.
    vt_by_key = {}
    for vt in s2.get("ValidatedTest", []):
        rv = next((r for r in s2.get("ResultValue", []) if r["id"] == vt["resultValueId"]), None)
        if rv is None:
            continue
        lt = next((l for l in s2.get("LaboratoryTest", []) if l["id"] == rv["laboratoryTestId"]), None)
        if lt is None:
            continue
        to = next((o for o in s2.get("TestOrder", []) if o["id"] == lt["testOrderId"]), None)
        if to is None:
            continue
        vt_by_key[(to["externalOrderId"], to["testCode"])] = vt

    for obs in s3.get("Observation", []):
        key = (obs["externalOrderId"], obs["code"])
        vt = vt_by_key.get(key)
        if vt is None:
            errors.append(f"C5 broken: S3.Observation {obs['id']} has no matching S2.ValidatedTest for {key}")
        elif vt["status"] != "final":
            errors.append(f"C5 broken: S3.Observation {obs['id']} exists but matching S2.ValidatedTest {vt['id']} has status={vt['status']!r}")

    # C4: for every S1.Patient with fnr, verify S2.SubjectOfCare and
    # S3.PatientRecord share the same fnr.
    s1_pat_by_fnr = {p["fodselsnummer"]: p for p in s1.get("Patient", []) if p.get("fodselsnummer")}
    for pat in s1.get("Patient", []):
        fnr = pat.get("fodselsnummer")
        if not fnr:
            continue
        s2_soc = next((s for s in s2.get("SubjectOfCare", []) if s["fodselsnummer"] == fnr), None)
        s3_rec = next((r for r in s3.get("PatientRecord", []) if r.get("fodselsnummer") == fnr), None)
        # SubjectOfCare only required when the lab has ever been engaged;
        # PatientRecord required for every S3.Patient (which we always emit).
        if s3_rec is None:
            errors.append(f"C4 broken: S1.Patient {pat['id']} has no matching S3.PatientRecord for fnr {fnr}")
        # We don't error on missing SubjectOfCare — it's legitimately absent
        # for patients the lab never saw (e.g., cancelled-only, consultation-only).

    return errors


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    if not SEED_FILE.exists():
        sys.exit(f"Seed file not found: {SEED_FILE}")

    seed = yaml.safe_load(SEED_FILE.read_text(encoding="utf-8"))

    stores: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"S1": {}, "S2": {}, "S3": {}}

    # People
    stores["S1"]["Practitioner"]   = build_practitioners(seed.get("practitioners", []))
    stores["S2"]["LabTechnician"]  = build_technicians(seed.get("technicians", []))
    stores["S3"]["Kliniker"]       = build_clinicians(seed.get("clinicians", []))

    # Patients + scenarios
    for patient_seed in seed.get("patients", []):
        # S2.SubjectOfCare — only for patients the lab has actually seen
        s2_soc = expand_subject_of_care_s2(patient_seed)
        if s2_soc is not None:
            stores["S2"].setdefault("SubjectOfCare", []).append(s2_soc)

        # S3.PatientRecord — one per S3 Patient (including s3Only Rosa)
        first_scen_date = None
        if patient_seed.get("scenarios"):
            first_scen_date = patient_seed["scenarios"][0].get("date")
        stores["S3"].setdefault("PatientRecord", []).append(
            expand_patient_record_s3(patient_seed, first_scen_date or "2026-01-01")
        )

        s1_pat = expand_patient_s1(patient_seed)
        if s1_pat is not None:
            stores["S1"].setdefault("Patient", []).append(s1_pat)

        # Every patient (including s3Only) gets an S3 Patient record
        stores["S3"].setdefault("Patient", []).append(expand_patient_s3(patient_seed))

        for scen_idx, scen in enumerate(patient_seed.get("scenarios", []), start=1):
            expand_scenario(patient_seed, scen_idx, scen, stores)

    # Validate
    errors = validate(stores)
    if errors:
        print("Validation failed:")
        for e in errors:
            print(f"  - {e}")
        return 1

    # Write bundles
    for sys_key, path_key in [("S1", "S1_gp"), ("S2", "S2_lab"), ("S3", "S3_ehr")]:
        bundle = {
            "model": {"S1": "M1", "S2": "M2", "S3": "M3"}[sys_key],
            "system": path_key,
            "instances": stores[sys_key],
        }
        out = INSTANCES_DIR / f"{path_key}.sample.json"
        out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        total = sum(len(v) for v in stores[sys_key].values())
        print(f"wrote {out.relative_to(BASE_DIR)}  ({total} instances across {len(stores[sys_key])} types)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
