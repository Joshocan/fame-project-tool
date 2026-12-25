# Sykehuslaboratorium REST API Reference

The hospital laboratory exposes a small REST surface for external
systems (fastlegekontorer, other hospitals) that prefer not to send
HL7 v2 messages. All endpoints require mTLS + JWT and traffic runs
over Norsk Helsenett.

Base URL: `https://lab.local/api/v1`

## Test orders

### `POST /test-orders`

Create one or more test orders from an external lab request
(rekvisisjon).

**Request body**
```json
{
  "externalOrderId":  "S1-REK-2026-000123",
  "patientExternalId":"03117440159",
  "orderingFacility": "LEGEKONTOR-01",
  "tests": [
    { "testCode": "718-7",  "priority": "routine" },
    { "testCode": "2160-0", "priority": "routine" }
  ]
}
```

**Response**
```json
{
  "orders": [
    { "id": "TO-2026-777001", "testCode": "718-7"  },
    { "id": "TO-2026-777002", "testCode": "2160-0" }
  ]
}
```

Each element in the request `tests` array produces a separate
`TestOrder` on the lab side.

### `GET /test-orders/{id}`
Retrieve a single `TestOrder`.

## Specimens

### `POST /specimens`

Record that a specimen (prøve) was collected for a given TestOrder.

**Request body**
```json
{
  "testOrderId":   "TO-2026-777001",
  "specimenType":  "serum",
  "collectedAt":   "2026-07-16T09:34:00Z",
  "collectedBy":   "bio-014",
  "containerType": "SST",
  "volumeMl":      5.0
}
```

## Validated tests (svar)

### `GET /validated-tests/{id}`

Retrieve a single `ValidatedTest`. Only returned when
`status = final`. Preliminary or unvalidated results are not
exposed through this endpoint.

### `GET /validated-tests?externalOrderId=...`

Retrieve every ValidatedTest that stems from a given external lab
request. Useful for the fastlegekontor to reconcile results back to
its `LabRequest.external_ref`.
