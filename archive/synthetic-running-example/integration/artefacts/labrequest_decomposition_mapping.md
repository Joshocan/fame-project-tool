# Field note — LabRequest (rekvisisjon) decomposition on the lab side

Author: Integration engineer
Date: 2026-05-16

## Question I was investigating

If a fastlege submits a single `POST /lab-requests` payload from S1
carrying (e.g.) two analyses, how does that appear inside the lab
system? Is it one record on the S2 side, or several?

## What I looked at

- `S1_gp/artefacts/api_openapi.yaml` — S1 exposes `POST /lab-requests`
  with a single `LabRequest` object; no `tests[]` sub-array
- `S1_gp/artefacts/workflow_appointment.md` — describes the LabRequest
  as a "single opaque referral"
- `S2_lab/artefacts/api_reference.md` — sample `POST /test-orders`
  payload with a `tests[]` array; each element yields a separate
  TestOrder id
- `S2_lab/artefacts/hl7_message_spec.md` — OML^O21 with a single ORC
  can carry multiple OBR segments
- `S2_lab/artefacts/data_dictionary.md` — explicit statement:
  "If an external order requests three analyses, three TestOrder
  records are created."

## What I observed

- On the S1 side, one rekvisisjon = one record. No enumeration of
  tests. Just a clinical-context free-text field.
- On the S2 side, one incoming rekvisisjon → N TestOrders + N
  Specimens (typically drawn from a shared physical sample but
  tracked per TestOrder).
- The link between the two: the placer order number on the S2 side
  (`TestOrder.externalOrderId`) equals the S1 record's own id
  (`LabRequest.externalRef` once accepted).

## What this means for correspondence

S1's `LabRequest` and S2's `(TestOrder, Specimen)` are related by
**refinement**, not equivalence. S1's abstract concept has an
n-way structural refinement on the S2 side.

Compatibility condition worth surfacing:
`S2.TestOrder.externalOrderId == S1.LabRequest.externalRef`

## Edge case observed

Cancelled rekvisisjoner never send to S2. An orphan `LabRequest`
on S1 (no matching TestOrders on S2) is legitimate — do not treat
absence of TestOrders as a mapping bug.
