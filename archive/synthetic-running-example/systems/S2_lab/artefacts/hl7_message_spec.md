# HL7 v2 Message Specification — Sykehuslaboratorium

The hospital laboratory receives test orders and returns validated
results using HL7 v2.5 messaging (meldingsutveksling) over Norsk
Helsenett.

## OML^O21 — Laboratory Order Message

Sent to the lab by ordering systems (e.g. the fastlegekontor) when a
new lab request (rekvisisjon) is to be processed. On receipt, the
laboratory creates one or more `TestOrder` records and, once the
sample (prøve) is collected, a matching `Specimen` record.

### Segments (relevant only)

| Segment | Meaning                                                        |
|---------|----------------------------------------------------------------|
| MSH     | Message header                                                 |
| PID     | Patient identification (fødselsnummer carried in PID-3)        |
| ORC     | Common order control                                           |
| OBR     | Observation request — one per TestOrder                        |
| SPM     | Specimen — one per Specimen record                             |

Note: an incoming OML often contains a single ORC with multiple OBR
segments, meaning a single external lab request decomposes into
multiple TestOrders inside the lab. The lab always creates at least
one SPM when the specimen is drawn.

## ORU^R01 — Observation Result

Sent by the lab once an analysis has been validated. Each ORU
corresponds to exactly one `ValidatedTest`; a single ORU may
reference multiple OBX segments if the analysis panel produces
multiple observations.

### Key segments

| Segment | Meaning                                                        |
|---------|----------------------------------------------------------------|
| OBR     | The originating observation request                            |
| OBX     | Observation value (one per numeric/coded result)               |
| NTE     | Notes (interpretation, flags)                                  |

A `ValidatedTest` is emitted only when its result has been
authorised by a laboratory scientist (bioingeniør / lab-medisiner)
and its status has transitioned to `final`. Preliminary results
are not exported.

## Correspondence with external identifiers

- `PID-3` — external patient identifier (typically fødselsnummer
  from Folkeregisteret, OID: urn:oid:2.16.578.1.12.4.1.4.1).
- `ORC-2` — placer order number (id assigned by the ordering
  system, e.g. the S1 rekvisisjon id).
- `ORC-3` — filler order number (id assigned by this laboratory,
  used as the `TestOrder.id`).
- `OBR-3` — filler field number, used for the `ValidatedTest.id`.
