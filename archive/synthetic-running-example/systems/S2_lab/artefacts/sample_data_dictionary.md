# Sykehuslaboratorium Data Dictionary (excerpt)

Glossary of the domain terms used throughout the laboratory system,
its APIs, and its message formats.

## Terms

**External order (ekstern rekvisisjon)** — Any request received from
an outside system to perform lab work. May arrive as an HL7 OML
message or a REST `POST /test-orders` call. A single external order
MAY reference multiple analyses.

**TestOrder** — Internal record representing exactly one analysis to
be performed. If an external order requests three analyses, three
`TestOrder` records are created.

**Specimen (prøve)** — The physical sample (blood, urine, swab)
drawn to run a TestOrder. One Specimen belongs to exactly one
TestOrder. A single physical draw that supplies material for
multiple TestOrders is recorded as one Specimen per TestOrder (the
container is shared in practice but each is tracked separately in
the system).

**TestResult** — A raw measurement produced by an analyser for a
(TestOrder, Specimen) pair. May be preliminary, corrected, or
final. Not exported outside the lab.

**ValidatedTest (svar)** — A TestResult that a qualified laboratory
scientist (bioingeniør) has reviewed and released. Only
`ValidatedTest` records with `status = final` are exported. This is
the concept that external systems see under names like "svar" or
"observasjon".

## Cross-system correspondence quick reference

| External name (S1 / S3)           | Lab internal concept             |
|-----------------------------------|----------------------------------|
| `LabRequest` (S1, rekvisisjon)    | Set of `TestOrder` + `Specimen`  |
| `Observation` (S3)                | `ValidatedTest` (status=final)   |
| `DiagnosticReport` (S3, prøvesvar-rapport) | Aggregate of related `ValidatedTest`s |

## Status values

- `preliminary` — result produced by analyser, not yet reviewed.
- `final` — reviewed and released. Exportable.
- `corrected` — a previously released result was later corrected.
- `entered-in-error` — released in error; must be retracted.
