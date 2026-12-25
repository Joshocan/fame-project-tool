# Field note — RequestedTest (S1) vs LaboratoryTest (S2)

Author: Integration engineer
Date: 2026-05-22

## What I'm mapping

The individual analyses named inside a rekvisisjon (on S1) against
the analytical procedures actually run in the lab (on S2).

## Evidence

- `S1_gp/artefacts/api_openapi.yaml` and workflow doc — the S1
  concept of a "requested test" is implicit: the LabRequest carries
  a clinical-context free-text field. In practice the tests are
  enumerated by the receiving lab (see labrequest_decomposition
  note).
- `S2_lab/artefacts/test_catalog.yaml` — the LOINC-coded catalogue
  of analyses the lab can run
- `S2_lab/artefacts/data_dictionary.md` — internal LaboratoryTest
  concept
- `S2_lab/artefacts/api_reference.md` sample payload — each requested
  test on S1 becomes a TestOrder + LaboratoryTest pair on S2

## What I observed

There is a one-to-one relationship between the analyses named on
the S1 request and the LaboratoryTests run on S2, keyed by LOINC
code + the placer order id.

Both sides use LOINC as the code system. No dialect divergence
noted so far.

## What this means for correspondence

Recommend **equivalence** between RequestedTest and LaboratoryTest
conditioned on:
- matching LOINC code, AND
- matching placer order id (i.e. same originating rekvisisjon).

## Edge case

Cancelled rekvisisjoner (see labrequest_decomposition note) yield
RequestedTests on S1 with no matching LaboratoryTest on S2. That's
legitimate — the equivalence holds where the join key resolves,
not universally.
