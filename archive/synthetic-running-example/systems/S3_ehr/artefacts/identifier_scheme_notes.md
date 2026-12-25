# Patient Identifier Scheme — Notes

The hospital sykehusjournal maintains multiple identifiers per
Patient. This document describes how they relate and which one to
use when integrating.

## Identifiers per Patient

| Identifier         | Authority                                | Notes                                            |
|--------------------|------------------------------------------|--------------------------------------------------|
| Fødselsnummer      | national (Folkeregisteret, Skatteetaten) | 11 digits, dobbelt-Mod-11 checksum               |
| D-nummer           | Skatteetaten                             | 11 digits; issued to foreigners staying in Norway |
| Hospital MRN       | this hospital                            | Prefixed `PAS-`; assigned on first contact        |
| Legacy legesenter id | regional (pre-2010)                    | Only present for pre-2010 patients                |

## Which identifier to use when integrating

- **From external systems that also use fødselsnummer** (e.g. the
  fastlegekontor system): match on `fodselsnummer`. Both sides use
  the same authority
  (`urn:oid:2.16.578.1.12.4.1.4.1`), so equivalence can be
  established directly.
- **From external systems that only have a hospital-local id**:
  contact the patient records team for cross-mapping.
- **For D-nummer patients**: cross-matching is currently manual;
  automated matching to fastlege systems is not supported.

## Reconciliation guarantees

Where two systems both use the fødselsnummer identifier scheme, a
Patient record on one side is considered semantically equivalent to
the Patient record on the other side with the matching
fødselsnummer, subject to:

- Both sides must reference the SAME identifier authority
  (`urn:oid:2.16.578.1.12.4.1.4.1`, Folkeregisteret). A local
  identifier of the form "03117440159" without an authority
  declaration MUST NOT be assumed equivalent.
- The dobbelt-Mod-11 checksum must validate on both sides.

## Practical implication for correspondence

The fastlegekontor and the hospital sykehusjournal both use
fødselsnummer as the primary patient identifier under the same
authority (Folkeregisteret). Their `Patient` records for a given
fødselsnummer can therefore be treated as equivalent for the
purposes of interoperability — this is correspondence C3 in the
running example.
