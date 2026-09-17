# Symbolic checker correction verification

Date: 2026-09-16. This report records the implementation following the independent
Wikidata comparison. Validator semantics are now version 4.

| Audit finding | Implemented behavior | Verification |
| --- | --- | --- |
| Reflexive subclass acceptance | Subclass requires `P279+`; instance remains `P31/P279*`; either is their union. The first edge uses the same fixed hierarchy, local additions, deletion tombstones, and completeness rules. | Empty self-class fails when complete and is unknown when incomplete; self-loops, positive cycles, surviving alternate paths, and reinsertion remain valid. |
| Known literal targets marked unknown | Inverse, symmetric, value-requires, and value-type reject explicit literals/non-entity IRIs using decoder term kinds. Metadata is shared by labeler, evaluator, post-edit states, and possible worlds. | Literal/IRI violations, absent-item uncertainty, opaque blank/special values, vacuity after deletion, and real labeler/evaluator parity. |
| Incorrect constraint scopes | Valid `P4680` combinations containing main-value `Q46466787` are checked on that projection. Qualifier/reference-only definitions stay outside scope. `Q54828448` is rejected as the wrong vocabulary. | All supported main/qualifier/reference combinations and invalid alias controls. |
| Property exceptions invalidate definitions | `P2303` accepts represented `Q` and `P` entities. Exceptions remove checked anchors, preserving the existing competitor-evidence policy. | Non-exempt item remains checkable; excepted property anchor is unknown. |

Production changes are in `constraint_checkers.py`, `class_hierarchy.py`,
`evidence_state.py`, `05_constraint_labeler.py`, and the shared evaluator's state
construction. Legacy opaque IDs without a term decoder remain conservative.
No blank-node token is interpreted as a special snak or datatype.

The independent ordinary-value oracle now has **zero mismatches in 14,000
comparisons**, versus 139 before correction. All 12 in-scope focused probes also
match their expected outcomes. The original results remain in
[constraint_diagnostics.json](constraint_diagnostics.json); the rerun is
[constraint_diagnostics_after_fixes.json](constraint_diagnostics_after_fixes.json).
The PHP checker was inspected, not executed. The oracle implements its ordinary-
value rules within the paper's declared graph projection. The separate duplicate-
statement probe is explicitly outside that projection and is not an outstanding
implementation defect for this task.

The targeted regression command is recorded in
[the technical verification record](../../docs-technical/13_validator_v3_verification.md).
Dataset regeneration, complete-suite checks, candidate architecture/search fixes,
and runtime provenance fixes are recorded in the consolidated implementation
report. The tests here do not establish that retraining has occurred or bound
changes in future model predictions.
