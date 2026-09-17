# Paper Table 1 versus the implemented validator contract

**Status after authorized implementation, 2026-09-16:** Table 1 and its shared
definitions have been rewritten to describe the corrected v4 contract; the
candidate and auxiliary-head descriptions were updated as well. See the
[semantic and pipeline changes](../symbolic_validator_semantics_changes.md).
The comparison, source line numbers, and separating examples below refer to
the audited historical revision and are preserved as the before-fix evidence.
Existing empirical results remain historical and require new experiments.

Audited source: `59144beac342ec41e1729087e9552b5aa3968967`. Table 1 is `latex_paper/main.tex:207-575`, label `tab:validator-semantics`; its operative definitions are at lines 183-205. This comparison reads the LaTeX source, not an independently rendered PDF.

**Table 1 does not describe the current generated datasets or evaluator.** Six family rows have substantial anchor or typing-rule differences; four retain their basic satisfaction formula but omit material definition-validity, evidence, or exemption rules. The major differences are already intentional decisions in `reports/bounded_validator_identity_and_dataset_decisions.md:95-127`, rather than evidence that production code should revert to the table. The paper should be brought forward to the selected contract after the separate validator findings are resolved.

## Shared definitions that disagree

1. **Inverse parameters.** Paper line 201 constructs `Inv` from `P1696` and defaults to the constrained property. The parser constructs inverse properties from `P2306` and requires exactly one explicit value (`src/modules/constraint_checkers.py:264-266`, `307-308`, `316-323`). There is no inverse-family default. Symmetric remains a separate family that uses the constrained property (`569-570`). This is an actual semantic difference, not a missing implementation detail.

2. **Relation selector.** Paper line 202 describes `P2309` as a relation set with a default containing P31 and P279. The parser accepts exactly one enum item denoting instance, subclass or either, maps that selector to the corresponding relations, and rejects a missing selector for typing (`constraint_checkers.py:20-24`, `281-305`, `324-330`). A missing selector with otherwise matching direct type information therefore gives paper satisfaction versus code unknown.

3. **Evidence outside the local graph.** Paper line 183 and table lines 525 and 573 explicitly deny traversal of a transitive background hierarchy. Production uses the fixed 1 July 2018 hierarchy (`src/modules/class_hierarchy.py:20`, `80-156`; loaded in `src/modules/reranker_eval.py:399`, `422-426`). Traversal combines background edges, local P279 statements and deletion tombstones, and permits transitive paths. The decision record explicitly declares this symbolic background at lines 95-97, 116 and 127. It is not a live query to current Wikidata and is not necessarily part of the neural input.

4. **Closed-world absence and predicate closure.** Paper line 191 requires an entity–property pair's predicate to belong to the local predicate closure. Current `EvidenceState.property_complete` considers every property complete for a represented subject under the chosen closed-world mode (`constraint_checkers.py:128-133`); family evaluation discards the passed predicate set (`465`, `858`). Therefore a required property absent everywhere in the observed local facts can be definitely missing. This is expressly compatible with the chosen represented-map policy in decision-record line 99, but does not match the paper's `dec_G` definition.

5. **Empty typing evidence.** Paper line 193, lines 505-506 and 553-554 make nonempty typing evidence a checkability prerequisite. With an instance selector, a represented complete entity lacking P31 is violated in code, not unknown (`constraint_checkers.py:414-425`). Unknown is retained for missing represented scope or incomplete evidence. This distinction changes both labels and denominators.

6. **Blanket gating versus three-valued evaluation.** The table caption (line 208) says its satisfaction formula is evaluated only after its entire checkability conjunction holds. Current code can decide from sufficient positive/negative evidence: a required statement satisfies before absence completeness is needed (`375-386`), a present conflicting value violates directly (`512-521`), a present inverse/symmetric edge satisfies directly (`569-576`), and a complete removal of a non-exempt trigger can satisfy without support-property evidence (`495-511`, `535-543`). Complete unresolved operations are evaluated in ordered possible worlds and need not force unknown if all relevant worlds agree (`898-932`), unlike the blanket language at paper line 193. Partial relevant operations still conservatively return unknown. Some of these distinctions arise principally in incompleteness or unresolved-edit cases, while the predicate-closure/vacuity disagreement also occurs under the deployed closed-world policy.

7. **Definitions and exemptions before vacuity.** Table 1 does not express P2303 exemption handling, separator/scope restrictions, singular parameter requirements, or all-or-nothing mandatory parameter resolution. Production checks invalid definitions and exempt primary anchors before declaring vacuous satisfaction (`constraint_checkers.py:225-288`, `316-335`, `860-869`). The paper's generic rule of including only values that can be mapped (line 205) can also imply silently dropping an unavailable mandatory value, which the parser deliberately rejects (`251-260`, `267-273`). These are material omissions: identical triples can have different outcomes depending on this metadata.

## Family-by-family comparison

“Basic formula agrees” below is restricted to a valid, supported, non-exempt definition with clean complete evidence. It does not certify the paper's shared checkability rules.

| Family | Paper source | Current implementation | Comparison |
| --- | --- | --- | --- |
| Conflicts-with | `main.tex:230-266` | `constraint_checkers.py:495-521` | **Basic conflict/value-restriction formula agrees; checkability differs.** Code requires exactly one P2306 property; paper allows a nonempty plural set. Code recognizes complete absence of all constrained values before requiring conflict-support evidence. Paper's conjunction still requires `dec_G(s,p)` for every conflicting property. |
| Distinct-values | `main.tex:269-294` | `constraint_checkers.py:535-559` | **Major mismatch.** Paper compares the original base statement with a single recorded witness. Code checks all current constrained values of the focus subject against every represented owner. Paper's printed satisfaction formula does not even test whether the recorded witness remains in G after deletion; code does. Locally bounded uniqueness is still a valid stated limitation, but the printed witness algorithm is not the implemented algorithm. |
| Inverse | `main.tex:297-332`; parameter definition `201` | `constraint_checkers.py:264-266`, `307`, `322-323`, `535-543`, `561-576` | **Major mismatch.** Parameter source/default differs; paper is focal-statement anchored, whereas code checks every current value of the focus subject's property. Removing the original focal statement is insufficient if another current value lacks its inverse. |
| Symmetric | `main.tex:335-355` | `constraint_checkers.py:535-543`, `561-576` | **Major anchor mismatch.** The reverse-edge formula agrees for one occurrence, but paper checks only the original focal occurrence. Code aggregates all current constrained values of the focus subject. |
| Item-requires-statement | `main.tex:358-399` | `constraint_checkers.py:375-386`, `495-511`, `522-524` | **Basic subject-level requirement formula agrees; parameter and evidence rules differ.** Code uses one P2306, optional P2305 restrictions, and complete represented-map absence; paper permits a plural required-property set and imposes its narrower predicate-closure gate. |
| Value-requires-statement | `main.tex:402-446` | `constraint_checkers.py:535-543`, `561-568` | **Major anchor mismatch.** The paper expressly inspects only recorded base value o_i (line 446). Code checks the required statement for each current value of the focus subject's property. It also requires exactly one P2306 rather than an arbitrary nonempty property set. |
| One-of | `main.tex:449-463` | `constraint_checkers.py:331-332`, `535-565` | **Basic set-membership formula agrees.** Code aggregates membership tests over all current constrained values, equivalent to the printed subset test in clean states. Shared definition-validity, exemption and unresolved-edit rules remain absent from the table. |
| Single-value | `main.tex:466-479` | `constraint_checkers.py:333-334`, `495-529` | **Basic subject cardinality formula agrees.** Both count distinct represented values, at most one. Code rejects unsupported separator-dependent definitions and honors exemptions/uncertain edits; table omits these conditions. Neither this set representation nor the table establishes full qualifier/rank/statement-multiplicity semantics. |
| Subject type | `main.tex:482-525`; definitions `183`, `193`, `202` | `constraint_checkers.py:389-452`, `495-532`; `class_hierarchy.py:80-156` | **Major typing mismatch.** Subject anchor agrees, but selector parsing, transitive background/local paths, zero-length subclass membership and complete-empty evidence behavior differ. Paper's direct intersection is not the implemented class-membership test. |
| Value-type | `main.tex:528-573`; definitions `183`, `193`, `202` | `constraint_checkers.py:389-452`, `535-578`; `class_hierarchy.py:80-156` | **Major anchor and typing mismatch.** Paper keeps the original value o_i even when it is no longer a current value; code checks each current constrained value. It also uses the same selector/transitive hierarchy/closed-world typing rules as subject type. |

Current aggregation is three-valued: any definite violated occurrence dominates, all satisfied occurrences give satisfied, otherwise unknown (`constraint_checkers.py:352-360`). For primary evaluation, current occurrences are restricted to the focus subject (`535-537`). Secondary evaluation aggregates over all local non-exempt anchors; no remaining eligible secondary anchor yields unknown (`495-499`, `544-546`). Table 1 shows only the focal/subject primary forms and does not adequately specify this secondary policy. The selected decision record explicitly retains whole-subject/property primary binding and existing secondary aggregation (`105-109`), and rejects a focal-only redesign (`366`).

## Independently reproduced differences

[The small comparison script](evaluation_table1_counterexamples.py) implements the selected printed formulas directly and compares their outcomes with the current checker. It does not use production helpers to derive the expected paper answers. It completed with exit status 0 and **13/13 separating examples** reproduced the expected disagreement:

- P1696 inverse parameter versus mandatory P2306.
- Missing P2309 relation default versus invalid definition.
- Remaining-value checks after focal deletion for inverse, symmetric, value-requires, value-type and distinct-values.
- A deleted distinctness witness that still matches stored witness metadata.
- Transitive background and purely local typing paths versus direct matching.
- Empty complete typing evidence.
- An absent required predicate outside the observed predicate closure.
- Conflict vacuity despite an absent support predicate.

Results: [evaluation_table1_counterexamples.json](evaluation_table1_counterexamples.json).

Run from the repository root:

```bash
TMPDIR="$PWD/reports/semantic_audit_2026-09-16/evaluation_fixtures" \
PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/evaluation_table1_counterexamples.py
```

These examples establish paper/implementation inconsistency, not an independent certificate that every implemented rule matches Wikidata. The audit's separate constraint findings address that question. No manuscript or production code was edited, and no recommendation is made to restore the stale Table 1 behavior.
