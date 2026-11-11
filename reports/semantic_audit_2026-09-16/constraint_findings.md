# Independent comparison with Wikidata constraint semantics

Audit date: 2026-09-16. The original audit did not change production code or
datasets. The subsequent authorized implementation fixes findings 1–4 below;
see [the correction verification](constraint_fix_verification.md). The original
findings and measurements are retained as the before-fix record. Statement
multiplicity, ranks, qualifiers, and snak kinds remain outside the paper's bound.

This comparison inspected all ten reference checkers at WikibaseQualityConstraints commit
[`e58668f5d76db19681c1f38e6a2f6d818da35faa`](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/tree/e58668f5d76db19681c1f38e6a2f6d818da35faa),
dated 2026-09-02, plus their parameter, relation, count, and context helpers.
Downloaded source files and SHA-256 identities are in
[constraint_reference/sources.json](constraint_reference/sources.json).
This is the reference revision already named by repository documentation, not a claim about which revision was deployed in July 2018.
For the main typing finding, the audit also retrieved
[`e3b85d2b95ecbc87a450bc040bf1de4c36571b67`](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/tree/e3b85d2b95ecbc87a450bc040bf1de4c36571b67),
dated 2018-06-30; its source identity is recorded in
[constraint_reference/commit_2018.json](constraint_reference/commit_2018.json).

The independent [diagnostic](constraint_diagnostics.py) ran 14,000 deterministic
small-graph comparisons covering all ten families and all three selectors for
each typing family. It preserves the project's whole-subject primary aggregation,
represented-node closed-world assumption, and ordinary concrete-value projection.
There were 139 mismatches, all explained by the reflexive subclass issue below.
Focused probes additionally cover subject-type reflexivity, literal values,
constraint scopes, entity exceptions, and duplicate-statement projection.
[Results](constraint_diagnostics.json) include the actual and expected outcomes.
The PHP checker was inspected, not executed; the independent Python oracle is a
translation of its ordinary-value rules, not a substitute for a full Wikibase deployment.
These finite comparisons are not an error-rate estimate for the dataset.

## Confirmed semantic differences

### 1. Subclass checks accept a zero-edge path

**Reproduction:** Define a subject-type or value-type constraint with class `Q3`
and relation `subclass of` or `instance or subclass of`. Check `Q3`, with its local
outgoing map complete and no `P31`/`P279` edges. The current validator returns
`satisfied`; the reference requires an actual first relation edge and returns
`violated`. A checked value equal to an allowed class is insufficient by itself.

Repository [constraint_checkers.py:401](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/59144beac342ec41e1729087e9552b5aa3968967/src/modules/constraint_checkers.py#L401)
immediately accepts `entity in allowed`, then starts reflexive hierarchy traversal
from that entity. Reference
[TypeCheckerHelper.php:166](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Helper/TypeCheckerHelper.php#L166)
first iterates actual `P31`/`P279` statements; it compares their objects with the
allowed classes and then follows further `P279` edges.
The [2018 helper](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e3b85d2b95ecbc87a450bc040bf1de4c36571b67/src/ConstraintCheck/Helper/TypeCheckerHelper.php)
also requires an actual first relation statement. This difference therefore
cannot be dismissed as merely a post-2018 change to subclass reflexivity.

The corresponding relations are `P31/P279*` for instance, `P279+` for subclass,
and their union for either. `ClassHierarchy.reachable` should remain reflexive for
the continuation after the first edge. A compatible bounded implementation should
start the subclass branch with effective direct `P279` parents (local and fixed
background, respecting deletion tombstones), then call the existing reachability
routine on those parents. Lack of a proof is unknown if relevant adjacency is
incomplete. Cycles with a genuine nonempty path back to the class remain valid.

This affects primary eligibility, historical verification, secondary labels,
candidate objectives, and final outcomes because the checker is shared.
The technical contract explicitly documents `P279*`, so this is a retained
contract mismatch with Wikidata, rather than a new discrepancy between stages.
Correcting it requires a semantic-version change and regenerated dependent
artifacts.

The [full-parent exposure scan](dataset_exposure_scan.json) found three primary
rows whose pre-state or historical edit exposes equality with an allowed class.
The [production-path replay](constraint_corpus_replay.json), changing only the
initial subclass step inside the audit process, produced:

| Source index / retained split | Current pre → post | Strict subclass pre → post |
| --- | --- | --- |
| 1,383,171 / validation | unknown → satisfied | unknown → violated |
| 1,455,412 / training | unknown → unknown | violated → unknown |
| 1,499,856 / training | satisfied → satisfied | satisfied → satisfied |

All three current outcomes were independently checked against the generated
parent ledger. All three remain outside the verified-fix/core cohort under either
rule, so this particular primary difference changes **zero measured cohort
memberships**. One pre-state and one historical post-state outcome change.
This does not bound effects on secondary constraints across all core rows or on
future model predictions; those outcomes were not exhaustively replayed here.

### 2. Known literal targets lose a definite datatype violation

**Reproduction:** A represented `Q1` has `P100 "literal"`, with no outgoing map
for the literal. For inverse, symmetric, value-requires-statement, and instance
value-type constraints, the current validator returns `unknown`.

Wikidata's checker can reject this without any missing external facts: the target
is a known concrete non-entity value. Each of
[InverseChecker.php:100](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Checker/InverseChecker.php#L100),
[SymmetricChecker.php:89](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Checker/SymmetricChecker.php#L89),
[TargetRequiredClaimChecker.php:96](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Checker/TargetRequiredClaimChecker.php#L96),
and [ValueTypeChecker.php:105](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Checker/ValueTypeChecker.php#L105)
explicitly returns violation for non-`EntityIdValue` concrete values before
looking up the target entity.

Repository [constraint_checkers.py:561](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/59144beac342ec41e1729087e9552b5aa3968967/src/modules/constraint_checkers.py#L561)
dispatches directly to relation/evidence checking. `EvidenceState` contains opaque
IDs but no term-kind lookup. The identity encoder retains term kinds, so the
information exists upstream but is unavailable at this decision point.

This is distinct from an item ID whose outgoing facts are absent: that case should
remain unknown under the agreed bounded evidence policy. It is also distinct from
unknown-value/no-value snaks, which must not be inferred from a blank-node label.
The difference changes coverage, unknown-versus-known-violation reporting, and
eligibility when such a value is historical; model predictions can encounter it
even if historical primary examples do not. The full-parent scan found **zero
literal/IRI focal targets** for these four families. That check covers the focal
value, not every secondary occurrence or possible prediction. These four minimal fixtures reproduce unknown instead of a
definite violation, not false satisfaction.

### 3. Constraint-scope parsing rejects a valid main-value scope combination

`P4680` allows any combination of main value `Q46466787`, qualifier `Q46466783`,
and reference `Q46466805`. A constraint applying to main values and qualifiers is
still checkable on a represented main value. The parser instead invalidates the
whole definition whenever any scope is outside its two-item main-value whitelist
([constraint_checkers.py:240](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/59144beac342ec41e1729087e9552b5aa3968967/src/modules/constraint_checkers.py#L240)).
The fixture uses `single` (whose reference checker supports all three contexts),
avoiding families that do not support qualifier contexts.

The whitelist also accepts `Q54828448`, which belongs to the different `P5314`
property-scope vocabulary, as a valid `P4680` main-value identifier.
The source comment describes a historical alias, but zero definitions among the
ten supported families contain `P4680`; there is no consumed supported definition
demonstrating that alias. The registry does contain 1,456 definitions with `P4680`
in unsupported families, as recorded by the
[registry exposure scan](registry_exposure_scan.json).
See the [official portal, revision 2492345978](https://www.wikidata.org/w/index.php?title=Help:Property_constraints_portal&oldid=2492345978#Constraint_parameters)
and reference
[ConstraintParameterParser.php:752](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Helper/ConstraintParameterParser.php#L752).

The scan found zero current exposure among the ten supported families. This is a
compatibility bug for future supported definitions, not evidence that present
generated labels changed.

### 4. Property-entity exceptions invalidate definitions

A `single` definition with `P2303=P999` currently becomes invalid because
[constraint_checkers.py:277](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/59144beac342ec41e1729087e9552b5aa3968967/src/modules/constraint_checkers.py#L277) calls
the Q-only item parser. Reference
[ConstraintParameterParser.php:589](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Helper/ConstraintParameterParser.php#L589)
accepts any entity ID as an exception. On ordinary `Q1`, the exception is unrelated
and the definition should still be checked; on `P999`, it exempts that anchor.
The repository instead makes every anchor unknown. The official help still speaks
primarily in terms of items, so this finding is precise reference-implementation
compatibility rather than an assertion that the help promises property exceptions.

The [raw-registry scan](registry_exposure_scan.json) found **zero P-valued P2303
parameters across all 23,989 definitions**, so no current definition exposure was
demonstrated. The same generic reference parser accepts entity IDs for `P2308`, while the help
specifies item classes; this audit does not promote that broader behavior to a
required change.

## Declared abstraction differences that prevent full Wikidata equivalence

The following are explicitly acknowledged by the decision record and must not be
presented as newly introduced code defects. They nevertheless limit the requested
claim of identical Wikidata semantics with only a locality restriction.

- **Single-value counts unique triple values, not statements.** Two different
  normal-rank statements with identical main values and no separator still count
  twice in Wikidata. The local state stores a set, so they count once and return
  satisfied. The diagnostic demonstrates this information loss. Reference
  [SingleValueChecker.php:70](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Checker/SingleValueChecker.php#L70)
  counts the snak list from `MainSnakContext`; `ValueCountCheckerHelper` does no
  value deduplication. The supporting Wikibase `StatementList.getMainSnaks` also
  retains one snak per statement. Statement IDs/multiplicity are absent from the
  current semantic records, so current artifacts cannot resolve that distinction.
- **Rank semantics differ by family.** The reference ignores deprecated anchors;
  single/conflict checks use non-deprecated supporting statements; type traversal
  uses best-rank statements. Requires/inverse helpers inspect their supplied
  statement lists without universally imposing that same rank filter. A single
  rank-free RDF set cannot reconstruct all these rules. The fixed hierarchy's
  truthy/best-rank policy is appropriate background for typing, but does not supply
  missing statement ranks throughout the local evidence.
  The inspected June 2018 typing helper used unfiltered relation statements,
  whereas the September 2026 helper uses best-rank statements; neither reference
  establishes exact per-correction historical checker behavior from rank-free
  local triples.
- **Separator definitions become unknown.** This is conservative because qualifiers
  are absent, but reduces supported Wikidata semantics. It is deliberately retained.
- **Special snak identity is missing.** The PHP relation/type checkers treat true
  unknown/no-value snaks separately; parameter `P2305` supports these snaks too.
  The decision deliberately rejects unsupported parameter snaks, and raw blank
  labels must not be treated as reliable snak kinds. No new population error claim
  is made merely from blank-node syntax.
- **Bounded-local uniqueness and whole-subject aggregation are deliberate.**
  Distinct-values only searches represented owners. Primary occurrence families
  aggregate all the focus subject's values, rather than one statement context.
  The audit oracle explicitly preserves these adopted rules.

## Family coverage within the ordinary-value projection

| Family | Reference rule checked | Result in independent graph comparisons |
| --- | --- | --- |
| conflictWith | Exactly one P2306, optional P2305 disjunction, same subject | 1,000/1,000 agree |
| itemRequiresStatement | Exactly one P2306; property existence or allowed value | 1,000/1,000 agree |
| valueRequiresStatement | Same requirement on each target | 1,000/1,000 agree for entity targets; literal guard differs |
| inverse | Exactly one P2306 and reverse entity statement | 1,000/1,000 agree for entity targets; literal guard differs |
| symmetric | Reverse statement with same property | 1,000/1,000 agree for entity targets; literal guard differs |
| oneOf | Membership in P2305 item set | 1,000/1,000 agree |
| single | At most one ordinary distinct value in graph projection | 1,000/1,000 agree; statement multiplicity remains missing |
| type | Actual P31 or P279 first edge then subclass closure | 3,000/3,000 random cases agree; four focused type/value-type probes expose class-self bug |
| valueType | Same typing condition on all targets | Instance 1,000/1,000; subclass 64 and either 75 mismatches, all reflexivity |
| distinct | No other represented subject has same value | 1,000/1,000 agree |

Parameter singularity, optional P2305 disjunction, multiple allowed classes, and
the exemption-as-anchor interpretation match the inspected ordinary-value rules.
An exempt competitor still supplies evidence for a non-exempt distinct-values
anchor: the reference delegator applies exceptions to the checked entity before
the distinct checker searches other entities. This audit found no reason to undo
that earlier correction.

Run the diagnostic from the repository root:

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/constraint_diagnostics.py
```
