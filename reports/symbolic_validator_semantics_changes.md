# Symbolic validator semantics and pipeline corrections

Implementation date: 2026-09-16. This document records the authorized changes
following the [semantic audit](semantic_audit_2026-09-16/README.md). It separates
changes to symbolic truth conditions from corrections to identity, action
representation, artifact integrity, and the manuscript.

The paper's statement-triple projection is retained. Ranks, statement qualifiers,
statement multiplicity, and special snak kinds are outside this task's bound;
this implementation does not add those features or treat their absence as an
unresolved paper defect. Parsing a constraint's scope and exception parameters
is still necessary to select the constraint's supported main-value projection.

## 1. Changes to symbolic truth conditions

All ten supported families continue to share the same parser and three-valued
evaluator in dataset labeling, historical verification, candidate objectives,
reranking, diagnostics, and final evaluation. Outcomes remain `satisfied`,
`violated`, and `unknown`.

| Change | Previous behavior | Corrected behavior |
| --- | --- | --- |
| Subclass relation | A checked entity equal to an allowed class was accepted with no subclass edge. | Subclass requires `P279+`: at least one actual edge. Instance remains `P31/P279*`; either accepts their union. |
| Known non-entity targets | Literal or non-entity IRI targets could be treated as an entity with missing evidence and become unknown. | Inverse, symmetric, value-requires-statement, and value-type reject a known concrete literal or non-entity IRI as violated. |
| Constraint scope | The parser accepted an identifier from the different property-scope vocabulary and rejected some valid mixed scopes. | `P4680` uses its correct scope vocabulary. A valid combination containing main-value scope is evaluated on its main-value projection. |
| Property-entity exceptions | A `P2303` property identifier could invalidate the entire definition. | Exceptions accept both item and property identifiers and remove the matching checked anchor. |

### Positive-length subclass paths

The subclass branch calls hierarchy traversal with identity acceptance
disabled. This applies equally to subject-type and value-type, including the
subclass branch of the either selector. A self-loop or a longer cycle back to an
allowed class still supplies a positive-length proof. The implementation does
not remove reflexive continuation after a real `P31` edge: an entity with
`P31 Q5` satisfies an instance-of-`Q5` constraint without requiring another edge.

Traversal still combines the immutable 1 July 2018 hierarchy with current local
`P279` statements. Successful deletions suppress matching background edges;
delete-then-add of the same edge restores them. An alternate surviving path
still proves satisfaction. A failed search is violated only when every searched
direct adjacency is complete; an incomplete frontier remains unknown.

Example: a represented `Q5` with a complete empty subclass map and a subclass
constraint allowing `Q5` is now violated. It is unknown if that adjacency is
incomplete. The same entity with an actual `Q5 P279 Q5` edge is satisfied.

This follows the first-edge requirement in the inspected Wikidata checker,
including the [historical 2018 helper](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e3b85d2b95ecbc87a450bc040bf1de4c36571b67/src/ConstraintCheck/Helper/TypeCheckerHelper.php)
and the [pinned reference helper](https://github.com/wikimedia/mediawiki-extensions-WikibaseQualityConstraints/blob/e58668f5d76db19681c1f38e6a2f6d818da35faa/src/ConstraintCheck/Helper/TypeCheckerHelper.php).

### Concrete target kinds and missing evidence

The lossless semantic decoder now supplies a term-kind resolver to the evidence
state. Its metadata survives ordinary edits and possible-world replay. A known
literal cannot own the Wikidata statement required by inverse, symmetric,
value-requires-statement, or value-type; it therefore violates the corresponding
occurrence test. By contrast, an item lacking a represented outgoing map still
has unknown support. Opaque blank-node labels and special-value spellings are
not assigned invented datatype semantics. Legacy opaque integer states without
a decoder remain conservative.

Removing the last triggering statement can still satisfy a valid non-exempt
primary definition. The new datatype rule does not turn an absent trigger into
a violation.

### Scope and exception parsing

The `P4680` scope identifiers are main values `Q46466787`, qualifiers
`Q46466783`, and references `Q46466805`. Valid combinations containing main
values are accepted for that projection. Qualifier/reference-only definitions
remain outside the represented scope and return unknown. Invalid identifiers
invalidate the definition. `Q54828448`, from the separate `P5314` vocabulary, is
no longer accepted as a `P4680` alias.

`P2303` accepts a represented `Q` or `P` entity. Exceptions are applied to checked
anchors before vacuous primary satisfaction. For distinct-values, an exempt
subject's statements remain competing-owner evidence when checking another,
non-exempt subject. That existing evidence policy is preserved.

Implementation: [constraint checkers](../src/modules/constraint_checkers.py),
[hierarchy traversal](../src/modules/class_hierarchy.py),
[evidence construction and edits](../src/modules/evidence_state.py),
[labeler](../src/05_constraint_labeler.py), and
[shared evaluator](../src/modules/reranker_eval.py).

## 2. Correct identity across the source record

Repeated blank-node labels in a correction record previously received one scope
in role/edit fields and separate scopes in entity-description fields. Facts
about the same exported node could therefore become facts about different
semantic entities. This was an identity error, independent of whether the
exported value has any special Wikidata meaning.

All occurrences now use the same `source_key` scope within that record. Different
source records still keep their blank nodes separate. Repeated labels agree
across focus/witness roles, descriptions, and historical edit operands; distinct
labels do not merge. Equality remains independent of the neural UNK feature.

The generation procedure authenticates the original compressed TSV inputs,
reparses blank-bearing records from those sources, and preserves unaffected
semantic records losslessly. It does not attempt to recover the original blank
label by heuristically stripping an old canonical scope suffix. New source
manifests bind the source bytes, parser bytes, and corrected chunk bytes.

Implementation: [source parser](../src/modules/semantic_identity.py) and
[generation driver](../scripts/build_identity_dataset.py). The original audit's
identity counterexamples and counts remain historical evidence; final corrected
cohort totals belong to the generation reports.

## 3. Rebuild the verified population and freeze V1 once

Correcting either evidence identity or a validator can change which historical
edits are verified. The pipeline therefore no longer imports the old verified
membership or output vocabulary as new truth. It:

1. Reconstructs corrected parent semantic records and builds the lossless
   interner against the existing fixed input-feature vocabulary.
2. Re-evaluates every parent's primary definition before and after the raw
   historical edit, independently of decoder expressibility.
3. Fits V1 once from the corrected **verified training** population. A target
   uses its lowest-index true role alias first; otherwise a concrete constant
   must already have an eligible non-UNK ID in the fixed input vocabulary.
4. Freezes that output domain. Validation/test targets never enlarge it, and
   whole-edit expressibility filtering does not trigger repeated refitting.
5. Re-labels the final rows, selects core and broader held-out strata, and
   rebuilds both passive and factorized graph artifacts with the new contracts.

The no-copy decoder policy, fixed threshold-100 input features, six output
slots, and split assignments are preserved. A newly corrected verified
population can legitimately change V1 membership without introducing held-out
target leakage. Unknown input features remain usable neural features, not
executable output entities.

Core train, validation, and test acceptance now scans **every row**. It requires
an independently recomputed checkable primary violation before the historical
edit, a checkable primary satisfaction afterward, full edit applicability,
complete operations, six legal V1 slots, and grounding exactly equal to the raw
historical edit. Cached eligibility flags and stored labels must agree with
those recomputed checks. Broader verified held-out strata retain unexpressible
targets as a separate evaluation population.

Implementation: [V1 fitting](../src/modules/identity_vocabulary.py),
[full-population acceptance](../src/modules/identity_acceptance.py), and
[dataset verification](../scripts/verify_identity_dataset.py). This acceptance
establishes historical-action representability, not that a trained model will
predict or propose that action.

## 4. Ordered neural action representations and paired candidates

Candidate-C previously averaged the same embedding table over its six slots.
Reversing subject/object or exchanging addition with deletion could therefore
produce identical representations despite different symbolic outcomes. It now
concatenates the six embeddings in slot order, then appends the graph context
for scoring. Individual and packed scoring use the same representation.

The post-gold auxiliary branch had the same ambiguity. It now concatenates the
six slot embeddings and projects them to the factor hidden dimension. The
branch remains training-only and is bypassed during inference. Candidate-SR
already used ordered concatenation and retains its scorer.

Candidate-C, Candidate-DP, and Candidate-SR share a bounded generator containing
add-only, delete-only, and paired add/delete requests in training and inference.
Proposal and heuristic triples alternate within each atomic pool. Complete
additions and deletions are paired by a bounded best-first search ranked by
their six-slot proposal score. The three action pools alternate, with unused
capacity redistributed, under the existing total cap of 80. Duplicate output
tuples and invalid slot IDs are excluded. A small allowed-ID set no longer
falls back to searching the full vocabulary. Partial requests remain available
in the atomic pools and retain the existing symbolic uncertainty handling.

Gold never influences the generated pools or pair ranking. Supervised training
may insert one missing target, replacing the final generated candidate if the
cap is full. Inference keeps gold insertion disabled. Complete add-only,
delete-only, and paired targets are structurally reachable under ideal proposal
logits; the regression suite proves this without target access in generation.
That capacity result is separate from actual proposal recall.

`CandidateCoverage` records exact historical output-tuple inclusion only after
label-blind construction, with candidate counts by action kind and target-action
strata. Candidate-C/DP include it in evaluation metrics; Candidate-SR writes
`reranker_predictions/<split>/candidate_coverage.json`. Negative target IDs are
counted as unexpressible and excluded from the expressible exact-target
denominator. This diagnostic measures canonical tuple membership, not a
symbolic repair oracle or equivalent alternative role/constant encodings.

Implementation details and budget policy are in
[candidate actions and scoring](../docs-technical/15_candidate_action_semantics.md).
No candidate loss formula or coefficient changes are introduced by these fixes.

## 5. Runtime provenance and prediction integrity

Training, reranking, and evaluation now hash the registry actually opened and
compare it with the dataset identity contract. They also verify the actual
semantic interner against that contract and require agreement with graph
provenance. Replacing registry parameters while retaining the same constraint
IDs is rejected rather than silently changing objectives or metrics.
Checkpoint provenance and prediction manifests carry the actual runtime
registry identity; prediction persistence and replay verify it again.

The requested split is explicitly propagated to prediction persistence and
replay. Both manifest split fields must agree with the request, and identity
dataset filenames must match it. Validation predictions can no longer be
silently labeled as test predictions.

Reranker inference writes each prediction into its stable `context_index`
position. Out-of-range, duplicate, or missing indices fail explicitly. Worker
delivery order can no longer attach a prediction to a different dataset row.
Raw six-slot requests remain the inputs to symbolic replay, including partial
operations.

Implementation: [provenance gates](../src/modules/semantics_provenance.py),
[prediction artifacts](../src/modules/evaluation_artifacts.py), and the
[training](../src/07_train.py), [reranking](../src/08_train_reranker.py), and
[evaluation](../src/09_eval.py) entry points. Candidate-oracle and deletion
diagnostics use the same runtime registry and split contracts.

## 6. Table 1 and unchanged bounded rules

The [earlier Table 1](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/c5d2544558aa10fdc962915f5b4839c7ef310a47/latex_paper/main.tex)
was updated to describe the implemented contract. Appendix A of the
[current manuscript](../paper_latex/appendix.tex) describes the bounded validator
rules. Several earlier corrections documented behavior already implemented:

- Primary checks bind to the focus subject and **all current values** of its
  constrained property, including replacements and values remaining after the
  original focal statement is deleted.
- Distinct-values compares all represented current owners. A recorded witness
  is not required, and a deleted witness no longer supplies evidence.
- Inverse uses one mandatory `P2306`; typing uses one mandatory `P2309` enum.
  Neither has the manuscript's previous fallback interpretation.
- Represented-map completeness can establish negative facts even when a
  required predicate is absent from the observed local predicate set. Edit
  applicability has a separate local predicate scope.
- Typing traverses fixed background plus local hierarchy evidence. Complete
  empty typing evidence is violated; missing scope or an incomplete frontier
  remains unknown.
- Definition validity and exemptions precede vacuity. Existing selected
  secondary definitions aggregate across eligible local anchors, with unknown
  for no remaining eligible anchor.
- Relevant unresolved edits retain delete-before-add replay order. Partial
  relevant requests remain conservative. Primary-fix denominators stay fixed
  to pre-edit violations, and unknown post-states do not count as fixes.

The auxiliary-head and candidate-methods descriptions now also describe ordered
slot representations and paired search. The manuscript explicitly marks the
existing empirical results as predating these corrections and requiring new
experiments. Numerical results have not been relabeled as corrected results.

## 7. Versions, verification, and artifact status

| Contract | Before | After |
| --- | ---: | ---: |
| Validator semantics | 3 | 4 |
| Identity representation | 1 | 2 |
| Neural action encoding | unversioned averaged inputs | 2 |
| Candidate action space | unversioned single-operation search | 2 |

The effective hierarchy policy remains 1, output grounding remains 1, candidate
objective remains 2, and prediction/evaluation schema remains 3. The hierarchy
artifact/parser/cache schemas remain 2. These unchanged identifiers do not make
old artifacts compatible with the new combined contract. Validator-dependent
labels, graph artifacts, vocabularies, checkpoints and predictions must carry
matching identities; changing a version number on an old artifact is not a
conversion.

The [checker correction verification](semantic_audit_2026-09-16/constraint_fix_verification.md)
records **zero mismatches in 14,000 independent ordinary-value comparisons** and
passing in-scope focused probes. The PHP reference was inspected, not executed.
The finite oracle is scoped to the paper's graph projection and is not a claim
about arbitrary Wikibase statements.

The [implementation test log](semantic_fixes_2026-09-16/pytest_final.log) records
**305 passed, seven skipped** at the implementation verification point. Focused
tests cover source-record identity, subclass paths and tombstones, target kinds,
scope combinations, property exceptions, production labeler/evaluator parity,
candidate capacity/scoring, registry substitution, split replay, worker order,
and population-acceptance logic. LaTeX environment, brace, math-delimiter and
label checks passed. No LaTeX engine is installed, so PDF rendering was not
verified.

Row regeneration and exhaustive core acceptance are complete. All
**1,220,939 / 1,220,939** core rows pass all eleven acceptance checks, with zero
failures: **854,576 train / 183,149 validation / 183,214 test**. The
[full-data test run](semantic_fixes_2026-09-16/acceptance.log) passed all **20 tests**,
including the three complete production scans. The
[row reconciliation](identity_dataset_statistics.json) also passed over every
parent and selected source row. The
[acceptance results](identity_acceptance_tests.json) bind the actual final artifacts.

Full graph regeneration and persisted verification also passed: **2,504,090**
stored graphs in **2,450** shards and all **14** ordered views. The
[actual configured-model smoke](semantic_fixes_2026-09-16/model_config_smoke.md)
passed against final graphs and output masks, including target-independent
inference on an unexpressible validation row. The
[generation summary](identity_generation_summary.md),
[decision-record acceptance study](bounded_validator_identity_and_dataset_decisions.md#14-approved-implementation-amendment-and-exhaustive-acceptance-study),
and [execution log](implementation_and_validation_log.md) contain the completed
counts and bound evidence. No corrected model training or empirical model
evaluation was performed. Fresh experiments are required before making claims
about changes in the paper's measured trade-offs; the generated canonical
configurations do not establish parameter matching.

### Completed secondary-label comparison

The [full comparison](semantic_fixes_2026-09-16/secondary_label_impact.json)
joins stored v1/v2 labels by source identity and decoded constraint identity on
the training core and broader verified validation/test cohorts. Each generation's
core and unexpressible streams are merged before joining, so a row moving between
those strata remains a common row. This is an authenticated comparison of stored
labels, without additional symbolic reevaluation.

| Cohort | Common rows | Rows with changed secondary labels | Changed pre labels | Changed post labels |
| --- | ---: | ---: | ---: | ---: |
| Training core | 854,410 | 2,716 | 2,717 | 2,714 |
| Verified validation | 198,675 | 588 | 588 | 587 |
| Verified test | 198,724 | 582 | 582 | 582 |
| Total | 1,251,809 | 3,886 | 3,887 | 3,883 |

There are **63,383,019 matched secondary checks per state**. Changed labels
constitute **0.00613%** of those checks; **0.3104%** of common rows have at least
one change. All changes are typing checks: value-type contributes 3,884 pre and
3,880 post changes, and subject-type contributes three in each state. The
transitions are satisfied-to-violated (3,779 pre / 3,777 post),
satisfied-to-unknown (35 / 33), and unknown-to-violated (73 / 73).

No secondary definition was added or removed on a common row. Separately, the
selected cohorts gained 236 rows and lost four. Two common held-out rows became
V1-expressible, one in validation and one in test; this stratum movement is not
counted as a newly selected row.

The primary-only exposure count therefore understates changes to auxiliary
supervision: **2,716 retained training rows (0.3179%)** have corrected secondary
labels. The measured aggregate change is small and concentrated in typing, but
the old auxiliary labels cannot be reused. These are effects of the combined
representation and validator correction, not a causal attribution to individual
fixes or an estimate of their effect on trained-model results.

## Execution and diagnostic follow-up (2026-09-17)

The [training-readiness follow-up](training_readiness_2026-09-17.md) updates the
scheduler and final gates to consume the corrected identity generation. These
changes preserve validator version 4, identity representation 2, V1 and the
completed dataset acceptance results.

Readiness now recomputes fidelity by grounding output references, so role and
constant aliases receive the same credit, partial requests count as false
positives, and unexpressible historical edits remain false negatives when
unmatched. Candidate-SR membership reconstruction now loads the lossless encoder
and authenticates the prediction split, row order, registry and graph artifacts.
The deletion-degeneracy audit now expresses Delete-Focus using decoder role
references instead of passing semantic IDs as output classes. The final gate
requires that diagnostic to reproduce the separately evaluated Delete-Focus
baseline. These were integration/reporting inconsistencies; the corrected core
rows and their historical pre/post outcomes did not need regeneration.
