# Evaluation Protocol

The corrected comparison uses one regenerated validator-v4 bounded generation. All
factor-derived labels, factorized graph wiring, factor-dependent checkpoints,
predictions, and metrics share the same fixed semantics and 1 July 2018 class
hierarchy. Stored graph tensors are training metadata; evaluation reconstructs
symbolic states and metric events from benchmark rows.

## Comparison scope

The learned comparison contains Direct--Passive GNN, Direct--Factor GNN,
Candidate--C, Candidate--DP, and Candidate--SR, plus four symbolic/statistical
baselines. Training uses the entire verified, completely expressible core
training split without further sampling. The current configuration template
uses seed 42; the corrected empirical study and uncertainty reporting remain
to be run. Only validator-dependent losses are masked for `unknown` instances.
Every comparison, including the passive model, requires retraining because
the corrected identity representation changes input topology.

The authoritative cohort and decoder decisions are in the
[bounded-validation decision record](../reports/bounded_validator_identity_and_dataset_decisions.md).
The [semantic changes report](../reports/symbolic_validator_semantics_changes.md)
records the subsequent corrections and their scope.

## Symbolic evidence

One state definition is shared by labeling, training objectives, reranking,
diagnostics, and evaluation:

- role projections resolving to the same entity are merged;
- the focus and explicit auxiliary statements are represented;
- deletion precedes addition;
- delete-and-reinsert preserves the statement;
- primary definitions bind to the focus subject/property; and
- secondary definitions bind to every represented occurrence of their
  constrained property.

Constraint results are three-valued. Incomplete local evidence, unavailable
historical hierarchy revisions, malformed definitions, unsupported scopes,
and unrepresentable mandatory parameters produce `unknown`, not an assumed
Boolean. Type traversal uses the immutable fixed historical hierarchy with the
current state's local P279 additions and deletion tombstones; live Wikidata is
never a fallback.

## Metrics

Every aggregate reports a value, numerator, and denominator.

- Primary-Fix Rate measures eligible primary violations that become satisfied.
- Local Satisfaction pools satisfied post-edit constraints over post-edit
  checkable constraints.
- Change in Local Satisfaction measures signed change on constraints checkable
  both before and after the edit.
- Secondary Improvement and Regression Rates pool secondary transitions on
  common support.
- Disruption counts complete predicted additions and deletions.
- Base-deletion Rate measures whether the reconstructed focus statement is
  lost.
- Deletes-base-action Rate measures whether the predicted deletion explicitly
  names it.
- Evidence-Preserving Primary Fix requires both a primary fix and retained base
  evidence.
- Vacuous Improvement records positive common-support change accompanied by
  base deletion.

Historical fidelity is reported on the complete core test split and on the
broader verified held-out population, with expressible and unexpressible strata
shown separately. Core membership requires a checkable primary violation before
the historical edit, satisfaction afterward, and complete-edit expressibility.
The broader verified population retains historically unexpressible rows.
Predicted unknown outcomes remain in the fixed primary-repair denominator;
predictions are never removed according to whether they succeed.

Report results by constraint family and historical action, with base-preservation
analyses. Complete-edit representability is a property of the decoder language;
it does not establish learned accuracy or candidate proposal recall.
