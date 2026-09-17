# Symbolic Evaluation and Prediction Artifacts

For identity generations, the additional contracts and split commands in
[Identity-preserving bounded generation](14_identity_generation.md) apply.
Fidelity uses resolved semantic actions; raw six-slot predictions and grounding
statuses survive persistence. Legacy index-only predictions cannot migrate into
the identity generation.

Validator version 4 uses the same constraint parser, evidence-state builder,
and three-valued evaluator in label generation, candidate training, reranking,
diagnostics, and evaluation. The full semantics and hierarchy construction are
specified in [the validator-v3 guide](12_validator_semantics_revision.md); the
evaluation-population rationale is in
[Validator-v3 evaluation and objective decisions](../docs-conceptual/11_validator_v3_evaluation_and_objective_decisions.md).

## State contract

`src/modules/evidence_state.py` merges aliased role projections, inserts the
focus and explicit auxiliary statements, and applies deletion before addition.
Deleting and re-adding the same statement preserves it. The primary definition
is bound to the focus subject/property, while secondary definitions are bound
to represented occurrences of their own constrained property.

Final symbolic metrics consume the original six prediction slots. Partial slot
groups remain unresolved operations and count as false positives in semantic
fidelity. Ordered event
replay always starts from the pre-edit state, so an unresolved deletion cannot
be applied after a later successful addition. Prediction persistence and replay
retain the same raw slots.

The validator returns `satisfied`, `violated`, or `unknown`. Boolean
`factor_checkable_*` columns are only the storage projection of this result:
`unknown` is not checkable; the other two states are checkable.

The label audit must report zero drift after regeneration:

```bash
uv run python scripts/audit_label_semantics.py \
  --dataset bounded_identity_v2_minocc100 --registry-dataset bounded_identity_v2_minocc100 \
  --labeled-dir data/interim/bounded_identity_v2_minocc100 \
  --output models/paper_diagnostics/bounded_identity_v2_minocc100/label_semantics_audit.json
```

## Schema-v3 outputs

Every evaluation writes under `<run>/evaluations/`:

- `model.json`: operation-level fidelity, symbolic metrics, validator and
  semantic-contract versions, and hierarchy identity;
- `per_constraint.csv`: family metrics with the same provenance columns;
- `historical_strata.csv`: historical fix, non-fix, and uncheckable outcomes;
- `predictions.parquet`: ordered identity, six predicted slots, resolved
  operations, strata, and per-row metric events; and
- `predictions.manifest.json`: schema, producer, row count, dataset, graph,
  validator, hierarchy/parser/cache/effective-policy/objective contracts, and
  SHA-256 identities.

Writes are atomic. If an older artifact exists, it is preserved once with the
suffix `.pre-schema-v3`. Prediction replay recomputes metric events and rejects
a missing manifest, schema versions other than 3, row/order changes, checksum
changes, validator/semantic-contract mismatches, or hierarchy mismatches.

Identity generations also bind the registry actually loaded by each evaluator
to `identity_contract.json:registry_sha256`. Training and evaluation reject a
different registry before symbolic candidate objectives or metrics run, even
when a replacement registry has the same constraint IDs. Prediction manifests
record the actual `runtime_registry` file identity; persistence and replay
require its path and verify its content hash. Identity checkpoint loading also
requires matching recorded runtime registry provenance. Legacy datasets without
an identity contract retain their separate compatibility path.

The requested split is recorded in both manifest split fields and checked on
replay. This applies to trained models, baselines, H2 replay and Candidate--SR
prediction export. Reranker predictions are assembled by the graph's stable
`context_index`, with duplicate, missing and out-of-range indices rejected, so
multiworker arrival order cannot change row association.

Candidate--C and Candidate--DP evaluation include `candidate_coverage` in the
metrics. Candidate--SR writes `reranker_predictions/<split>/candidate_coverage.json`.
These diagnostics measure exact output-slot target inclusion in the candidate
set after label-blind construction, including paired-edit support and action
strata. They do not measure symbolic fix availability; alternative encodings
of the same grounded action may have different exact slot tuples. Coverage is
unavailable when the explicitly diagnostic gold-injection mode is enabled.

```bash
uv run python src/09_eval.py --run-directory models/<run-directory> \
  --predictions models/<run-directory>/evaluations/predictions.parquet \
  --strict-global-metrics --per-constraint-csv
```

`--legacy-predictions-json` is a compatibility path for archived, non-identity
datasets. The current Candidate--SR suite exports and replays authenticated
Parquet directly, separately for each split.

## Baselines and diagnostics

The deterministic/statistical baseline command refits family and definition
majorities on the unchanged training rows and reruns the deterministic
baselines:

```bash
uv run python src/09_eval.py --run-baselines --dataset bounded_identity_v2_minocc100 \
  --registry-dataset bounded_identity_v2_minocc100 --split test_verified \
  --strict-global-metrics --per-constraint-csv
```

H2 and candidate-oracle sidecars apply to Direct--Factor, Candidate--C, and
Candidate--DP. Candidate--C H2 uses `--use-chooser`. Candidate--SR additionally
requires the schema-v3 candidate-membership and deletion-degeneracy audits. The
paper scheduler runs all of these automatically.

The final readiness and acceptance commands are documented in the
[execution plan](00_training_and_evaluation_execution_plan.md).
