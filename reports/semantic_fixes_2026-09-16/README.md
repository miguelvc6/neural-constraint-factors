# Validator-v4 / identity-v2 implementation evidence

This directory records the corrected `bounded_identity_v2_minocc100` generation.
The [semantic changes](../symbolic_validator_semantics_changes.md) describe the
implementation; the [decision record](../bounded_validator_identity_and_dataset_decisions.md)
defines core acceptance and broader held-out evaluation. Final population and
graph accounting is published in the [generation summary](../identity_generation_summary.md).

## Verification evidence

- [Ordinary regression suite](pytest_final.log): 305 passed, seven skipped.
  Three skipped full-population tests are run separately against the final data;
  three need CUDA, and one needs multiprocessing IPC unavailable in the sandbox.
- [Full-population acceptance](../identity_acceptance_tests.json): all **1,220,939**
  core train/validation/test rows pass all eleven checks, with zero failures.
  [Test execution](acceptance.log): **20 passed**, including all three population scans.
- [Final builder authentication tests](builder_integrity_final.log): nine passed.
- [40-row end-to-end correctness pilot](correctness_pilot.json): raw trace checks,
  shared symbolic evaluation, both graph representations, batching, and prediction
  persistence/replay. These are synthetic replay inputs, not learned predictions.
- [1,024-row resource pilot](resource_pilot.json): completed final-population
  sampling, both graph representations, evaluation and prediction replay.
- [Vocabulary delta study](vocabulary_delta.md): one added training-supported
  constant, with one verified complete-edit coverage gain per split.
- [Checker correction verification](../semantic_audit_2026-09-16/constraint_fix_verification.md):
  focused reference-derived probes and 14,000 independent ordinary-value cases.
- [Runtime correction verification](../semantic_audit_2026-09-16/runtime_fixes.md):
  registry identity, prediction split metadata, and worker row order.

[Complete source reconciliation](../identity_dataset_statistics.json) passed all
1,910,794 parent entries and 1,252,045 selected rows. The
[secondary-label comparison](secondary_label_impact.json) found changed labels on
3,886 common rows, including 2,716 training rows. The
[configuration checks](config_generation.json) passed for all five final configs,
and the [actual configured-model smoke](model_config_smoke.md) passed legal masks,
batch parity, ordered scoring, and target-independent inference on an actual
unexpressible validation graph. [Persisted graph verification](../identity_graph_verification.json) also passed:
all 2,450 shards, 2,504,090 stored graphs, and 14 ordered views. Full core acceptance above was measured over every instance;
it is not inferred from fixtures. No optimizer run or corrected empirical model result is part of these
implementation checks.

## Historical baseline

The [v1 baseline](v1_baseline/identity_generation_summary.md) and its accompanying
JSON reports preserve the previous cohort and artifact measurements. They are
comparison evidence and must not be presented as corrected v2 verification.

## Execution logs and diagnostics

Logs use the stage names: `sources_retry`, `intern`, `primary`, `prepare`, `label`,
`materialize`, `runtime_inputs`, `rows`, `acceptance`, `resource_pilot`, `graphs`,
and `graph_verification`. The initial failed `sources.log` is retained; the
[execution record](../implementation_and_validation_log.md) explains the restored
raw archive and authenticated restart.

`compare_secondary_labels.py` compares persisted labels across generations after
joining by stable source keys and decoded constraint identities. Its accompanying
three control tests exercise stratum movement, changed integer IDs, definition
selection changes, and ordering errors. `model_config_smoke.py` exercises the
actual generated configurations and graph loaders without updating parameters.
