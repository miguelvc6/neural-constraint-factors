# Runtime provenance, split and row-order corrections

Implemented after the semantic audit on 2026-09-16. This document closes audit
findings E1 (runtime registry binding), E2 (split provenance), and T3 (reranker
prediction row association). It describes implementation and regression evidence;
the original audit counterexamples remain a historical record of the previous
code.

## Registry and identity binding

`load_dataset_identity_contract` verifies the current semantic-interner file
against the dataset contract. Direct and reranker training compare that contract
with graph provenance. `validate_runtime_registry` fingerprints the actual
registry file and requires equality with `identity_contract.json:registry_sha256`.
The check runs before identity training and before candidate-evaluator
construction, and a registry override fails even when evaluation's optional
strict flag is disabled. An identity evaluator cannot be constructed without an
expected registry fingerprint. Dataset generation supplies its pinned registry
fingerprint before writing the complete generation contract.

Both checkpoint producers record the validated `runtime_registry` identity.
Identity checkpoint loading rejects missing or different recorded registry
fingerprints. Prediction writers and replay require the actual registry path,
recompute its checksum, and record or compare its identity. Consequently a
different registry with the same constraint IDs cannot change candidate
objectives or replay metrics while retaining the old generation's provenance.
Legacy datasets without identity contracts retain their existing compatibility
path.

## Split identity

The evaluation CLI forwards its requested split through trained-model, baseline
and H2 artifact/replay paths. Reranker export also takes an explicit split.
Manifest top-level and dataset split fields must both match replay's requested
split. For identity artifacts named `df_<split>.parquet`, the dataset filename
must agree as well, so an accidental `test` default for a validation artifact
fails before a new artifact is written.

## Prediction association

Reranker inference allocates an output position for every dataset row and writes
each prediction at the graph's stable `context_index`. It rejects out-of-range,
duplicate and missing indices. Sharded multiworker loaders may deliver batches
out of dataset order without changing the identity attached to predictions,
historical targets or symbolic metric events.

## Additional integration

The candidate evaluator now passes the shared term-kind resolver into its
pre-edit evidence state; edit-state construction preserves it. This connects the
validator's known-literal/nonentity behavior to training and evaluation.

Candidate--C, Candidate--DP and policy evaluation record exact target coverage
of the constructed inference candidate sets. Candidate--SR writes the same
diagnostic to `reranker_predictions/<split>/candidate_coverage.json`. Coverage is
observational: targets are read only after candidate construction, without gold
injection or modifying the candidate list. Counts compare output-slot tuples,
not semantic action equivalence or symbolic fix availability. Gold-injected
diagnostic prediction explicitly reports coverage unavailable.

## Validation

The focused suite passed **33 tests**, including:

- A changed inverse-constraint parameter rejected before registry parsing.
- An evaluation registry override rejected with strict mode disabled.
- Actual registry fingerprint recording, mismatched replay rejection, and no
  artifact creation after a registry mismatch.
- Validation-split persistence through the real evaluation writer and replay.
- Reranker persistence for the `test_verified` split with partial raw slots.
- Correct row association for deliberately reordered input and an actual
  two-worker sharded loader with batch size two.
- Existing semantic-contract, identity-pipeline and prediction-artifact tests.

Command:

```bash
TMPDIR=$PWD/data/tmp MPLCONFIGDIR=$PWD/data/tmp/matplotlib PYTHONPATH=src \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest -q \
  tests/test_runtime_identity_and_order.py \
  tests/test_evaluation_artifacts_v2.py \
  tests/test_semantic_contract_provenance.py \
  tests/test_identity_pipeline.py
```

The actual worker test ran with sandbox escalation because PyTorch's local IPC
sockets are denied in the restricted sandbox. Its precheck skips only that
worker case when IPC is unavailable; the deterministic reordered-input case
still runs. Output is saved in [runtime_fixes_pytest.log](runtime_fixes_pytest.log).

No models were trained and no datasets were modified by this correction subtask.
Regeneration and paper-wide verification are reported separately.
