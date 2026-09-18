# B0 and A1 training stability investigation

The September 17 campaign was stopped on user request on September 18. Its
completed B0/A1 checkpoints and original logs remain in the original checkout.
Changes and controlled retraining use branch `codex/a1-b0-training-stability`
in `.runtime/stability-worktree` on each VM. The original campaign must not be
resumed with changed code or a rewritten manifest.

## Evidence and scope

The corrected training parquet starts with 85,432 consecutive `conflictWith`
rows followed by 246,846 consecutive `distinct` rows. Its last 5,321 rows are
`valueType`. The existing iterable loader preserves those blocks each epoch.
Online training accuracy uses evolving weights and training-mode normalization;
validation uses the final epoch weights. They therefore do not isolate a
train/validation distribution gap. Fixed-checkpoint evaluation of representative
training and validation samples is needed to distinguish forgetting from
generalization and normalization problems.

Diagnostics are separate from scientific test results. Hyperparameter and
normalization choices must use training/validation only. Original test results
document the old checkpoint's behavior; they are not a tuning objective.
Canonical labels, row populations, graph contents, vocabulary, symbolic
validator and satisfaction definitions are unchanged.

## Opt-in training changes

`training_config.stream_shuffle_buffer_size` defaults to zero for compatibility.
New stability runs use 8192. Each epoch permutes the shard order with a local
seed/epoch RNG, then mixes graphs in a buffer spanning shard boundaries. Every
row is emitted exactly once with its original `context_index`; validation order
is unchanged. This is bounded shuffling, not an exact uniform permutation of
all rows. Memory is bounded by the buffer plus one loaded shard. Shuffled
streams require `num_workers=0`. Epoch-boundary resume derives the same order
directly from the restored epoch rather than consuming earlier epochs' RNG.

`model_config.normalization` accepts `batch` (legacy default) or `layer`.
Layer normalization is an experimental comparison inside GIN/GINE message MLPs,
not an established improvement. BatchNorm retains its previous checkpoint keys.
Normalization is part of the strict initialization and recovery contracts.

AMP forwards remain enabled, but edit cross-entropy and factor BCE explicitly
compute in FP32. Edit, auxiliary factor and combined losses are recorded
separately. `training_progress.json` stores readable history after each saved
epoch; it does not mark training complete. Selected scientific checkpoints and
epoch recovery checkpoints remain separate.

## Controlled tuning sample

`scripts/prepare_training_stability.py` creates a separate, seeded sample from
the corrected training and validation populations, retaining the full frozen
vocabulary and graph architecture. Its default sizes are 32,768 training and
8,192 validation rows. Sample manifests bind parent artifacts and selected
original identities. No test metrics are used for selecting settings.

The initial comparisons are A1 ordered BatchNorm, A1 shuffled BatchNorm, A1
shuffled LayerNorm, and B0 shuffled BatchNorm. These are freshly initialized
runs with the same seed, architecture, batch size and base learning rate within
each model. Their longer development schedule gives validation several epochs
to respond to LR reductions. A partial run is not a replacement for final
training on all corrected training examples and full validation.

Final selection requires full-data training, authenticated checkpoints,
stable inference on fixed train/validation examples, and strict corrected
evaluations on both core and broader verified test cohorts. Report family
metrics and exact populations alongside aggregates. Changes to the paper's
training protocol must be documented with the resulting runs.

## Validation

Run the complete repository tests, including stream coverage and PyG context
alignment, legacy normalization checkpoint compatibility, actual A1 grouped
executor normalization behavior, and FP32 loss/gradient checks. Run actual CLI
stop/resume parity on a shuffled sample before a long training run. GPU tuning
must additionally verify finite losses/gradients, memory usage and complete
row counts. Successful execution alone does not establish training quality.
