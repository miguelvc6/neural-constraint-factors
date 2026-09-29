# B0 and A1 training stability investigation

The September 17 campaign was stopped on user request on September 18. Its
completed B0/A1 checkpoints and original logs remain in the original checkout.
Changes and controlled retraining use branch `codex/a1-b0-training-stability`
in `.runtime/stability-worktree` on each VM. The original campaign must not be
resumed with changed code or a rewritten manifest.

When a worktree shares its VM's existing virtual environment through a `.venv`
symlink, prefix commands with `PYTHONPATH=src` from the worktree root. The
environment's editable package can otherwise import modules from the original
checkout. For example, `PYTHONPATH=src .venv/bin/python scripts/prepare_training_stability.py --help`
uses the worktree sources. Confirm the imported path with
`PYTHONPATH=src .venv/bin/python -c 'import modules.data_encoders as d; print(d.__file__)'`
before running scripts or tests. Each VM continues to use its own environment.

## Evidence and scope

The corrected training parquet contains 854,576 rows, matching the sum of
per-family training counts in both completed B0/A1 histories. It starts with
85,432 consecutive `conflictWith` rows followed by 246,846 consecutive `distinct`
rows, and its final 5,321 rows are `valueType`. These are individual contiguous
blocks, not full family totals: the corresponding totals across the whole
training split are 106,965, 308,880, and 52,481. Families recur later in the
stream, and some families, especially `inverse` and `symmetric`, are interleaved.
The original iterable loader repeats this same source order each epoch.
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
Recovery fingerprints include the loader implementation (`data_encoders.py`)
and configuration implementation (`config.py`); changes to either reject resume
even if the saved JSON configuration is unchanged.

`model_config.normalization` accepts `batch` (legacy default) or `layer`.
Layer normalization is an experimental comparison inside GIN/GINE message MLPs,
not an established improvement. BatchNorm retains its previous checkpoint keys.
Normalization is part of the strict initialization and recovery contracts.

`training_config.optimizer` now accepts `adam` (the unchanged legacy default)
or `adamw`. The historical full A1 parent used Adam with coupled weight decay;
its gold-edit embedding and projection weights are almost zero, and two
pressure-role hidden paths have nearly vanished. A small real-graph gradient
audit found nonzero gradients through these paths at fresh initialization but
zero gold-edit-path gradients in the saved parent. A scalar zero-task-gradient
simulation shows coupled Adam decay can reach the same tiny scale over a
comparable number of steps. This is a plausible collapse mechanism, not proof
of the parent checkpoint's training trajectory. New controlled comparisons
must set the optimizer explicitly in every arm and match B0/A1 optimizer,
learning rate, weight decay, schedule, graph sample and seed. The optimizer
choice is serialized in the training configuration and recovery contract;
do not resume an Adam run as AdamW.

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

## Persistent diagnostic queues

After preparing the study and graphs, run `scripts/run_training_stability.py`
inside a detached tmux session on each VM, from the stability worktree root.
The runner stays in the foreground and trains only the explicitly named arms,
in their supplied order, with one child trainer at a time. Example assignments:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_training_stability.py --host a30 \
  --arms B0_shuffled_bn A1_ordered_bn
PYTHONPATH=src .venv/bin/python scripts/run_training_stability.py --host h100 \
  --arms A1_shuffled_bn A1_shuffled_ln
```

Each command belongs on its named VM. The default plan is
`.runtime/stability-20260918/study_plan.json`. The runner verifies the prepared
config hashes and sample-manifest hash, requires committed tracked sources, and
refuses existing run artifacts, host ledgers or log files. It never resumes
implicitly. The child environment sets `PYTHONPATH=src`, two OMP/MKL threads and
unbuffered output. A host lock remains inherited by its child if the runner dies.

The per-host `<host>.json` ledger records the source commit, initial config
hashes, process IDs, commands, log paths, timestamps and status. It updates every
15 seconds while training and immediately after child exit. Logs are exclusive
new files in `logs/<host>/`. A nonzero exit, changed source or invalid completion
artifacts stops the queue. Completion requires a successful exit and matching
checkpoint/config/history checksums from the trainer's completion marker.
These ledgers and results remain diagnostic artifacts; they do not update the
stopped full campaign or its manifest.

## Validation

Run the complete repository tests, including stream coverage and PyG context
alignment, legacy normalization checkpoint compatibility, actual A1 grouped
executor normalization behavior, and FP32 loss/gradient checks. Run actual CLI
stop/resume parity on a shuffled sample before a long training run. GPU tuning
must additionally verify finite losses/gradients, memory usage and complete
row counts. Successful execution alone does not establish training quality.

## Canonical factor-index fast path

The factor selector can return mask-derived indices directly when stored factor
indices equal them, factor graph IDs are nonnegative and nondecreasing, and
integer graph pointers are within the node range. Under those conditions each
legacy per-graph permutation is the identity. Noncanonical inputs retain the
original algorithm, including graph regrouping and reordered-index handling.
This avoids repeated device-to-host scalar/list reads in each pressure layer;
it does not cache topology across batches or alter embedding reductions.

The selector tests compare indices, gradients, complete grouped A1 forward and
backward passes, model state and RNG state against the frozen legacy algorithm.
On one authentic mixed-family H100 batch with 255 graphs, 257,923 nodes and
13,566 factors, median validation-guard time fell from 1.736 to 0.145 seconds;
one selector call fell from 0.335 to 0.000981 seconds. The measurement alternated
implementations while an independent pilot shared the GPU. These are component
timings, not a measured end-to-end training speedup.

A deterministic BF16 CUDA companion used the original full A1 checkpoint and
32 authentic graphs (47,407 nodes, 2,409 factors). Legacy and optimized passes
had bit-identical outputs, losses, gradients, buffers, predictions and CPU/CUDA
RNG states. Default CUDA execution showed numerical variation even between two
legacy passes; that observation is retained separately rather than weakening
the equivalence criterion. Checkpoint, input and source hashes were unchanged.

## Batch integrity validation cost

The integrity-check optimization adopted in `a1d2f00` validates static factor labels and
type ranges on the incoming CPU batch, before either ordinary transfer or CUDA
prefetch. It reconstructs graphs once using PyG's actual collation increments;
it never treats a batched `primary_factor_index` as a local factor index.
The resulting graph IDs and primary-logit offsets remain paired with that batch
outside PyG storage. Dynamic validation compares every output graph ID and checks
every primary logit's finiteness in one batched predicate. Failures fall back to
the original per-graph diagnostics. The prepared path additionally rejects
truncated/trailing graph-index vectors, which escaped the legacy loop through
empty slices or ignored trailing entries. Label validation remains conditional
on its existing flag; type-range validation remains independently enabled.
The model, losses, dataset order and non-primary finiteness checks are unchanged.

`scripts/benchmark_factor_validation.py` exposes a guard-only comparison using
the retained legacy helpers. In an isolated checkout with the patch and the same
environment, supply an authentic CPU batch from the corrected graphs:

```python
# Start Python with PYTHONPATH=src:scripts and OMP_NUM_THREADS=2 MKL_NUM_THREADS=2.
from pathlib import Path
from torch_geometric.loader import DataLoader
from modules.training_utils import load_graph_dataset
from benchmark_factor_validation import benchmark_factor_validation

graphs = load_graph_dataset(Path("PATH_TO_PREPARED_GRAPH_FILE"))
batch = next(iter(DataLoader(graphs, batch_size=256, num_workers=0)))
# Use the actual model config's num_factor_types, not max(types) from one batch.
result = benchmark_factor_validation(batch, num_factor_types=NUM_FACTOR_TYPES)
print(result)
```

This measures CPU preparation and GPU dynamic checks against all three legacy
GPU-side guards on the same batch; it excludes graph loading and the common
batch transfer. It runs no model and writes no artifacts. Alternating timings
include CUDA synchronization and both medians and raw samples. Concurrent GPU
work can affect results, so this is not an end-to-end training speedup claim.
Run `tests/test_factor_batch_validation.py` for malformed-label equivalence,
graph mapping, primary offsets, custom PyG increments and prefetch association.
The CUDA-specific test is skipped when CUDA is unavailable. Adoption followed
449 passing tests, deterministic CUDA forward/backward equivalence on authentic
A1 graphs, and actual shuffled CLI recovery checks matching selected and last
weights and training history. These checks establish implementation equivalence,
not improved statistical generalization or an end-to-end throughput guarantee.

## Fresh full-data B0/A1 campaign

Keep the three workspaces distinct. The original diagnostic worktree at
`.runtime/stability-worktree` used `3843632` and is stopped. The active diagnostic
worktree is `.runtime/stability-runtime-check` at `a1d2f00`. The planned full-data
worktree is `.runtime/stability-full-worktree` on both VMs. Do not edit a running
worktree's sources, configurations or frozen manifest.

`scripts/prepare_stable_models.py` prepares full-data runs only after the A1
normalization choice has been selected from pilot validation evidence. The
required `--a1-normalization` accepts `batch` or `layer`; it has no default.
This script creates fresh configurations in
`models/stability_full_b0__bounded_identity_v2_minocc100__node_id` and
`models/stability_full_a1__bounded_identity_v2_minocc100__node_id`, plus
`.runtime/stability-full/plan.json`. It preserves the canonical configurations
and refuses any existing destination, including an empty run directory.

The requested full-data comparison gives both models the same backbone settings:
`num_layers=4`, hidden width 400, head width 400, input node embeddings 128,
role embeddings 16, and dropout 0.17. Four configured layers mean three GNN
message-passing layers in this implementation. Dropout 0.17 follows the healthy
A1 pilot recipe; it has not yet established improved B0 performance.

The new B0 run is a **baseline with the same backbone settings**, replacing the old reproduction
settings (two configured layers, width/head 128, dropout 0.50) for this requested
comparison. Its generated `comparison_protocol` metadata identifies
`user_requested_matched_backbone` and records the baseline role, the source
configuration, and every changed backbone field. The frozen campaign
plan records the common backbone and both model roles. The original reproduction
and completed pilot configurations/results remain available unchanged; results
from `stability_full_b0` must not be described as that original reproduction.
The preparer rejects a mismatch in either model before writing new artifacts.

B0 retains its passive graph representation and edit-only loss; A1 retains its
factorized graph, grouped factor executors, pressure messages and auxiliary
factor losses. Equal backbone settings therefore do not imply equal total
parameter counts. Frozen vocabularies, identity and label semantics are preserved.
Defaults are seed 42, batch size 256, LR
`1e-4`, at most 30 epochs, early-stopping patience 8, scheduler patience 2,
shuffle buffer 8192, zero workers, full validation and a saved last checkpoint.
No pilot weights or recovery state initialize these runs. There is no
`integration_sample` metadata or sampled dataset variant in the new configs.
The preparation gate verifies all canonical input bytes and passed audits,
unsampled manifest/row-report scope, graph order and full cohort counts, and
both the interim and processed vocabularies. Existing graph build contracts
stay immutable; training-loader changes do not rewrite historical build hashes.

Prepare the new worktree and its environment before using these commands. The
same-host environment may be shared through a `.venv` symlink. Always use
`PYTHONPATH=src` so the editable installation imports this worktree's source;
the campaign runner also records and enforces it in its child environment.
Input files must remain inside the worktree for the campaign's path and checksum
checks: use verified copies or hard links to immutable canonical inputs, rather
than symlinking the data directory outside it. H100's `.runtime/ssh` and
`.runtime/tools` may point to its original same-host directories; reuse that
restricted transfer configuration without copying private keys between hosts.

From the future full-data worktree on A30, with `A1_NORMALIZATION` explicitly
set to the selected `batch` or `layer` choice:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_stable_models.py \
  --a1-normalization "$A1_NORMALIZATION"
PYTHONPATH=src .venv/bin/python scripts/two_vm_campaign.py prepare \
  --plan .runtime/stability-full/plan.json \
  --campaign .runtime/campaigns/stability-full
```

Freeze only after the execution source is committed and identical on both VMs.
Copy the exact generated configs, plan and frozen `manifest.json` from A30 to
the same relative locations in H100's full-data worktree. Never prepare a second
manifest on H100. Preparation does not launch training. Review each host's queue
with `dry-run --plan .runtime/stability-full/plan.json --host a30` or `h100`.

When the full runs are authorized, run the appropriate queue inside a detached
tmux session on its own VM, from that full-data worktree:

```bash
PYTHONPATH=src .venv/bin/python scripts/two_vm_campaign.py run \
  --campaign .runtime/campaigns/stability-full --host a30
# On H100, use the same command with --host h100.
```

The eight jobs reuse the canonical campaign templates: B0 on A30, A1 on H100,
strict core and verified test evaluations for both, A1 H2 diagnostics, and A30
collection. They include the selected, last and recovery checkpoints plus logs
and evaluations. No other paper systems or aggregate paper-readiness gate are
implied by this two-model plan.

The optional plan field `remote_repository_subdir` is set to
`.runtime/stability-full-worktree`. H100 therefore publishes status and its
verified bundle under that subdirectory of A30's original restricted rsync
repository, where the full-data worker expects `incoming/`. The default empty
prefix retains the original campaign destination. Absolute paths, traversal,
shell metacharacters and option-like components are rejected before rsync.
