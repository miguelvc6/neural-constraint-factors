# Factor consequence pilot execution

The research contract, supervision design and conditional advancement rules are
in [validator-supervised edit consequences](../docs-conceptual/14_factor_consequence_supervision.md).
This first implementation trains new heads over frozen representations. It does
not change the completed semantic pilots or their parent checkpoints.

## Deployment and ownership

Each VM uses a separate source snapshot and runtime directory at
`~/fidelity-safety-gap-validator-work/.runtime/factor-consequence-20260928/`.
The source begins with Git commit
`e1f78bea3a95fb39bbfe52b0e7820db949f600c4`; added experiment files are recorded
with individual SHA256 hashes before launch. Hardlinks expose the existing
immutable canonical data, and the existing `.venv` supplies dependencies. The
frozen parent models are bound by checkpoint hashes, rather than by mutable
model names alone.

The A30 parent paths reference the verified pre-fine-tuning B0/A1 models. H100
references its identical A1 parent and pulls the B0 checkpoint/configuration via
the existing repository-restricted rsync channel. No private SSH key leaves H100.
The transfer setup is documented in [two-VM execution](16_two_vm_execution.md).

H100 prepares the shared training cache and trains A1 consequence heads. A30
prepares the canonical validation cache and trains B0 consequence heads. H100
initiates both directions of data transfer: it exports the completed training
cache to A30, pulls the completed validation cache, and exports its finished A1
artifacts. Completed exports carry a file-hash manifest transferred after their
contents. A30 verifies these manifests before consuming incoming data or results.
Final checkpoint evaluation is consolidated on A30.

## Cache and training interfaces

`scripts/build_factor_consequence_cache.py` constructs one original-data split
at a time. It accepts explicit parent model directories, a repository root for
data lookup, sample seed and per-family count, candidate budget, GPU batch size
and validator worker count. Canonical training and validation caches occupy
separate directories, `cache_train` and `cache_val`.

The cache binds row identities, ordered candidate slots, fixed constraint
identities, symbolic three-way outcomes, original proposal scores, frozen neural
features and candidate metric events. Chunk receipts and the completion summary
make partial cache creation distinguishable from a complete input. The cache is
an experiment artifact: generated labels never overwrite canonical graph labels.

`scripts/train_factor_consequence_probe.py` fits one architecture/seed against
those caches. The frozen encoders are not optimized. Configuration, trainable
parameter counts, selection metric, seed, checkpoint files, learning history and
raw validation readouts are retained per run. The planned replicas use seeds
42, 43 and 44. A1's old binary post-edit head is a diagnostic reference; its lack
of unknown prediction must remain explicit.

The exact CLI, source hashes, arguments and output paths in each launch plan are
authoritative. Dry-run or file creation alone does not establish a successful
experiment; completion requires verified output receipts.

## Durable execution

`scripts/run_factor_consequence_pilot.py` executes an explicit per-host JSON
plan. It records commands and attempts, writes heartbeat/status files and logs,
checks available disk space, and stops after a failed command or integrity
check. A host lock prevents accidental duplicate queues. Completed jobs may be
skipped on restart only while their recorded output checksums still match.

Queues run inside remote tmux. Laptop shutdown therefore does not stop
extraction, training, direct VM-to-VM transfer or collection. The remote VM and
its storage still need to remain available. Logs contain the experiment output;
the tmux controller itself may be quiet.

## Initial acceptance checks

Before the production sample, run focused unit tests and a real cache/training
smoke with two examples per family. Check graph-prefix/role correspondence,
primary constraint identity, outcome ordering, finite features and predictions,
candidate label blindness, unknown handling, nonempty informative contrasts and
checkpoint/evaluation provenance. Profile a larger training sample before scaling
to the declared cache size. A passing engineering check does not establish an
architectural benefit.

The final comparison is developmental: the parents saw their original full
training split, the validation sample has already been inspected, and the three
seeds replicate only the new heads. Fresh end-to-end training and clean
compositional partitions remain separate gated experiments.

## 28 September action-feature correction

The first production queue was stopped after its completed heads achieved only
chance (0.5) informative candidate contrast accuracy and selected no primary
repairs under the risk-only rule. Inspection of both cached source partitions
found that every candidate in a row had the same all-zero `candidate_edit`
vector. The frozen A1 parent's saved gold-edit embedding and projection weights
had magnitudes below `6e-41`, so their output could not distinguish edits.
This is an invalid input for a consequence-prediction comparison; the old head
results must not be interpreted as evidence about A1 or B0 capacity.

`scripts/recode_factor_consequence_cache.py` derives a *new* cache from each
verified completed source cache. It preserves ordered candidates, labels,
validator events, and row identities, and replaces only `candidate_edit` with
a common frozen representation of the six ordered actions. Each slot uses the
matching row and bias from the A1 parent's trained proposal decoder; a fixed
seeded projection combines the six rows, with six normalized stable ID values
retained to detect identity collapse. A1 and B0 receive these exact same
action features. The new root/split manifests bind the source cache, parent
checkpoint, recoder source and projection. New chunk receipts and completion
summaries bind every derived artifact. The recoder refuses duplicate encoded
vectors for distinct actions and never asks the symbolic validator to relabel.

The replacement queues use `cache_train_v2`, `cache_val_v2`, `results_v2`,
`incoming_h100_results_v2`, `comparison_v2` and `runtime_v2` under the same
study root. The first queue's ledgers, checkpoints and logs are retained as
diagnostic artifacts. This repair leaves the original parent A1 checkpoint
unchanged; the status of its gold-edit auxiliary pathway remains a separate
training-audit finding before any full architecture claim.
