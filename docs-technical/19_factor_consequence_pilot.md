# Factor consequence pilot execution

The research contract, supervision design and conditional advancement rules are
in [validator-supervised edit consequences](../docs-conceptual/14_factor_consequence_supervision.md).
The current research interpretation is in the
[joint pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md).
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

## Warm-start joint-supervision feasibility pilot

`scripts/train_joint_consequence_pilot.py` is a new, separate development
trainer. It uses the checksum-verified v2 train/validation candidate caches,
the completed seed-42 consequence heads and their train-only normalization
statistics, and the original full B0/A1 parent checkpoints. It reruns matching
graph shards so live encoder features, rather than frozen cached features, enter
the consequence head. The same label-blind SHA-rank subset of source identities
is selected within each family for both arms. A1 recomputes typed factor states;
B0 pools live base-node embeddings on the same factor scopes and receives the
same candidate and constraint metadata. Both models receive every cached
three-class candidate/constraint target and the same historical imitation
anchor. No validation/test outcome enters an input feature or candidate pool.

The initial curriculum has consequence-only epochs followed by joint
consequence and historical-edit cross-entropy. The pilot uses AdamW for both
models and a separate learning rate for the warm-started backbone and head.
Because the original parents used 256-graph batches, the substantive pilot
freezes BatchNorm running statistics during per-graph fine-tuning while keeping
affine weights trainable. This is a development optimization diagnostic, not a
replacement for a fresh, fully trained, equally supervised architecture
comparison. It retains original source, cache, graph-shard, checkpoint and
head hashes, selected row hashes, gradients, curves, validation rows and
checkpoint receipts in an output directory that must not preexist.

Two 20-train/20-validation-row engineering smokes ran one update epoch with
BatchNorm in training mode. Both completed and had nonzero gradient through
their encoders. The A1 first factor-executor gradient norm was about 2,994,
and validation macro-family NLL worsened from 0.131 to 2.765. B0's NLL moved
from 0.181 to 0.201. These tiny, inspected samples are not model-comparison
estimates; their purpose is to catch training instability before scaling.
The frozen A1 feature normalizer has 33 factor-state dimensions with standard
deviation at most `1e-4`, which can amplify encoder gradients. A matched
frozen-BatchNorm smoke isolated running-statistic drift: B0 NLL improved from
0.181 to 0.160 on the 20-row validation sample, while A1 still worsened from
0.131 to 2.507 and its initial factor-executor gradient norm was about 3,482.
These figures identify an optimization issue in this warm-start setup; they are
not a final architecture comparison. The next smoke applies one symmetric,
train-statistics-only rule to both models: zero normalized channels whose
frozen training standard deviation is at most `1e-4`. Only 33 A1 factor-state
channels meet that threshold; B0's live graph and scope features do not. This
diagnoses whether effectively constant frozen channels caused the extreme
gradient. Such masking limits the current warm-start representation and would
not be part of a clean fresh-training claim without separate validation.

The masked 20-row smoke completed on both hosts. With frozen BatchNorm, A1's
first factor-executor gradient norm fell from about 3,482 to 33, and its
macro-family NLL moved from 0.1314 before training to 0.1256 after one epoch.
B0's NLL moved from 0.1813 to 0.1603 with the same rule (which masked no B0
live graph or scope channels). On this tiny sample, A1's known-outcome
candidate contrast accuracy still fell from 0.962 to 0.923; that is a reason
to evaluate the larger matched run, not evidence of a stable gain. The next
development pilot uses 100 train and 32 validation rows per family, one
consequence-only epoch followed by one joint epoch, on the two VMs. It remains
warm-started and cannot confirm the architecture or repair the fixed-pool
checkability limitation.

The joint trainer's optional `--pressure-mode off` uses the same loaded A1
parent and frozen consequence head, then disables only A1's explicit
factor-to-role pressure messages during the new pilot. This is an adaptation
diagnostic: the parent and head were originally trained with pressure enabled,
so an off-mode accuracy gap alone conflates message removal with an initial
representation shift. Compare its initial validation, gradient audit and
two-epoch trajectory with the matched pressure-on run.
The H100 20-training/20-validation-row pressure-off smoke completed with the
frozen-BatchNorm and low-variance mask settings. Its initial and one-epoch
macro-family NLL were 0.1352 and 0.1277; all three pressure-role gradient
norms were zero, while the factor-executor gradient norm was 20.6. This verifies
that the intended message path was disabled and the remaining factor pathway
still trained. The earlier pressure-on 20-row smoke used a different first-epoch
imitation schedule, so its learning curve is not a matched treatment comparison.
After this gate, H100 launched the matched 100-train/32-validation-rows-per-family,
two-epoch pressure-off arm in tmux session `joint-a1-pressureoff-100-v1` at
`joint_v1/a1-pressureoff-100x32-seed91427-v1`. It uses the original A1 pilot
arguments except for `--pressure-mode off` and the output path. Its frozen
trainer source is `train_joint_consequence_pilot_v5.py`, SHA256
`9f72ac0c03dc990a0a20539f03dee9f821039aefb768e2bdfe221ae473f193cc`.
The full pressure-off run completed and selected epoch 2 by macro-family
consequence NLL, as did the original pressure-on arm. The H100-native,
checksum-verified paired analysis is
`joint_v1/pressure-comparison-100x32-seed91427-v1`. It checks common parent,
head, cached data, graph receipts, selected identities and all optimization
arguments other than the pressure switch. On 320 selected validation rows,
both arms repaired 268/320 (83.75%); the paired pressure-on minus off repair
interval was [-1.56,+1.56] percentage points. Pressure-on had 78/14,381
checkability losses versus pressure-off's 82/14,381, with a paired interval
spanning zero. Known-outcome contrast was 0.9456 on versus 0.9431 off;
pressure-off had slightly lower macro-family NLL (0.08074 versus 0.08153).
The outcome is an adaptation diagnostic from a pressure-on parent, not an
architecture mechanism result.
The completed pressure-off run was exported from H100 through the restricted
VM-to-VM rsync channel with a nine-file hash bundle. A30 verified the bundle,
the imported checkpoint, and the matching parent, head, cache, identities and
optimization settings; its receipt is
`joint_v1/collection-a1-pressureoff-100x32-seed91427-v1.json`. The H100-native
pressure comparison was likewise transferred with a separate two-file bundle
and verified on A30 at
`joint_v1/collection-pressure-comparison-100x32-seed91427-v1.json`.

`scripts/replay_a1_pressure_pilot.py` replays both best A1 checkpoints on the
same H100 device, explicitly restoring the pressure switch after loading each
checkpoint because that Python attribute is absent from the state dict. It
first checks that the 320 checkpoint-selection row choices reproduce their
registered best-run outputs, then evaluates the 960 complementary validation
rows and estimates paired family-stratified intervals. The H100 tmux run is
`joint-pressure-remainder960-v1`, writing to
`joint_v1/pressure-remainder-replay-960-seed91427-v1`. Its frozen source hash
is `e23248779d61839f72f227e7e6709f893c1d18f82e0001f9871eeae78a89ad1c`.

## Matched 1,000-row joint pilot and result collection

The larger development pilot launched on 29 September with the identical
trainer source hash `d8581d2c77dbd301d382980b0cebc46c8048874e11c403f6c0f3c4cce7fa8991`
on both hosts. H100 owns `joint_v1/a1-100x32-seed91427` in tmux session
`joint-a1-pilot100-v1`; A30 owns `joint_v1/b0-100x32-seed91427` in
`joint-b0-pilot100-v1`. Each uses 100 training and 32 validation source
identities per family, seed 91427, two epochs, graph batch size 4, frozen
BatchNorm running statistics, a train-statistics-only mask at standard
deviation `1e-4`, backbone/head learning rates `1e-5`/`1e-4`, AdamW weight
decay `1e-4`, and historical imitation weight 0.1 in epoch 2 only. The
models share selected identities, candidates, symbolic targets and the loss
schedule; their warm-start parent and consequence-head weights remain
architecture-specific.

`scripts/collect_joint_consequence_pilot.py` runs in separate durable tmux
sessions, `joint-a1-collector-v1` on H100 and `joint-a1-verify-v1` on A30.
Once A1 completes, the collector verifies its completion hashes, copies its
outer log into the run directory, and transfers the run through the
repository-restricted H100-to-A30 rsync channel. It sends the file-hash
bundle manifest last. A30 waits for that manifest and local B0 completion,
verifies both run receipts, checks every imported file hash, and confirms
the selected identities, cache provenance, trainer source and common
optimization settings match. The two frozen consequence heads have
different train-only normalizers by design; both hashes are recorded, but
they are not required to equal one another. The A30 collection receipt is
`joint_v1/collection-a1-100x32-seed91427.json`. Completion of collection
does not establish a model gain: compare the raw paired validation rows and
replay both best checkpoints on one device before interpreting the result.
`scripts/evaluate_joint_consequence_pilot.py` performs that replay on A30
after the collection receipt is complete. It reloads the same selected
canonical graphs and cache, verifies checkpoint and parent hashes, evaluates
both models on the same A30 in fp32, and saves per-model aggregate metrics,
raw validation rows, graph receipts and output hashes in a new directory.
`scripts/compare_joint_consequence_pilot.py` then checks paired row identity,
extracts the two common-device metrics and learning curves, and estimates
exploratory paired intervals by resampling source rows within each constraint
family. Checkability loss and secondary regression use summed event
denominators, rather than an unweighted average of row percentages. The
comparison records its input hashes and explicitly remains developmental.

The first A30 replay attempt stopped before evaluation because A30 had the
imported A1 joint checkpoint but not the seed-42 frozen A1 head used to
construct it. That failed output remains in `joint_v1/comparison-100x32-seed91427`.
H100 transferred only `config.json`, `best.pt`, and `training_statistics.pt`
from its `results_v2/a1-seed42` head to the corresponding A30 study directory.
All three SHA256 values matched the hashes recorded in the imported A1 pilot
configuration. The replay now preflights both heads before reading graph
shards; the restarted output is `joint_v1/comparison-100x32-seed91427-v2`,
followed by `joint_v1/paired-analysis-100x32-seed91427-v2`.

`scripts/diagnose_joint_pilot_pool.py` checks whether each selected A1/B0
repair with checkability loss had an alternative in the *same fixed candidate
pool* that repaired the primary constraint while preserving the base and
checkability. It reports a stricter ceiling with no secondary regression and
checks the exact cached outcomes against the replay-selected candidate
indices. This separates a scorer-ranking failure from missing candidate
support before choosing the next training intervention.

On the 320 checkpoint-selection rows, the fixed-pool audit found 16 A1-only
repair-with-checkability-loss cases. Three `valueRequiresStatement` cases
contain a checkability-safe repair in the eight-candidate pool; 13
`conflictWith` cases do not. The missing alternatives mean a new ranking loss
over this pool cannot remove most of that specific excess checkability loss.
The next pool revision should be shared by A1 and B0, generated without
validation labels, and examined for both repair and checkability support.

Before changing the candidate generator, `evaluate_joint_consequence_pilot.py`
can also replay the complete v2 validation cache or its complement to the
320 checkpoint-selection identities. The complement run is
`joint_v1/comparison-remainder-960-seed91427`, with
`joint_v1/paired-analysis-remainder-960-seed91427` as its paired analysis.
This is an exploratory robustness check. The complement was excluded from
this joint pilot's checkpoint selection, but the full validation cache was
inspected in earlier stage-0 work and is not an untouched test set.
The same evaluator also supports `--checkpoint-mode parent`, which loads the
unchanged original proposal parent plus its frozen seed-42 consequence head.
`joint_v1/comparison-remainder-parent-960-seed91427` and its paired analysis
use the identical 960 identities and A30 fp32 policy, allowing a direct
before/after check of whether the joint training itself improved repair,
checkability and consequence prediction.
`scripts/compare_joint_training_effect.py` aligns all four per-row outputs
(A1/B0 before and after) on these 960 identities. It reports each model's
change and the paired difference between those changes, with exploratory
family-stratified source-row bootstrap intervals. It verifies both replay
receipts and records their hashes before calculating the effect. The first
analysis attempt stopped because the prior best replay was written before
the explicit `checkpoint_mode` metadata field existed. The corrected
analysis binds that legacy best-mode interpretation to the archived v3
replay script's exact hash; its output is
`joint_v1/training-effect-remainder-960-seed91427-v2`. The failed first
attempt remains available for audit.

`scripts/probe_expanded_candidate_support.py` is an exploratory follow-up on
the 13 `conflictWith` failures with no safe action among eight candidates.
It reconstructs the frozen parent proposal logits, preserves the eight
registered candidates from the checksum-verified v2 cache, verifies their
symbolic outcomes against the validator, then appends
additional unique deterministic, A1 and B0 proposals in stable round-robin
order without consulting validator labels. The validator evaluates the
resulting 16/32-candidate prefixes to measure whether a safe repair becomes
available. The case list is selected from inspected failures, so this probe
only diagnoses support. Any later training/evaluation pool revision must
apply the same label-blind generator to all relevant rows and both models;
it cannot treat a validator-selected action as a proposal feature.
The registered cache used A30 bf16 inference with 32-graph batches, while
this exploratory H100 probe uses fp32 and one graph at a time. Its
recomputed top-eight proposal list can differ numerically; that equality is
reported, not required. The original eight candidates remain the exact
registered prefix regardless of this difference.
H100 completed `expanded_pool_13_cap80_v2`, transferred it to A30, and A30
verified the five-file hash bundle. A safe repair appeared by candidate 32
in just one of the 13 selected `conflictWith` failures, with no additional
safe repairs through 80 candidates. That one action regressed a secondary
constraint, so none of the 13 had a fully safe repair under this expansion.

A30 also ran the unchanged fixed-pool diagnostic on the 960 complementary
validation identities, producing
`joint_v1/pool-diagnostic-remainder-960-seed91427-v1` with a completed
status and row/summary hashes. The eight-action pool held a checkability-safe
primary repair in 787/960 rows and a fully safe primary repair in 774/960.
Among 36 A1-only repair-with-checkability-loss rows, only three offered a
checkability-safe alternative in that pool. Of the other 33, 32 were
`conflictWith` and one was `type`. This remains inspected validation data,
not a fresh-test estimate of support.
The per-family pool ceiling is especially restrictive for `oneOf`: none of
its 96 rows has a *base-preserving* primary repair among the eight candidates.
For `conflictWith`, 88/96 have a base-preserving primary repair but only 34/96
have one that also preserves checkability. The existing eight-action pool supports a fully safe
repair in 774/960 rows overall. These counts make candidate coverage a
required readout before interpreting a new ranking or distillation loss.

The expanded-pool probe now accepts an explicit diagnostic input directory
and a `oneof-sha` selection mode. It ranks `oneOf` source identities by a
seeded SHA256 key without consulting model results or validator labels, then
preserves each registered eight-action prefix while expanding to a fixed cap.
A30 launched a 20-identity, cap-80 check as
`oneof_pool_sha20_cap80_v1` in tmux session `oneof-pool-sha20-cap80-v1`.
The frozen probe source is `probe_expanded_candidate_support_v2.py`, SHA256
`151e0e3dddf8bccc6f576d0249b6b0151b32d3f4745c03ed142f18c3d93b5c6a`.
Its input is the completed 960-row fixed-pool diagnostic; no `oneOf` outcome
was used to select the 20 identities. This remains inspected validation data.
The completed probe found no base-preserving repair at budgets 8, 16, 32 or
80. All 20 rows did have some action at each budget that made the primary
`oneOf` constraint satisfied, but every such action removed the base triple.
The candidate counts at cap 80 ranged from 58 to 80. This distinguishes a
raw validator fix from an admissible repair under the paper's base-preservation
rule; additional ranking of these actions cannot resolve that conflict.
`scripts/analyze_oneof_replacement_support.py` binds the completed expansion
by hashes and checks an encoded focus-replacement rule: the candidate deletes
the registered focus triple, adds the same encoded subject and predicate with
a different object, and the symbolic validator marks the primary constraint
satisfied. It reports checkability and secondary regression separately.
The first audit attempt assumed focus deletion was always candidate index one;
the frozen failure remains in `oneof_replacement_audit_sha20_cap80_v1`.
The corrected audit, source SHA256
`0f2128351255c5f56f105a4f17d0c231b70d58276fbb3550e6764a48dab5917a`,
completed in `oneof_replacement_audit_sha20_cap80_v2`. At budgets 8/16/32/80,
the numbers of rows with any encoded focus replacement were 6/20/20/20;
the numbers with a replacement causing neither checkability loss nor secondary
regression were 2/13/13/13. Encoded-slot equality and validator outcomes do
not establish the factual truth of the new object, and the current paper
metric was not changed by this diagnostic.
