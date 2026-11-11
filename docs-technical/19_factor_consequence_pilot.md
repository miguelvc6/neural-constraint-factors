# Factor consequence pilot execution

The research contract, supervision design and conditional advancement rules are
in [validator-supervised edit consequences](../docs-conceptual/14_factor_consequence_supervision.md).
The current research interpretation is in the
[joint pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md).
This first implementation trains new heads over frozen representations. It does
not change the completed semantic pilots or their parent checkpoints.

Historical queue wrappers referenced below are available at pre-cleanup commit
`bcd54288`.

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

For the fresh grouped cohort, this trainer now accepts explicit
`--source-root`, `--train-cache-directory`, `--val-cache-directory`,
`--head-directory`, `--a1-parent-directory` and `--b0-parent-directory` paths;
omitting them keeps the earlier pilot layout. The new source SHA256 is
`a8af7378fa63b0c1922005f353a53b2096c30a903a4e1d6bffc79ac22337d694`.
Before any update, it verifies that *both* supplied parent checkpoints and
configs match the train and selection cache manifests, and that the selected
head has a complete receipt bound to those cache chunks. The output records
all artifact roots. This adaptation passed syntax and argument-path checks
locally, then the tiny H100 CPU end-to-end smoke described below. It still
requires a GPU integration smoke against the completed fresh grouped parents,
cache and heads before a substantive run. A source-identical runtime copy was
deployed on H100 without changing its active training checkout.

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
The replay completed. Its 320-row sanity check reproduced every registered
candidate choice in both arms, with macro-family NLL differences below
`1.2e-9`. On the 960 complementary rows, pressure-on repaired 795/960 and
pressure-off 791/960; the paired on-minus-off repair interval was about
[-0.10,+1.04] percentage points. Checkability losses were 219 versus 221
out of 40,285 opportunities, with an interval spanning zero. Pressure-off
had lower consequence NLL (0.09816 versus 0.10044), while pressure-on had
higher exact-semantic-action rate (0.4875 versus 0.4708; paired interval
[0.0083,0.0260]). The H100 export completed through restricted rsync and
A30 verified the eight-file bundle at
`joint_v1/collection-pressure-remainder-replay-960-seed91427-v1.json`.
Joining the saved replay rows to the fixed-pool diagnostic for the 34
`conflictWith` rows with a checkability-safe repair available, pressure-on
selected a safe repair in 32 and pressure-off in 30. Neither arm could select
a safe repair from the 62 `conflictWith` pools without one; both repaired 49
of those 62 while incurring 203 and 206 lost-checkability events respectively.
This support-stratified breakdown is exploratory and should not be promoted
to a mechanism or generalization claim.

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

The complete registered eight-action `oneOf` validation-pool audit used
`scripts/audit_oneof_cache_support.py` on A30 as
`oneof_registered_val_support_v1`; the source SHA256 was
`818e01b3852526eb93e605a89c2941ef89c383a82f3ad2e6d23f8bb8bf21b622`.
Its cache receipts and row/status hashes verify a complete run over all 128
`oneOf` validation identities. All 128 pools have a raw symbolic primary fix,
none has a base-preserving primary fix, 42 have a same-encoded-subject/predicate
focus replacement, and 20 have a replacement without checkability loss or
secondary regression. It does not establish factual correctness or clean-test
performance. The first train-split audit remains as failed
`oneof_registered_train_support_v1`: at source row
`constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz:3474`, two distinct
pure deletions satisfy the primary validator, contradicting the script's
single-focus assumption. The revised audit matches replacements against any
fixing deletion. Its source SHA256 is
`2fd4ee29217528bfea5c174a5bb830aa425dee9b00b3771329f1182a11bab7ac`.
The A30 train run `oneof_registered_train_support_v2` completed over all 1,000
`oneOf` training rows: all have a raw primary fix, none has a base-preserving
fix, 317 have an encoded focus replacement, and 162 have one without measured
checkability loss or secondary regression. Three rows have multiple fixing
deletions, and none lacks a fixing deletion. The output status binds the
summary and rows by SHA256. The H100 same-definition validation recheck
`oneof_registered_val_support_v2` also completed: its counts match the A30
v1 validation audit exactly (128/0/42/20), with no multiple fixing deletions.
The A30 validation v2 replication completed at
`oneof_registered_val_support_v2-a30`. Its summary and row
SHA256 values exactly match the H100 validation v2 output. Joining the
registered pool support to the A30 common-device 960-row joint replay found
that both A1 and B0 selected zero primary fixes in the 96 complementary
`oneOf` rows under the original risk policy. Each selected action preserved
the base. Of those 96 rows, 32 offered an encoded focus replacement and 17
offered one without checkability loss or secondary regression. The join is a
post-hoc diagnosis of inspected validation data, not an architecture effect.

The next read-only policy diagnostic is frozen as
`scripts/audit_oneof_replacement_policy.py`, source SHA256
`d7dc2d9d12243844ae1ccc75fe4d603020373cf084e3da5468c0778880524ac7`.
It uses only six-slot action geometry and the exact base-preservation flag to
identify a paired replacement at selection time, with the same primary and
secondary weights and no proposal prior. The symbolic oracle uses post-edit
labels only to measure the attainable ceiling; it is not a deployable selector.
It reads the validated A30 v2 support audit and the existing common-device
960-row A1/B0 replay, and writes to
`oneof_replacement_policy_oracle_v1` on A30. This diagnostic does not alter
EPPF or claim that the replacement object is factually correct.
It completed with status-bound summary and row hashes. Of 128 validation
`oneOf` rows, 68 offer a structural paired replacement, 42 offer one that
actually fixes the primary validator, and 20 offer one without measured
checkability loss or secondary regression. The symbolic oracle selected zero
fixes under the original utility and 42 under the replacement utility. On the
96 checkpoint-selection-complement rows, the respective oracle counts were
zero and 32, with 17 replacement fixes free of those collateral effects.
The common-device learned-checkpoint replay is frozen as
`scripts/evaluate_oneof_replacement_policy.py` (SHA256
`2dc2011a0cb77bd0f0395592c6522fcfc30a00481dc09fac27e5a10d775478c7`).
It completed on A30 from tmux `oneof-replacement-policy-replay-v1`, writing
`joint_v1/oneof-replacement-policy-replay-v1`. The run reused the same trained
A1/B0 checkpoints, existing candidate pools and action-only policy, and
verified that every old candidate choice reproduced the registered
common-device replays. Its status binds the provenance, A1/B0 metrics, row
records, and comparison by SHA256. On all 128 `oneOf` validation rows, A1
and B0 each selected 42 primary fixes under the replacement policy versus
zero under the original policy. Each selected all 20 available structural
fixes without checkability loss or secondary regression. On the 96-row
checkpoint-selection complement, each selected 32 fixes and all 17 such
collateral-free fixes; both retained EPPF zero because none preserves the
original base triple. Their primary-fix outcomes agreed on every row, but
their chosen candidate indices agreed on only 83/128 rows (63/96 in the
complement). A1 selected structural replacements more often overall (61
versus B0's 53) and on the complement (44 versus 38), including nonfixing
actions, so that count is not a factor-specific repair gain. The development
readout saturates the supported primary fixes for both arms and remains
insufficient for an architecture claim.

## Expanded `oneOf` candidate and training artifacts

The research rationale and fixed learning protocol are in the
[joint pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md).
`scripts/probe_expanded_oneof_train_support.py` extends the original 1,000
training `oneOf` candidate pools from eight to sixteen actions without using
post-edit labels to propose actions. The output is
`oneof_train_pool_all1000_cap16_v1` on A30. The complementary 96 validation
graphs are extended by `scripts/probe_expanded_candidate_support.py` in
`oneof_pool_remainder96_cap16_v1` on H100. Existing eight-action prefixes are
preserved. `scripts/analyze_oneof_replacement_support.py` calculates structural
replacement and symbolic-support counts at each candidate budget.

`scripts/build_oneof_train_extension.py` and
`scripts/build_oneof_val_extension.py` attach verified symbolic outcomes and
the same frozen 412-dimensional recoded action features as the v2 cache for
each new action. They write `extensions.pt`, `summary.json`, and a
checksum-binding `status.json` under `oneof_train_extension_all1000_cap16_v1`
and `oneof_val_extension_remainder96_cap16_v2`, respectively. The training
extension was built on H100 and copied to A30 with matching hashes. Both
builders verify the registered eight-action prefix, graph identities, parent
checkpoints, and frozen recoder. `scripts/evaluate_expanded_oneof_policy.py`
replays the two fixed joint checkpoints on the expanded validation pool and
writes a common-device comparison under
`joint_v1/oneof-expanded16-policy-replay-v1` on A30.

`scripts/train_oneof_expanded_rank_pilot.py` implements the matched A1/B0
learning run described in the conceptual document. It refuses an existing
output directory, checks complete extension receipts and cache provenance,
checks registered eight-action prefixes, checks warm-start checkpoint hashes,
and binds script, data, graph-shard, head, and parent hashes in its output
configuration. Both arms use one fixed objective and schedule; the final epoch
checkpoint is used regardless of validation performance. Each VM writes its
own checkpoint, learning curve, gradient audit, validation rows, and
checksum-bound completion status. The training script and inputs are frozen as
numbered copies in each VM's study runtime before launch.

The expanded candidate and extension outputs completed with checksum-bound
statuses. The A30 training pool `oneof_train_pool_all1000_cap16_v1` and H100
validation pool `oneof_pool_remainder96_cap16_v1` each preserve their original
eight actions. H100's `oneof_train_extension_all1000_cap16_v1` was copied to
A30 with identical status, summary, and tensor hashes; its 1,000 rows all
contain 16 candidates. H100's
`oneof_val_extension_remainder96_cap16_v2` was likewise copied to A30 and
verified. The fixed-checkpoint readout is
`joint_v1/oneof-expanded16-policy-replay-v1` on A30, with separate A1/B0 row,
metric, comparison and provenance hashes. Source SHA256s are
`d7a7edb9d311b1501ffe11ed9a1278a9da319d8583b3c1e88cf96efeaf47796f`
for the train expander,
`760bbd07ab5419bf470894f1c59cd36b0aebfa1216f5a72b0bad7f4c437cfa0d`
for the train extension,
`b95b852974af5d2ef755cfdcf4e6cf442d0ee29ed47e25a584540bd11be7e8fb`
for the validation extension, and
`957264d306bb1455a0005d625415dbd8060cd48e22b705a500bb76a601b6ee6c`
for the expanded fixed-checkpoint replay.

The first two-row smoke of the new trainer stopped before an update because
it called `set_pressure_mode`, an API absent from the frozen joint-trainer v4
on both VMs. Its failed v1 outputs remain diagnostic artifacts. The corrected
trainer v2 (SHA256
`29d4c0e38b68b112b0b1bdf32e5ef2e663d586eafe9faddec4335d88d04aaf4b`)
checks A1's enabled pressure path directly. Both v2 smokes completed two
epochs with nonzero backbone and head gradients, including A1 factor-executor
and pressure-role gradients. They exercised the full extension, loss, metric,
checkpoint and receipt path before the full launch.

The full fixed-schedule runs completed in tmux sessions
`oneof-rank-full-a1-v2` on H100 and `oneof-rank-full-b0-v2` on A30, writing
`oneof_rank_full_a1_cap16_v2` and `oneof_rank_full_b0_cap16_v2` under their
respective study roots. H100's complete A1 run, including both checkpoints,
curves, validation rows, gradient audit and copied log, was exported via the
existing restricted VM-to-VM rsync channel by
`scripts/export_oneof_rank_pilot.py` (SHA256
`f91f059ba0807b354fc4361441598e2388ce36a2d517a411fcfc041ca544ff34`).
The A30 destination is `incoming_h100_oneof_rank_full_a1_cap16_v2`; its
11-file SHA256 manifest matches H100's manifest hash
`2a9c2812046077a45524fcf8d38332b5d8773f5d16ae751b6747f3c1e52a933e`.
The local B0 run also has a log and verified 11-file manifest. Both completion
statuses bind the final epoch-2 checkpoints and validation rows.

`scripts/compare_oneof_expanded_rank_pilot.py` (SHA256
`22140b522cb4a3850487fa69d3b86327241daa98c5cfd0ca05ca595fc1786887`)
verified identical shared inputs, schedules and validation source identities,
then wrote the paired development analysis to
`oneof_rank_paired_analysis_cap16_v1` on A30, including 5,000 paired source-row
bootstrap draws. `scripts/evaluate_oneof_rank_paired.py` (SHA256
`8203cf61f269cd02a849d150637a858c5c996e94ee818a029448d526bbfbbfb1`)
reloaded both final checkpoints, both original graph representations and the
same expanded candidates on A30 in fp32. Its output,
`oneof_rank_common_device_cap16_v1`, completed with verified metric, row,
comparison and provenance hashes. All 96 selected action indices matched the
respective original-host readout for each arm. The scientific interpretation
and caveats are in the linked conceptual document.

For the next support gate, `scripts/probe_expanded_candidate_support.py` now
accepts `--selection family-sha --family <constraint type>`. This selects all
rows of a declared family by source identity, independent of model results or
validator labels; the old `oneof-sha` and failure-focused modes remain
available. The modified source SHA256 is
`abd6bf4900f056338d027bfeb987d522cdbdcce7bb18abaa089a7cd295ebd803`.
Three focused tests of selection and eight-action-prefix preservation passed
in the A30 virtual environment. A frozen copy on H100 completed the
96-row complementary `conflictWith` support audit at cap 32 in tmux session
`conflictwith-pool96-cap32-v1`, writing
`conflictwith_pool_remainder96_cap32_v1`. Its status binds `summary.json`
and `rows.jsonl` hashes, both verified on H100 and after transfer to A30.
The source prefix was reproduced exactly in 52/96 fp32 single-graph replays;
all 96 registered eight-action prefixes were preserved from the checksum-bound
v2 cache, and their symbolic outcomes were verified. The candidate-support
readout is 34/96 at budget 8 and 39/96 at 16 and 32 for checkability-safe,
base-preserving primary repair; the corresponding counts with no secondary
regression are 28, 29 and 29. This misses the conceptual resource gate.
An additional cap-80 generic-pool audit completed separately on H100 in
`conflictwith-pool96-cap80-v1` to measure whether the 32-action plateau was
only a budget limit. It wrote `conflictwith_pool_remainder96_cap80_v1`, whose
first 32 candidates and symbolic diagnostics exactly match the cap-32 run.
The cap-80 support is 40/96 for checkability-safe, base-preserving primary
fixes and 29/96 when no secondary regression is also required. Both
completion hashes were verified on H100 and after transferring the artifact
to A30. This exploratory extension does not change the failed gate.

`scripts/audit_conflictwith_loss_factors.py` (SHA256
`c23482ddb9ba6b0707a0b1145b6fcfb412b9f62ad09dd36ad7344d7a0841d0b4`)
joined the checksum-verified cap-32 support to registered validation cache
rows and exact constraint-registry instances. It chose the base-preserving
primary fix with the fewest lost checkable factors per graph and checked the
candidate slots and loss count against the registered cache. Its A30 output,
`conflictwith_loss_factors_cap32_v1`, completed with a verified summary hash.
The 96 graphs partition into 39 with a checkability-safe base-preserving fix,
53 whose best such fix loses checkability, and four without a base-preserving
fix. The summary includes per-graph lost factor types and pre-edit outcomes.
This audit does not evaluate unobserved candidate actions and therefore
cannot prove that the symbolic task is intrinsically unsatisfiable.

`scripts/audit_conflictwith_unknown_reasons.py` (SHA256
`abf3662d8548175077f0ea5832fd95d8db655ddb8c07f86f3f853eed4f94f41d`)
re-evaluated the 53 minimum-checkability-loss base-preserving fixes on A30.
It verified the prior lost-factor indices and types against exact validator
results, then wrote `conflictwith_unknown_reasons_cap32_v1` with a verified
summary hash. All 53 edits were applicable and had no unresolved operation.
The post-edit unknown reasons were "no applicable non-exempt anchor" in 46
graphs (216 factor instances) and "incomplete local or hierarchy evidence"
in seven graphs (seven factor instances).

`scripts/probe_conflictwith_atomic_pairs.py` (SHA256
`0d71b7f999c5c9252ef479125829ae799da0a167b1f99ef11175bdfa662153d0`)
forms a deterministic Cartesian product of the first 12 distinct add-only
and delete-only atoms in each frozen, label-blind cap-80 pool, omitting actions
already in the pool. It evaluates a SHA-selected 20-row development sample in
H100 tmux session `conflictwith-atomic20-a12-d12-v1`, writing
`conflictwith_atomic_pairs_sha20_a12_d12_v1`. The source ignores cached
candidate outcomes when constructing membership, and two focused tests of
that property and the safety readout passed in the A30 virtual environment.
The A30-integrated completion status binds `rows.jsonl` SHA256
`29b1f4e2c095c9beb02a0301508c031072683ce2db89c28950f51794a69d89e7`
and `summary.json` SHA256
`5a88e19adead5ec50124b8440ed5178fb696e7c5850543d5ce1832ceb37b69e6`;
both were verified after transfer. Across 20 rows, the cross-product added
161 candidate actions (at most 49 on one graph). Existing and combined support
were both 9/20 for base-preserving, checkability-safe primary repair and 8/20
after also requiring no secondary regression. The new pairs alone supplied a
checkability-safe repair on one graph that the old pool already supported;
they supplied no fully safe new repair. Eleven rows had no add-only atom in the
cap-80 source pool. Because the predeclared gate of two newly fully safe rows
was missed, no 96-row cross-product evaluation or scorer training is scheduled
for this generator.

`scripts/audit_conflictwith_historical_edits.py` (SHA256
`e3567c871de7c2bc231bd0b7bd6cd22d79c05cf2728649413aea2c4a83f88b8d`)
scanned only corrected `df_train.parquet`, without candidate or validation
labels. Its A30 artifact `conflictwith_historical_edits_train_v2` has verified
summary SHA256 `09293102e0dbd02224cb5f96bdcef57200b8d8900db6689a437af1e38a1d770d`.
Of 106,965 `conflictWith` rows, 88,123 have delete-only historical actions
and 18,842 have paired actions. All paired actions add on the focus subject;
9,449 delete the other statement and preserve the focus statement, while
9,393 delete the focus statement. In 7,978 paired rows the added and deleted
triples share a subject and predicate. These are properties of corrected
historical edits, not pool proposal counts.

`scripts/audit_conflictwith_historical_factors.py` (SHA256
`6b4da1b2517a0aca23eadb53713aff6be3a7956dc5f0548a5c02a1444d903320`)
read the train-only stored factor vectors for those historical edits. Its
`conflictwith_historical_factors_train_v1` summary SHA256
`22b8ea6ff4cd9064d29ef8a32998da47d4551590c88125eceb7a919491747e54`
was verified. Among base-preserving historical actions, 6,801/9,449 paired
and 12,531/51,774 delete-only rows had zero lost checkable factors and zero
secondary regressions. Since edit shapes were not randomized, the difference
must not be interpreted as a causal effect of pairing.

`scripts/audit_conflictwith_anchor_overlap.py` (SHA256
`de7927443a32a83d75f0410374bbacebddc46d62c08c0b0e069c3d501ebd16cc`)
re-evaluated the 53 inspected best fixes and joined grounded edits to exact
constraint registry properties. Its `conflictwith_anchor_overlap_cap32_v1`
summary SHA256
`98e04c24062440350a105887c84c8c624f07c9105881287831fb02f553d2686d`
was verified. Each of the 53 actions deleted the focus subject's conflict
property. All 216 factors with the post-edit reason "no applicable non-exempt
anchor" constrain that deleted predicate; 46/53 graphs have at least one.
The primary constraint has no value restriction in 42 of those 46 graphs.
These predicates and reasons describe observed candidates and do not exhaust
alternative edits.

`scripts/audit_conflictwith_historical_gap.py` makes a separate diagnostic
comparison on the already-inspected 96 validation rows. It evaluates each
recorded historical action but does not insert it into the frozen cap-80
candidate pool or train on it. The conceptual resource gate is eight newly
fully safe historical repairs on graphs without a fully safe pool action.
The script SHA256 is
`9067348a7ea6e60405c06564d405a29ed5e30d9d63ddd1a2249f6fae458ffeb7`;
`conflictwith_historical_gap_cap80_v1` completed on A30 with verified summary
SHA256 `60265da117e623f4a1f1d15a2772bf5d275a8b7090f1e997353634872fb3298e`.
The historical edit was fully safe in 24/96 graphs, the frozen cap-80 pool in
29/96, and the number of historically safe graphs unsupported by the pool was
zero. Historical actions also added zero graphs under the less strict
checkability-safe criterion (pool support 40/96). The declared eight-graph
resource gate therefore failed.

`scripts/probe_conflictwith_repairability.py` (SHA256
`57e391ac7a3e1782237b4d3289960d6ddb03cab037e729b9ece3e0fa665baf07`)
loads the six completed frozen-encoder consequence heads, verifies their
checkpoint/statistics hashes and canonical validation-cache provenance, and
checks that each cached eight-action pool is the cap-80 prefix. The score uses
only pre-state factor status, predicted post-edit three-class probabilities,
and exact base preservation. Candidate labels are read separately for scoring.
Two focused tests of full-safe labels and score label-independence passed in
the A30 virtual environment. The A30 run
`conflictwith_repairability_heads96_v1` completed with verified `summary.json`
SHA256 `fe3efc92bb23112a8471ed5cf7f9e6efb7d60951fc32d841e19c5a2f31b06acd`
and `rows.jsonl` SHA256
`c7efb111efe14701e0e641374013da7836740900898904b3824c03497a6e37e8`.
All 96 source identities were present; 28 had a fully safe cached action.
A1 versus B0 graph AUROC by paired head seed was 0.829 versus 0.716, 0.750
versus 0.449, and 0.780 versus 0.639. Mean within-graph safe/unsafe action
ranking was 0.918 versus 0.761, 0.884 versus 0.774, and 0.925 versus 0.871.
Safe selections among 28 supported rows were A1 24/22/19 and B0 9/12/19.
The declared exploratory advancement gate passed; the score is a bottleneck
ranking score, not a calibrated probability.

`scripts/analyze_conflictwith_repairability_paired.py` applies a paired
source-graph bootstrap to those immutable row outputs; its intervals condition
on the six already-selected heads and cannot establish architecture attribution
or test-set generalization. Source SHA256
`afb92a5b744fd0c5e3e4eac6c6d2234787192e00493ec8570ed831873b444f42`.
`conflictwith_repairability_paired_bootstrap_v1` completed 5,000 valid draws
on A30 with verified summary SHA256
`6e4997bf01b39aa0cc9eb6445927ca08cbfa5588bc83c05c3982eeb99e3eca53`.
The mean A1-minus-B0 seed margin and 95% percentile interval were 0.185
[0.051, 0.321] for graph AUROC, 0.107 [0.053, 0.161] for within-graph safe
pair ranking, and 0.298 [0.146, 0.452] for safe selection rate among the 28
supported graphs.

`scripts/probe_conflictwith_factor_alignment.py` (SHA256
`9151ba4d308a370f04c4c55430f68648bccdf7d4ccc8dbfe11c04c1be1741df4`)
replayed the three frozen A1 heads on the same 96 rows and verified each
unmodified candidate score against the prior readout to `1e-7`. It then
cyclically rotated A1 factor states only among constraints with the same
family ID on each graph. One focused test of state rotation and untouched
labels passed. Its A30 output `conflictwith_factor_alignment96_v1` completed
with verified summary SHA256
`596e1e2fd1e4658f94e19d6cb58f18ededab1e2014a44b20900d88f1b26b2fad`
and rows SHA256
`98118036a6de650bdcea36841372726442b5c911529df7487c616b9ac5e6a4b8`.
It moved 7,057/7,192 factor positions. Altered A1 AUROC by seed was
0.492/0.505/0.457; safe pair ranking was 0.699/0.633/0.641; safe selections
were 7/7/6 of 28. Test-time rotation is an out-of-distribution diagnostic,
not a trained architecture ablation.

`scripts/train_factor_state_alignment_ablation.py` (SHA256
`114c5eae4b8864fcb8a5075513a43dd647f9ced4dd4986586ed807cd79cdf119`)
wraps the immutable base trainer (SHA256
`3f89721998847025c4c7219a5b0727082682e4acec28400dd7d2f63f13b3a797`)
and replaces each A1 factor-state vector by the mean within its graph and
factor family in **both** cache splits. It does this before recomputing
training-only normalizers; identities, labels and all other features are
untouched. The wrapper adds its SHA256 and mode to each checkpoint config.
One focused transformation test passed on A30. The same source hashes and
canonical cache summaries are present on both VMs. Seed 42 launched in
A30 tmux `alignment-a1-seed42-v1`; seeds 43 and 44 launched in H100 tmux
`alignment-a1-seed43-v1` and `alignment-a1-seed44-v1`, respectively. Their
output roots are `alignment_ablation_v1/a1-seed<seed>` in each VM's study
directory. Completed status receipts and common-device replay established the
results; tmux existence alone was not used as evidence.
`scripts/evaluate_factor_state_alignment_ablation.py` (SHA256
`6883e62f53a2ff316b6382451d4d19710d6eeee8039337bad8e2d54f687030bf`)
was staged on A30 for the final replay. It verified all three ablation
checkpoint and statistics hashes, transformed the same 96 cached rows at
inference, required unchanged candidate labels, and compared safe-option AUROC,
within-graph ranking and safe selection to the original aligned A1 and B0
readouts on one CPU device. H100-owned seed artifacts were transferred to
A30 and verified before the replay.

`scripts/coordinate_factor_state_ablation.py` (SHA256
`77796b23ad699d96c1b3a1fd8e81b0758d92a06b6ffde5b49cefe5b1fcfc32ac`)
ran as detached H100 `alignment-export-v1` and A30
`alignment-evaluate-v1` tmux sessions. The H100 side waited for complete,
checksum-valid seed-43 and seed-44 outputs, transferred each through the
pre-existing repository-restricted rsync channel, and published each status
file last. The A30 side waited for all three complete outputs and verified their
receipts before running the staged common-device replay. Both coordinators
wrote explicit completion statuses under `alignment_ablation_v1` and had a
four-hour timeout. One focused checksum-completion test passed. At the first
progress check, all three training heads had completed epoch 1 and were still
running; their final results are recorded below.

`scripts/probe_conflictwith_score_sensitivity.py` (SHA256
`b41a4f64625cc4f225264c1ff87087d7e6f019f991b15f9f7d52d0898114249d`)
replayed all six original heads on the same 96 cached graphs using the
predeclared bottleneck, geometric-mean, primary-only and original-risk scores.
It required exact bottleneck replay within `1e-7` for every candidate and
kept the base-preservation gate and fully safe labels fixed. One focused test
of label blindness and the score forms passed. A30 output
`conflictwith_score_sensitivity96_v1` completed with verified summary SHA256
`159a3cb4cf6c49170151322f0c2798ca1126fcc09d970550f7c3210390575e88`
and rows SHA256
`44f503658d608f0b1b4d5bfb8896d8ac84c32ae13765d14f397d7bddc58b57ff`.
A1-minus-B0 graph AUROC was positive in all three seeds under all four
scores. Within-graph pair accuracy was positive in all seeds under
bottleneck, primary-only and original-risk; geometric mean was positive in
seeds 42 and 43, negative by 0.108 in seed 44. This is a sensitivity
diagnostic on inspected validation, not a score-selection exercise.

`scripts/analyze_conflictwith_hard_safe_pairs.py` (SHA256
`34c108b21ee6574b8f1e68744a3cc53da2230eb2a6593fb8d0e8792207a3f773`)
joins the registered bottleneck scores to the same checksum-verified
validation cache and reports two diagnostic contrasts without using labels
for scores: fully safe versus unsafe base-preserving actions, and fully safe
versus unsafe base-preserving **primary fixes**. Its candidate-category test
passed. The A30 output `conflictwith_hard_safe_pairs96_v1` completed with
verified summary SHA256
`22e9ceff6d2d977bd2838643c50ec15bf35b168b5bafa63586737aadf0a6d6c6`
and rows SHA256
`ba39300bd585721c9c67a450b7cc67b74ef9f5394a4e10d512f5511ad11e7ba5`.
The first contrast has 28 informative graphs and A1-minus-B0 mean per-graph
pair accuracy +0.192/+0.139/+0.069 across seeds 42–44. The second has only
three informative graphs and differences −0.125/0/+0.208. The frozen cap-80
support rows contain only four graphs with both a fully safe and an unsafe
base-preserving primary fix (versus three at eight actions); extending this
generic candidate pool does not materially improve support for the narrower
collateral-harm discrimination test.

`scripts/analyze_conflictwith_selective_repair.py` (SHA256
`306486ae4f03e0d5642141a09275f2df9e61c450502b47ee1228fe8d7f00c6cb`)
ranked the same 96 registered graphs by each head's bottleneck graph score
and reported fully safe selected actions at fixed budgets 10, 20 and 30.
It uses source-key tie breaking and no validation-fitted threshold. The
ordering/count test passed. A30 output `conflictwith_selective_repair96_v1`
completed with verified summary SHA256
`3f469c7f2dadb05fee7d7c531a017fa6b62796c546ea150aaff933666e82686d`.
A1/B0 safe selections by paired seed were 8/3, 8/0, 5/3 at budget 10;
12/6, 14/0, 9/8 at budget 20; and 16/8, 15/1, 11/12 at budget 30.
The score is not a calibrated probability and the sample is already inspected.

`scripts/analyze_factor_state_ablation_paired.py` (SHA256
`ab5b83f925337bc453c469b3679dd3ebff39dfab3d4fb055e943b3f42a98aac0`)
is staged on A30 for the completed common-device ablation replay. It requires
checksum-valid aligned and ablated row receipts, identical source graphs and
candidate safe labels across arms, and exact recomputation of saved metrics.
It then resamples the 96 source graphs jointly across seeds to estimate the
aligned-minus-retrained-ablation differences in safe-option AUROC,
within-graph safe-action ranking and safe selection on supported graphs.
A self-comparison using all 288 aligned A1 rows and 100 resamples returned
exactly zero differences and zero-width intervals for all three metrics.
`scripts/coordinate_factor_state_ablation_paired.py` (SHA256
`5509e29c0bdbd3b9d4977ff9d7bb8125515bc07268918d1c61ad2af310f74ba1`)
ran detached on A30 as `alignment-paired-v1`. It waited for a
checksum-valid common-device replay, then launched the paired 5,000-draw
bootstrap. It recorded completion in
`alignment_ablation_v1/paired_coordinator_status.json`; its upstream receipt
and checksum checks passed focused tests. Thus training, H100 artifact
transfer, common-device replay and paired analysis finished without the
laptop connection.

All three retrained heads completed. A30 seed 42 selected epoch 10 and has
checkpoint SHA256
`f56adc6c4b868315d736644ba434dd2fc170af7fe9fa37f821c5aad8679bf207`;
H100 seeds 43 and 44 selected epochs 12 and 11 and have checkpoint SHA256s
`16b43dbca9de5621e56244b652996987bde807762dde57230c1cfdea2282e2b9`
and
`ad642f2e46187335fbec534c2b8c28fff2ce47e3808825ff99c1813a62a7e7f4`.
The H100 export coordinator completed, and the imported A30 checkpoints,
summaries and validation rows match all three completion receipts. The A30
common-device CPU replay completed at
`alignment_ablation_v1/common_device_repairability_v1` with verified summary
SHA256
`9ba09b30bd9d9da111a4b322eb51a0edf2dd4f4dedbf686f257e6ee29effe345`
and rows SHA256
`c27a83ee11885f18fae50839e33f2253a6cad19d6fa5b030d8bb2f636e0ba88f`.
It checked each head, train-statistics file and validation-cache provenance,
and required identical candidate safe labels against the aligned readout.
The A30 paired 5,000-draw analysis completed at
`alignment_ablation_v1/paired_bootstrap_v1`, with verified summary SHA256
`452b6061047ef88cff2db31f07e29eb4af0f7d7376d2b77801f2898eab964671`.
All 5,000 draws were valid.

The three aligned-minus-ablated safe-option AUROC differences were
+0.157/+0.044/+0.023; within-graph safe-action ranking differences were
+0.218/+0.130/+0.261; and supported-graph safe-selection differences were
+13/+9/+14 actions out of 28. The jointly resampled mean differences and
95% percentile intervals were +0.074 [−0.001,+0.154] for AUROC, +0.203
[+0.143,+0.265] for within-graph ranking, and +0.429 [+0.276,+0.583] for
safe-selection rate. On the full 1,280-row validation cache, the aligned
head's macro-family consequence NLL was 0.115/0.106/0.108 for seeds 42–44,
versus 0.148/0.143/0.146 after retraining with family means. Comparing saved
configs shows the same model, seed, parameter count, loss/optimizer settings,
and source/cache provenance; changed fields are the intended factor-state mode,
training normalizer, output paths and, for seed 42, the GPU used for training.
An independent read of the verified validation cache and wrapper found that
7,055 of 7,192 factor vectors changed among the 96 evaluated graphs. Among
the 28 graphs with at least one fully safe candidate, aligned-only safe
selections versus ablated-only safe selections were 14 versus 1, 10 versus 1,
and 16 versus 2 across the three seeds.
The common-device replay removes evaluation-device variation, while the
seed-42 training-device difference remains a caveat. These are frozen-parent,
selected-head, inspected-validation results, not fresh full-model evidence.

## Matched factor-state binding control

The [interpretation and predeclared development gate](../docs-conceptual/15_joint_consequence_pilot_interpretation.md)
specify the next control before its results. `scripts/train_factor_state_derangement_ablation.py`
(SHA256 `caa14f7cb197b35aa8f8f7ca25c6490a0280ce595965b58c78ce9709e27b9ec2`)
wraps the same immutable consequence trainer and, for each graph and factor
family with at least two factors, rotates the cached state vectors by a
nonzero shift chosen from the SHA256 of source key and family. It uses no
candidate or validator outcome. The exact state multiset in each graph/family
remains intact; only its binding to factor metadata changes. A synthetic test
checked determinism, nontrivial rotation, unchanged labels, singleton
behavior and unchanged input. A full read of the 96 checksum-verified
`conflictWith` cache rows checked unchanged candidate outcomes and identical
per-family state multisets. It found 7,057 positionally reassigned factor
vectors of 7,192; 7,053 vectors changed numerically because some states were
identical.

The wrapper was staged with the same SHA256 on both VMs. Seed 42 ran on
A30 in tmux `deranged-a1-seed42-v1`; seeds 43 and 44 launched concurrently on
H100 in `deranged-a1-seed43-v1` and `deranged-a1-seed44-v1`. All use the same
training and validation cache roots, 12-epoch cap, patience 3, 16-row batch,
1,000,000-parameter budget, AdamW rate 0.0003 and decay 0.0001, dropout 0.1,
and head seeds as their aligned and mean-state controls. The output root is
`derangement_ablation_v1` in each VM's study directory. The complete
training-statistics files for **all three** deranged seeds have exactly the
same SHA256 as their aligned A1 controls,
`25248d7abb26dbd66bc91b04deb7f04505ae199a6d28b258992da1012a06494f`.
An independent tensor comparison on A30 also found exact equality of every
feature mean and standard deviation, class weight, prior and source identity
receipt. This controls the normalization change present in the mean-state
ablation. Saved config comparisons against the aligned heads found only the
intended factor-state mode and wrapper hash, path differences, and the A30
training device for seed 42; architecture, parameter count and optimization
settings were unchanged.

`scripts/evaluate_factor_state_derangement_ablation.py` (SHA256
`9daecf02329ddcf6eb97d852b50b4bff4050f34157c4211001a1f24e8cbf77ed`)
is staged on A30. It replays the three completed heads on one CPU device with
the same 96 source graphs, checks the transformation mode and wrapper hash,
and compares against the same aligned A1/B0 readouts. The H100 export and A30
evaluation coordinators use `scripts/coordinate_factor_state_derangement.py`
(SHA256 `ed8c010380851af51855fae3efb2b9953590ab47f3dc1bd767a53507af8c8bbd`),
adapted only for the new paths and staged scripts, and run in detached tmux
`deranged-export-v1` and `deranged-evaluate-v1`. The A30 paired coordinator,
`scripts/coordinate_factor_state_derangement_paired.py` (SHA256
`19283a6635992013083d930f065edd13f85b8ee1427d1e7dccf9c26e48dd3b31`),
ran in `deranged-paired-v1` and called the already self-checked, checksum-bound
5,000-draw paired analysis after replay. All three coordinator receipts
completed without the laptop connection.

The selected epochs for seeds 42/43/44 were 11/12/9. Their checkpoint SHA256s
are respectively
`d9098363cdfca9cff21e7f8cb84d762d27592680192c5da56c80794e95920993`,
`3ae141fc9e345ecbaacbd2cfb553878c3d6c40b02e1680da8dc792886dfcdd86`,
and `eb3e2b50dd442183d9f7bf2c6f62ca845e4a209a43350d9d231a9a9675a566b8`.
The H100-to-A30 export checked the imported checkpoint, summary and row
receipts. The common-device CPU replay at
`derangement_ablation_v1/common_device_repairability_v1` has verified summary
SHA256 `7c4db9e87bfdf596ade7629429f246bc9140277153895887e8c142afb0d6d7de`
and rows SHA256
`8bc262247397cce7ab703f0677f85b71098dca6c35248d237b6c268ccc4dd83b`.
The paired analysis at `derangement_ablation_v1/paired_bootstrap_v1` completed
all 5,000 draws with verified summary SHA256
`1ab7f36c12c0f0e2da98a094440ac6e5599c9c2b25bcc3c656fa9b11fce83513`.

For seeds 42/43/44, aligned-minus-deranged within-graph ranking differences
were +.151/+.099/+.356; supported-graph safe-selection-rate differences were
+.429/+.179/+.536, or +12/+5/+15 of 28 supported graphs. Graph AUROC
differences were +.159/+.066/+.126. The jointly resampled mean differences
and 95% percentile intervals were +.202 [+.137,+.266] for ranking, +.381
[+.232,+.530] for safe-selection rate, and +.117 [+.035,+.199] for graph
AUROC. Full 1,280-graph validation macro-family consequence NLL was
.173/.164/.171 for deranged A1, against .115/.106/.108 for aligned A1 and
.148/.143/.146 for retrained family-mean A1. The research interpretation and
development-gate status are in the [conceptual record](../docs-conceptual/15_joint_consequence_pilot_interpretation.md).

For later grouped-holdout planning, `scripts/audit_training_factor_family_support.py`
(SHA256 `ba7246eb5c1ddbedab5d091eeda144205d4b4900bb650fddbf114108533b2eb9`)
scanned **only** the checksum-verified 10,000-row per-family training cache.
Its A30 `training_factor_family_support_v1` summary completed with verified
SHA256 `a23935205a1bdacde32744a05d8d59954ec11aad5a2274b07fc344f9914f1458`.
Only 38 sampled graphs contained one factor family; 689 contained all ten.
`conflictWith|type` co-occurred in 9,053/10,000 graphs and
`conflictWith|single` in 8,931, whereas `oneOf|symmetric` occurred in 1,227.
Among primary-`conflictWith` graphs, 995/1,000 also contained a
`valueRequiresStatement` factor. Thus a holdout defined merely by the
presence of a common family pair would discard much of the training sample.
The additional same-constrained-property counts are only a proxy for scope
overlap; exact graph-scope and event support must be checked before any
compositional partition is fixed. No validation or test rows informed this
frequency audit.

`scripts/audit_training_primary_fix_contrasts.py` (SHA256
`e9e53c39313ec16fa90f804181596bdbaae1bafbf612edc9a52efd1dd747c200`)
is a separate, training-only resource audit. It counts base-preserving,
applicable primary fixes, distinguishes no-observed-collateral from observed
secondary regression or checkability loss, and reports graphs containing both
types. It keeps the three-class code `0=violated, 1=satisfied, 2=unknown`
explicit and does not equate its proxy with factual validity. A synthetic
safe/harmful contrast and all 128 rows of the first cache chunk passed the
focused row check. The full verified-cache pass launched on A30 in tmux
`training-contrasts-audit-v1`, writing
`training_primary_fix_contrasts_v1`. It completed with verified summary
SHA256 `bd9de4b55679da4b62ee3553ed2fe01803bebd4c703a3214dd75c667a08484dc`.
On all 10,000 training graphs, 8,832 had a base-preserving primary fix, 8,136
had a no-observed-collateral fix, 851 had an observed-harmful fix, and only
155 had both kinds. For primary `conflictWith`, the corresponding counts among
1,000 graphs were 917, 316, 646 and **45**. For primary `oneOf`, all four were
zero under the base-preserving definition. Among base-preserving primary
fixes, the most frequent secondary-regression graph pairs were
`conflictWith|type` (160) and `conflictWith|itemRequiresStatement` (85).
These are training-pool resource counts, not model outcomes; they use the
script's explicitly narrower observed-collateral proxy.

`scripts/audit_training_scoped_factor_interactions.py` (SHA256
`ca918a363b24e3070929bd5c1cc011adca519e8e143984335c94bbe7728e956c`)
is the next training-only grouped-holdout resource audit. It joins the 10,000
checksum-verified sampled training rows to their exact factorized graph shards
by split index, source key, ordered factor IDs and primary index. It counts
family pairs whose factors share an actual graph-local predicate occurrence,
including the focus predicate, rather than treating family co-occurrence or
shared constrained-property IDs as scope overlap. For focus-scoped
primary/secondary pairs, it separately counts training graphs in which the
fixed eight-action pool has a base-preserving primary fix that preserves or
harms the *same* previously satisfied secondary factor. Candidate outcomes
do not determine group membership. The audit reads no validation or test rows
or outcomes, and its output explicitly remains a sample-support estimate,
not a predefined final holdout. A one-graph join and scope-extraction smoke,
plus a synthetic shared-versus-disjoint-scope and same-factor-contrast check,
passed on A30. The full audit ran there in detached tmux
`training-scoped-interactions-v1`, writing the immutable
`training_scoped_factor_interactions_v1` directory and a separate log under
the study root. It completed on all 10,000 rows after verifying the 826 graph
shards containing sampled rows. The independently recomputed summary SHA256
is `f353410fb1904dc62105baf85542820acd11c5dfc9b3bdc56f7b43bcf77998b4`.
All 522,119 factor instances had at least one predicate-scope edge, and every
primary factor touched the focus predicate. Some different-family pair shared
a local predicate in 9,818 graphs and the focus predicate in 9,247.
`conflictWith|type` had 8,587 any-scope, 4,727 focus-scope and 1,142
primary-focus graphs. Of the latter, 36 had primary-fixing actions that both
preserved and harmed the same previously satisfied secondary factor in the
eight-action pool. The analogous `conflictWith|itemRequiresStatement` counts
were 6,982, 2,601, 987 and 11. These are balanced-sample resource counts;
the linked conceptual document explains their research implication.

In parallel, `scripts/index_training_scoped_interactions.py` (SHA256
`89b80f8111c2c7b920a7f142fd1cbbe2b915fa2e6d73cca65bd129367d3df03a`)
was staged on H100. It scans **all** 854,576 corrected original-training
graphs, verifies every graph shard against its manifest and joins each graph
to the matching training Parquet row. Its row-aligned 64-bit arrays mark, for
each pair of familiar factor families, any shared local-predicate scope,
shared focus-predicate scope, and a primary/secondary focus overlap. The
family-to-type-ID mapping is derived from the training Parquet rows; no
candidate outcomes or validation/test records are read. A synthetic bitmap
test and one real graph/Parquet identity join passed before launch. A30 and
H100 copies of the source Parquet and graph manifest have identical SHA256s.
The H100 scan completed in detached tmux `training-scope-index-v1`, writing
`training_scope_index_v1` under the study root. Its verified summary SHA256 is
`c72b69456a6e373f091de2c2355f8409c0c1adae82a87232ba5ac672d676d1b5`;
the any/focus/primary-focus bitmap SHA256s are respectively
`fcf29de38eb4baa82887ae44a5ad8bbff847a3e1f3ebbd8b5cf79c076c6ec7b3`,
`26488778c14f2309095ed715b98b2577b2b4faf00fc793088261c3762af10d5b`,
and `a2c41bf6cc023d3c76452fb3455f2b3f05f3948a38fdeaad7ca80a58027d014a`.
All 835 graph shards and 854,576 Parquet joins passed. The full training
population has 523,434 `conflictWith|type` focus overlaps, including 117,807
primary-focus overlaps; the corresponding `conflictWith|itemRequiresStatement`
counts are 191,376 and 85,965. These are structural event counts, not candidate
outcomes or a test result.

`scripts/audit_grouped_split_closure.py` (SHA256
`eff80a9526ae5ed8465a196aeb4a4b418c090f8d4de47fc5ff62219d3b4406e3`)
uses that verified index and **only** training identity columns to size a
candidate group split. For a named pair and scope rule, it reports event rows,
whole-group exclusion size, and event groups with no previously inspected
development row under three increasingly strong identity keys: focus triple,
subject/predicate, and subject. It reproduces the 10,000-row development
sample from the original seed/family sampler and requires source-key SHA256
`525cc4de8719b8e97bbe74b27928c31e4da0a1520ff1d52d91efefa165064ddb`,
independently checked from training Parquet columns. A synthetic closure-count
check passed. `scripts/coordinate_grouped_split_closure.py` (SHA256
`59aebbc697fd5bab75b52e4a48ce4c7b4251524cb343427bf5a5ec6f8bb56c51`)
waits for the full H100 index's checksum-valid completion, then runs the
`any`, `focus`, and `primary_focus` scope variants for
`conflictWith|type` and `conflictWith|itemRequiresStatement` in separate
versioned directories. This is a structural resource comparison, not final
holdout selection and not an outcome evaluation. The H100 coordinator completed
in detached tmux `grouped-closure-v1`, with verified aggregate summary SHA256
`3dee6c3c56165f76ca4c0ba25024a3709b90851213302d7f6168d2306fe14d3f`.
All six case receipts completed. Under the minimum focus-triple grouping rule,
the primary-focus `conflictWith|type` event has 117,807 training rows and
111,795 event groups with no sampled development row, covering 116,537 event
rows. The analogous `conflictWith|itemRequiresStatement` event has 85,965 rows,
81,250 clean event groups and 84,900 clean event rows. Excluding every entire
event group from training leaves 736,276 and 768,207 original-training rows,
respectively. Grouping by subject/predicate or by subject was also sized in
the case summaries. These resource counts permit a reserved training-origin
cohort, but do not freeze its membership or establish independence of semantic
near-duplicates.

`scripts/audit_training_scoped_feasibility.py` (SHA256
`92d25c8295b2617f1f786bc6f8cd185c5fc2c57d23eaff97022f512011aaeef9`)
joins the completed structural index to the verified 10,000-row training
candidate cache. For the two candidate family pairs under focus and
primary-focus scope, it measures whether the existing eight-action pool
contains a fully safe choice, no fully safe choice, or an informative
safe/unsafe contrast. It checks the index bitmap hashes, sampled source-key
digest and cache receipts. The safe-label definition exactly follows the
frozen repairability probe; a synthetic label test passed. Its detached H100
tmux run is `training-scoped-feasibility-v1`, writing
`training_scoped_feasibility_v1`. This is a training-only feasibility audit;
it cannot itself establish an A1 advantage.

`scripts/coordinate_training_structural_export.py` (SHA256
`3daa7b1973d28b279a252572370c0917e5aa3853eecf0c051ca4ed3eb3487245`)
waits for the index, all six closure cases, coordinator, and feasibility audit
to have checksum-valid completion receipts. It rechecks the bitmap and case
hashes, writes a SHA256 manifest of the source, outputs, and logs, and uses
the existing repository-restricted H100-to-A30 rsync channel. The manifest is
transferred last. Its detached H100 tmux session is
`training-structural-export-v1`; the A30 destination is
`incoming_h100_training_structural_v1` in the study directory. The A30
manifest still requires independent verification after transfer.

The feasibility audit completed with summary SHA256
`4533c14af9a599dde310e7474d7c7a62a98669789206415b3d340230c5e25808`.
Among the 10,000 sampled training graphs, 1,142 have a primary-focus
`conflictWith|type` interaction: 526 have a fully safe action and 616 do not.
For `conflictWith|itemRequiresStatement`, the corresponding counts are
634/987 supported and 353 unsupported. Every supported graph also has at
least one unsafe action. These aggregate figures mix the two possible primary
families. Restricting `conflictWith|type` to **primary `conflictWith`** yields
144 supported and 600 unsupported among 744 graphs; primary `type` yields
382 supported and 16 unsupported among 398. For
`conflictWith|itemRequiresStatement`, primary `conflictWith` gives 103/431
supported and 328 unsupported, while primary `itemRequiresStatement` gives
531/556 supported and 25 unsupported. This directionality must be preserved
in a proposed confirmation cohort; reporting only the pooled rate would
obscure the harder conflict-repair problem.

The export coordinator completed with a 34-file manifest SHA256
`a64ecf933e017b334c6d4cc54caca7379c4e81460a56f37f503ee4261a8b854c`.
A30 independently verified all imported file sizes and SHA256s and all nine
summary/completion pairs, writing
`incoming_h100_training_structural_v1/verification.json` at 2026-09-29
14:46 UTC. The two VM copies now agree on the structural resource artifacts.

The revised `scripts/audit_grouped_split_closure.py` (staged on H100 as
`audit_grouped_split_closure_direction_v2.py`, SHA256
`3019ec3076aea0828b98d6cea67994e9a567eb5fcd322856b2cc7c66713c4692`)
adds an optional primary-family restriction to the same label-blind group
closure calculation. A H100 tmux run
`grouped-closure-primary-conflictwith-v2` is sizing direction-specific
primary-`conflictWith` focus-overlap cohorts for the two pairs. The result
paths include `grouped_closure_conflictwith_type_primary_conflictwith_v2`
and `grouped_closure_conflictwith_itemrequiresstatement_primary_conflictwith_v2`;
completion receipts, rather than tmux presence, determine success.

Both direction-specific audits completed. Their summary SHA256s are
`7b6ea95f6e195154c289a5b2487711021f42446a34c5bf362cef20756898c236`
for `conflictWith|type` and
`83cf85373a326ab34f5094e32bb1f247972b8a6fa3662cf4787531c6c0225bac`
for `conflictWith|itemRequiresStatement`. There are 80,902 and 48,684
primary-`conflictWith` event rows in the full original-training population.
Under the minimum focus-triple grouping rule, 80,041 and 48,177 event rows
are in groups with no previously inspected development example. A separate
seven-file H100 export manifest, SHA256
`535aea83f780e5a0c20c98b44f21c02a13042dd5b388ae334abc050593bf548e`,
was imported and independently verified on A30 at
`incoming_h100_training_direction_v2/verification.json`.

For a **focus-overlap** confirmation claim, training exclusion must use the
entire focus-overlap event, regardless of which family is primary. The broader
`conflictWith|type` focus exclusion leaves 331,142 non-event original-training
rows, of which 305,883 are in focus-triple groups with no inspected development
row. The corresponding `conflictWith|itemRequiresStatement` counts are 663,092
and 496,564. The direction-specific counts describe eligible evaluation
cohorts; using them alone as the training exclusion would leak the selected
focus interaction through opposite-direction examples.

`scripts/audit_grouped_holdout_eligibility.py` (SHA256
`f83b0e0258b1fec34602a6eb5f21284f22b41167aef44bbbf975fce43c438e68`)
checks the stronger subject-level grouping for the provisional
`conflictWith|type` focus event. It reads only the verified full structural
bitmap and original-training source key, subject and primary-family identity
columns; it reproduces the inspected 10,000-source-key digest before counting
groups. A synthetic test checked that an opposite-primary event removes its
entire subject group from training and that only uninspected groups contribute
confirmation-eligible rows. The H100 detached run
`grouped-holdout-eligibility-v1` completed with summary SHA256
`92663e84e5868f542ff4ad82cf0a7b63d89a403d60c5b03606e2d294f056fa9c`.
The four-file export manifest SHA256
`ab13b96653528e48fbdc9e317a983b0f3975080c4a54b080bd70d89766058745`
was independently verified on A30 at
`incoming_h100_grouped_holdout_eligibility_v1/verification.json`.

Of 854,576 original-training rows, 523,434 have the specified focus overlap.
Closing **every subject group** containing one of those rows excludes 537,081
rows and leaves 317,495 ordinary training rows. The held-out side includes
80,902 primary-`conflictWith` event rows, 79,720 of which are in subject
groups untouched by the development sample. The clean ordinary pool has
292,222 rows. Both `conflictWith` and `type` remain primary in the ordinary
pool (21,280 and 51,966 rows), but primary `oneOf` falls to 1,783. The full
summary reports all ten ordinary-family counts. This audit does not yet
assign model-selection/test groups or verify semantic near-duplicates beyond
the subject key.

`scripts/build_grouped_holdout_partition.py` (SHA256
`6bc8d554e4d735eaaebbc5d2b1964b7e1376fecbba8b854589981078c5bec64d`)
implements the [frozen research partition](../docs-conceptual/14_factor_consequence_supervision.md)
using only the original-training source key, parent row, subject and primary
family, plus the verified focus-interaction bitmap. It reproduces the
10,000-row development sample, checks unique source/parent identities, and
assigns entire subjects via the first 64 SHA256 bits of
`factor-consequence-subject-holdout-20260929-v1|<subject ID>`, reduced modulo
1,000,000. Clean interaction groups use buckets 0–99,999 for checkpoint
selection and 100,000–349,999 for confirmation; other event groups are
quarantined. Clean ordinary groups use 0–29,999 for selection and
30,000–79,999 for confirmation; other ordinary groups train the models.
Inspected ordinary groups can train; inspected event groups are quarantined.
Only primary-`conflictWith` event rows are materialized as event evaluation
rows. The summary binds role arrays, source Parquet, legacy decoder (for
identity only), structural index, source script and all hash thresholds.

Independent H100 and A30 runs produced the **same** summary SHA256
`c2b0d9c641b31723ba47e2b5ba41676dcefd4567fcc2c8133945cb9c630f3f14`
and matching checksums for all seven role files. Their row counts are 294,208
permitted train, 8,098 event selection, 20,000 event confirmation, 8,776
ordinary selection, 14,511 ordinary confirmation, and 508,983 quarantined.
The train cohort has 19,621 primary-`conflictWith` and 47,943 primary-`type`
rows, but only 1,716 primary-`oneOf` rows. Both runs checked that no focus
interaction enters training, no inspected subject group enters either
evaluation cohort, and event evaluation uses the specified primary family.
The clean confirmation identities are now frozen; their outcome columns have
not been read. The role files live at `grouped_holdout_partition_v1` within
each VM's study directory.

`scripts/fit_grouped_input_features.py` (SHA256
`bad609dc0c0f2a6a165d606230f3f83f497a3eb627e5b060a8da142ababa7ff8`)
is the first replacement for the old full-data-fitted model input. It reads
only graph-input semantic columns for the permitted train row indices,
counting each semantic term at most once per graph. A term becomes a learned
node feature only after appearing in at least 100 permitted training graphs;
the six role tokens and unknown token are reserved. Factor-node feature
frequencies also come only from those permitted rows. The original full-data
interner is used solely to decode integer IDs into canonical terms; its
feature IDs are not reused. A synthetic row-counting test passed, and the
detached H100 tmux run `grouped-feature-fit-v1` is writing
`grouped_feature_vocabulary_v1`. This stage does not yet fit the output
classes or rebuild graphs.

The initial feature/output runs produced valid train-only results, but their
Python scan materialized mixed Parquet batches before selecting permitted
rows. The corrected v2 sources filter each Arrow batch **before** Python row
materialization: `fit_grouped_input_features.py` SHA256
`11c46bbf2247d58b311b74c4b57d45c5cacc9ce5c097167d4d7d1e19e1debf8f`
and `fit_grouped_output_vocabulary.py` SHA256
`d3d724240f5d946d245156919ea7e810a01186e01e32b828ed57981012282246`.
Both detached H100 v2 jobs completed. Their summary SHA256s are respectively
`2d06ca40906806d8c8bc5c381989fe059923162e4d063ec676e9a885fc6232dc`
and `91687e91968af4cec477bad0691dfabb3749e0f8dcf0d6c0086f66c400aac9e5`.
The v1 and v2 fitted *artifacts* have identical SHA256s: the feature seed
encoder `c63c812b964ceec341a3136777fc6e589860a9fa186597b388d7540da58ed472`,
feature term list `4bac4b312ad88ce4c67dfa769e04622cd3b7285032f9217873584778df53b071`,
and output vocabulary
`75efe3d156fcff01ebab935ba0fbbf00a253c55534dfd693bf3a8a06cefc374c`.
Only v2 is an input to subsequent stages. The feature table has 12,338
embedding IDs, including 3,603 frequent factor-node terms; 2,063,281
distinct semantic IDs occurred in permitted training graph inputs. The output
vocabulary has 754 entity and 218 predicate classes. Of 1,765,248 historical
slots in permitted training rows, 20,454 have no class under the fresh
train-only fixed-feature policy; later supervised imitation must mask or
exclude those rows rather than map an absent target to `NONE` or neural UNK.

`scripts/build_grouped_semantic_interner.py` (SHA256
`f8b614f734ac885b46fc6e9c3dd37c2f66f4d142e51f8e1b6ed20f05cca6c759`)
uses those frozen v2 artifacts. It appends lossless semantic bookkeeping IDs
for permitted training rows, saves that train-prefix interner, then appends
only checkpoint-selection terms without changing learned node-feature or
output-class IDs. Arrow necessarily decodes mixed Parquet row-group pages;
only permitted train and selection rows become Python objects, and no
confirmation row contributes to the interner. A real permitted row smoke
decoded the corrected source, interned its 24 factor instances,
re-encoded its historical edit and passed primary-factor identity checks.
The full H100 job completed in detached tmux `grouped-semantic-interner-v1`.
Its summary SHA256 is
`c053f901982edfda30e1afe45d16161e16785d428831cb3fb38a308d177f5cde`.
The train prefix has 2,111,898 semantic IDs (interner SHA256
`c9cfbaed0c553934558b972cbb11f8d0a8261dd512e2894f60c2ce745b9e05ad`);
selection identity extension adds 126,283, producing 2,238,181 IDs
(final interner SHA256
`10f9e7d8b616302f4cae24470cda2ab7d70a251659d5962ec8014586c83dffee`).
An independent load of both files verified that every training semantic ID
and all 12,338 learned input feature IDs stay fixed across the extension.
The final identity contract SHA256 is
`25f77fceeea54cbbae1729dbacf027968853d0f120dcc7d0820305e77c27965b`.

`scripts/materialize_grouped_training_rows.py` (SHA256
`0c8411794731d716bea37e91ea67e3cd3ca2eec686f78212b045ee6504c0a0cd`)
re-encodes only permitted train and checkpoint-selection rows using the fresh
interner and output class set. It compares ordered factor IDs, primary index,
symbolic parameter terms and copied corrected validator labels before writing
rows. Expressible historical edits go to the imitation splits; unexpressible
edits remain in separate verified splits for semantic analysis. It filters
each mixed Arrow batch before converting rows to Python; Parquet row-group
pages are necessarily decoded internally, but confirmation rows do not become
Python objects or contribute to these artifacts. The H100 ten-row smoke
completed with six training and four selection rows; its summary SHA256 is
`32cb491e7ce6fff1a2b35eee5d7f2ffd161dcfae325f51290573b361cd4c7dd0`.
The full H100 materialization completed in tmux `grouped-rows-full-v1` with
summary SHA256
`63549559d5be8f68b8c08fa173cf500ac3da01be8e3e43572411f1157160e7de`.
It covers exactly 294,208 permitted training rows and 16,874 checkpoint-
selection rows. The new class vocabulary makes 20,323 training rows and 1,215
selection rows unexpressible as historical target actions. They remain in
`df_train_verified` and `df_val_verified` with their unchanged validator labels;
the imitation splits have 273,885 train and 15,659 validation rows. No
confirmation row was materialized.

`scripts/build_grouped_graph_shards.py` (SHA256
`80529fd41208f3d62093fd617029618a90f6f8880f9b1abad87df08980ad86c4`)
uses the audited graph constructor on explicitly named permitted splits.
The H100 smoke built passive and factorized train/selection graphs from those
ten rows, with graph-generation summary SHA256
`3d2cadee12d6742676c99fb9277f9bc6c21fae3e86823975ca1b70c236072fe9`.
The smoke graphs also passed all four training-loader provenance checks, and
the streaming graph loader yielded exactly six train and four validation
graphs in each representation. The full H100 train/selection graph job is
running in tmux `grouped-graphs-full-v1` with 568 planned shards. It builds
both passive and factorized views under
`data/processed/grouped_conflictwith_type_20260929_minocc100`. The immutable
interim generation was transferred to A30 through the restricted
repository-only rsync channel in tmux `grouped-input-transfer-v1`. Independent
SHA256 comparison of all 13 regular files, the registry symlink target and its
resolved content matched H100 exactly.

The full graph generation completed with summary SHA256
`08e6a368eea870f5f9e20852015f266de9e5f6aeb9ec5149d015fc44ee0d1719`:
568 graph shards for the 273,885-row imitation train split and 15,659-row
checkpoint-selection split in both passive and factorized representations.
`scripts/export_grouped_graphs.py` (SHA256
`76745faa12fcaeb4c9596c2e312fc5f75261e8622f933aae06f76a5c012f9cb7`)
waited for a checksum-valid completion receipt, audited the shard manifests,
then transferred the complete 1,147-file, 2,516,587,793-byte processed
generation through the restricted rsync channel. A30 independently rehashed
every file. Both inventories have digest
`6563f4b771cfb6c7e76bf7e2ea4c1349df9658d9dad4f7f25124a085c59737c9`.

The two main VM checkouts remain at `22b5451`, while the local research branch
has later training-stability code. A bundle of commit `85d47d9` was verified
and installed into isolated `.runtime/grouped-training-worktree` checkouts on
both VMs. The grouped interim/processed generations, fixed registry and
hierarchy are hard-linked into each checkout; `.venv` points to the existing
same-host environment. The graph constructor and audit code did not differ
between the main checkout and this branch, so the completed graph bytes are
compatible with the newer training loader. Both worktrees verified the fresh
identity contract's 12,338 input features. Keep `PYTHONPATH=src` for every
training command so imports resolve from the isolated checkout.

`scripts/prepare_grouped_parent_models.py` (SHA256
`df223a95bb07e1a7f23a536e0686acbe61679b69fc080a04eb0ecf8c43fb9146`)
validated every H100 graph shard, the four training graph manifests, identity,
labels and fresh class vocabulary before writing six seed-42/43/44 historical
parent configurations. A30 independently validated all six config hashes and
four graph provenance manifests. The frozen plan SHA256 is
`e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199`;
immutable prepared-config snapshots are retained because the training CLI
writes an effective config into each run directory. Both parents use the
requested four configured layers, hidden/head width 400, input embeddings 128,
role embeddings 16 and dropout 0.17, with batch normalization and a shared
30-epoch/patience-8/shuffle-8192 schedule. B0's passive graph and edit loss
remain a historical baseline; A1 keeps factor graphs, pressure and factor
loss. This parent pair is **not** an equal-consequence-supervision control.

One-epoch GPU integration smokes on six train and four selection graphs passed
independently: B0 on A30 and A1 on H100. Both wrote best/last checkpoints,
histories and `training_complete.json` with exit code zero. The tiny smoke
losses and accuracies are not research estimates. The full seed-42 parent runs
started in detached tmux sessions `grouped-parent-b0-s42` on A30 and
`grouped-parent-a1-s42` on H100. Their logs and exit receipts live in each
worktree's `.runtime/factor-consequence-20260928/grouped_parent_plan_v1`.
The seed-43/44 configs are prepared, but those runs and the equally supervised
consequence models remain outstanding. No confirmation rows or outcomes have
been used.

`scripts/queue_grouped_parent_runs.py` (SHA256
`552952f96cce1b901b675d346de099795f6dad6bdfe6a155048ac78952916f92`)
runs in separate detached sessions `grouped-parent-a1-queue` on H100 and
`grouped-parent-b0-queue` on A30. Each queue checks the frozen prepared-config
snapshot and source commit, waits for its already-running seed-42 session,
verifies the completion receipt and checkpoint/config/history hashes, then
launches seeds 43 and 44 sequentially on that same GPU. A nonzero exit,
vanished seed-42 session, changed config or mismatched artifact stops the
queue with a failure receipt instead of advancing. Its per-host status file
is `queue_a1_status.json` or `queue_b0_status.json` in the parent-plan directory.
These queues keep the six historical parent runs moving without a laptop SSH
session; they do not yet create candidate consequences or evaluate confirmation.

`scripts/export_grouped_parent_results.py` (SHA256
`1bbade09dd1af1c5bd4656bd6a195b91e3e0d920c591862fb332474fa0f0ce5f`)
runs in H100 tmux `grouped-parent-a1-export`. After each A1 seed appears in
the verified queue receipt, it checks the training completion receipt,
hashes the entire run directory and log, and copies the checkpoint, last and
recovery states, histories, config, log, exit code and export manifest into
the corresponding A30 isolated worktree path via repository-restricted rsync.
The export status is explicitly `sent_unverified` until A30 independently
rehashes the destination. The B0 runs already live on A30. This watcher is
last confirmed waiting for A1 seed 42. At the last live check on 29 September
around 16:05 UTC, both full seed-42 runs were in their first epoch, with no
observed OOM or training failure. Later progress must be read from the remote
queue, exit and training-completion receipts; laptop SSH loss is not evidence
that a detached run stopped.

`scripts/verify_grouped_parent_collection.py` (SHA256
`77318eae9f5b298dbbad6df3fef5e4f041ab26b150e0f7fcca2b60b54f7dd65d`)
provides the independent A30 half of result collection. For each transferred
A1 seed, it checks the local frozen plan and prepared config snapshot, exact
file inventory, every SHA256 and byte count, training-completion receipt,
effective model settings, grouped identity, log and exit receipt. It then writes
`collection_a1_seedNN.json` in the parent-plan directory. It is idempotent when
the verified bytes are unchanged, and rejects an incomplete or changed export.
A source-identical copy was deployed to the isolated A30 worktree; it has not
yet verified a full A1 export. The A30 collection queue described below invokes
it automatically after each H100 manifest arrives. It can also be run directly
with `--repository-root . --seeds 42` for one seed if the queue needs repair.

## 29 September grouped pipeline engineering smoke

Both VM SSH aliases were reachable at the subsequent live check even though
the laptop VPN control reported disconnected. The seed-42 training and queue
tmux handles were live on both VMs; H100's A1 export watcher was also live.
At 17:13 UTC, A30 B0 had completed 13 epochs (best checkpoint-selection epoch
8) and H100 A1 had completed 3 (best epoch 3). Neither seed-42 full run had an
exit or training-completion receipt yet. These in-progress validation numbers
are not final comparisons. The prepared A30 collection verifier's remote
SHA256 matched
`77318eae9f5b298dbbad6df3fef5e4f041ab26b150e0f7fcca2b60b54f7dd65d`,
and its CLI help passed.

The H100 CPU candidate-cache smoke with the one-epoch grouped parent smokes
completed for two training and two selection rows, with exit code zero in each
split. Each training row had eight distinct actions and eight distinct
`candidate_edit` vectors; the earlier collapsed-action-feature failure did not
recur in these two rows. Only one of 33 factor instances varied across
candidates, and one of the two rows had any primary repair available. These
counts are too small to estimate candidate support. The first two-row training
sample lacked a factor type present in selection, which the head loader
correctly rejected. An expanded six-row training cache covered all ten factor
types in the two-row selection cache. Joint checksum and identity validation
then passed for six training and two selection rows; the train and selection
summary SHA256s are respectively
`1d873dfa4ac4d50b8be0019bdaeb2f62230f82a8ace35d7c6f07ffba8f6633b8`
and `571cb4998fe45edea6d9f945ebfac2a69a37e101cdc01f4877a717f14e722fa5`.

Using those same caches, two-epoch frozen-encoder A1 and B0 consequence-head
smokes both exited zero and wrote completed status/checkpoint receipts. Their
status SHA256s are `fb3d892f26fe1dacd12d2dee9f068a76e90d47c4910c4c717238799b3d0495ea`
and `6d1a649f6ce6de19df953c2b081246ee80b11a5fdd9dbcfb8264f5ad3ce8438f`.
The source-identical explicit-path joint trainer then ran one consequence-only
and one joint-imitation update epoch on one training and one selection graph per
arm, on H100 CPU with CUDA hidden and BatchNorm statistics frozen. Both arms
exited zero and wrote best/last checkpoints, curves and completion receipts.
The recorded first-update A1 factor-executor gradient norm was 3.67; the A1
node-embedding and all three pressure-role gradients were nonzero, as was B0's
node-embedding gradient. Joint status SHA256s are
`b7f5e9e9a121ed17212c0c3c3dc99a0dacd0fb36d7086884e23129a1c8bee14f`
and `7a2319d0bf936f2f08b7752139a1e1e8113245155896d88fad304375f29790c3`.
The tiny NLL values are engineering diagnostics only. Production cache sizing,
full-parent action-feature diversity, equally supervised model training and
confirmation evaluation remain outstanding.

`scripts/import_grouped_b0_parents.py` (SHA256
`310264dbfdc31adaab0e9117e82bdc8c06911b97845fedf786fd2bb3c687248d`)
is the H100-side counterpart to the A1 export watcher. Its restricted-rsync
preflight pulled the live A30 plan and queue status, confirmed common plan
SHA256 `e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199`,
and found no completed B0 seed yet. H100 tmux `grouped-parent-b0-import` was
launched at 17:21 UTC. It waits for each A30 queue-verified seed, pulls the
completed run directory, log and exit receipt directly from A30, rehashes the
checkpoint/config/history against `training_complete.json`, and checks the
frozen config snapshot, semantic identity and queue receipt. It writes
`b0_import_seedNN.json` only after verification. Its status is
`grouped_parent_plan_v1/b0_import_status.json`; no B0 full parent had been
imported at launch. This transfer does not depend on the laptop remaining on.

`scripts/queue_grouped_a1_collection.py` (SHA256
`180ac25d7dd9d40526c3dcb12bac972d83a8d86b3e87854b093c740fcb0d8870`)
is running in A30 tmux `grouped-parent-a1-collection`. Its preflight confirmed
the frozen A30 plan and the deployed verifier source. It waits for each A1
export manifest, allows up to ten minutes for the transferred files to settle,
then invokes the independent verifier and records a per-seed receipt. A failed
integrity gate stops collection instead of marking a seed complete. At the last
check, its `a1_collection_status.json` was `waiting_for_a1` seed 42; no A1
export manifest had arrived. This closes the automatic H100-to-A30 collection
loop without a laptop session.

`scripts/queue_grouped_consequence_profile.py` (SHA256
`04575400fa5247dfdf0787a145a547a06cafba631109b4402fc9225a95eade5a`)
is running in A30 tmux `grouped-consequence-profile`, with status, log and exit
under `grouped_parent_plan_v1/grouped_profile.*`. Its deployed copy passed a
source/plan preflight and reported `waiting_for_b0_gpu` at launch on 29
September 17:38 UTC. It waits until the B0 three-seed queue is complete so A30
is free, and until the A1 seed-42 transfer has an independently verified A30
receipt. It rechecks both parent checkpoint hashes and the grouped identity
before extraction. The only enabled work is a 100-row-per-family training
candidate-cache profile for paired seed-42 parents, the declared training
support gate, then a 100-row-per-family checkpoint-selection cache if that gate
passes. The train and selection sample seeds are respectively 20260928 and
91427; batch size is eight, validator workers four, and A30 uses CUDA bf16.
The profile reads only grouped `train` and `val`, not confirmation. Its results
are an operational/support screen, not the full three-seed experiment. A gate
failure or parent/transfer mismatch is recorded as `failed` and halts the
queue without starting the larger cache or model fits.

`scripts/evaluate_grouped_joint_consequence.py` (SHA256
`bba6af12679ac6c0472760221f75dcee6444fed8cc23150dab55e60b79fe75ad`)
provides common-device replay for a future paired grouped joint run. It takes
explicit source, trainer, run, parent, head and cache directories; checks the
paired selection/cache provenance, source commit, saved artifact hashes and
per-arm parent/head receipts; reloads the selected checkpoint; and writes
per-arm metrics, source-keyed rows and a hashed completion receipt. It can
replay the exact checkpoint-selection rows or all completed selection-cache
rows without reading confirmation. It also joins only the frozen `df_val`
source-key/index/family/partition-role metadata, verifies that Parquet against
both cache manifests, and reports event and ordinary selection metrics with
their own row counts. A source-identical copy, together with the
grouped joint trainer, is staged on A30 for later consolidated evaluation.
On H100, a CPU replay of the completed one-row grouped joint engineering smokes
reproduced both saved best validation losses and both row-file hashes exactly
(A1 0.4934005794; B0 0.5582313601). The two-row `all` selection-cache path
also completed with every output hash verified, including one event and one
ordinary row in the final role-stratified replay. These small samples test the
evaluation plumbing only; they are not estimates of a factor-model benefit.

A metadata-only audit of the full grouped expressible `df_val.parquet` found
15,659 checkpoint-selection rows: 7,510 `selection_event` and 8,149
`selection_ordinary`. All event rows have primary `conflictWith`; 612 ordinary
selection rows also have primary `conflictWith`. Replaying the fixed
family-stratified sampler at 128 rows per family with seed 91427 selects 1,146
rows, including 117 event and 11 ordinary `conflictWith` rows. The 100-per-
family profile selects 921 rows, including 95 event and five ordinary
`conflictWith` rows. These counts use only `constraint_type`,
`grouped_partition_role`, `source_index` and `source_key`, not validator
outcomes. They establish that the small profile cannot support the final
interaction comparison; the full selection cache remains necessary for that
development readout. The separate 1,215 historically unexpressible selection
rows remain a coverage limitation to report explicitly.

The full-selection extraction mode was exercised separately on the four-row
grouped smoke, using `--split val --per-family 1000000 --seed 91427` on H100
CPU. Both parent samplers selected all four of four available rows; the cache
completed with four rows, 17 factors showing candidate-label variation and
zero exact ordered-input label collisions. Its summary SHA256 is
`9ceffcf7338eea266d1c7de963babbee0cab24f688825efef1cbf9530294e907`.
The existing six-row training smoke and this four-row selection cache passed
the joint `Cache` provenance and factor-type loader checks. This verifies the
full-row sampling path on tiny data, not the cost or support of the real
15,659-row selection population.

`scripts/audit_grouped_consequence_profile.py` (SHA256
`a06d9b820dbe2608f4c2ac4bfb0b0a5c5c27baae8aad9b1e738c4997f7aefbdd`)
checks a completed train/selection cache pair through the canonical `Cache`
loader, verifies the selection Parquet against both cache manifests, and joins
only source identity and frozen role metadata. It counts per-role and per-
primary-family rows with known candidate-outcome contrasts, checkability
contrasts, both safe and unsafe primary candidates, and distinct edit features.
On the four-row engineering cache it found two event and two ordinary rows;
all four had a safe/unsafe primary contrast and distinct eight-action feature
vectors. The audit receipt SHA256 is
`927381b660d52fa65877f3a46d9dfca4ed56ca3e2bc20c503d030c400db3c552`.
This tiny support is not a population estimate.

`scripts/queue_grouped_profile_audit.py` (SHA256
`4a36e738f772fee3853bb79b495f82388b66d800e17f814a4a54ac3783ff7917`)
runs in A30 tmux `grouped-profile-audit`. Its preflight confirmed the frozen
plan, source hashes and live profile queue; its status at 18:03 UTC on 29
September was `waiting_for_profile`. Once the A30 candidate-cache profile has
completed and its train/selection summaries, support gate, parent hashes and
manifest agree, it runs the independent role-stratified audit and writes a
SHA256 completion receipt. If the profile fails or its tmux handle vanishes
before completion, the audit watcher stops with a failure receipt. Neither
watcher opens confirmation rows or trains a full consequence model.

`scripts/compare_grouped_joint_replay.py` (SHA256
`d83d2165106ae2b8d0d3f14a1df2de7f3fb640d6aa68a68d71925f1f331e3344`)
implements the predeclared paired, subject-grouped grouped-development
comparison. It verifies every common-device replay output hash and both row
identities, joins only frozen selection subject/family/role metadata from the
checksummed source Parquet, and computes A1-minus-B0 risk, regret, primary
fixing, evidence-preserving fixing, fidelity and checkability differences.
Bootstrap draws resample entire subjects within role and deterministic anchor-
family strata, keeping mixed-family subjects together. The full expressible
selection split has 6,402 event subjects and 7,104 ordinary subjects; 74
ordinary subjects span more than one primary family. The receipt binds ordered
source keys and source-to-subject/role/family assignments for later cross-seed
population equality. A two-row engineering replay smoke completed with one
event and one ordinary subject, updated receipt SHA256
`610159e3aaa07197dcdc9647fb95683f4678f81d78751dd73aebaf460e47d0a8`.
Its intervals are degenerate by construction and have no research meaning.

`scripts/summarize_grouped_joint_seeds.py` (SHA256
`a34d4e487d1f6f85eb70a257e08f961a4918684ae01055f83d1ba550a0552068`)
is staged on A30 for three independent paired parent seeds 42, 43 and 44. It
requires each analysis to have a complete hashed common-device replay, clean
matching-seed A1/B0 parent configs, identical source row and grouped-subject
identities, the same comparison code and bootstrap protocol. It retains each
seed's estimates and subject-bootstrap interval, reports the across-seed mean
and range, and applies the predeclared two-percentage-point contrast and 5%
relative regret development gate only when checkability and all three seed
directions also qualify. It produces `inconclusive` when a denominator or
informative contrast is missing or B0 regret is negligible. Synthetic receipt
and gate tests pass; no real full-seed summary exists yet.

The grouped expressible selection source has only 21 `oneOf` and 101
`valueRequiresStatement` rows. Its joint trainer's earlier strict
`--val-per-family 128` contract would therefore fail before training. Before
reading any new grouped validator outcomes, the joint trainer gained an
explicit `--allow-capped-val` option: retain the source-key SHA256 ranking and
take all available rows when a family has fewer than the declared quota.
Training still requires its full per-family quota. The selection receipt now
records requested quota, actual per-family counts, capped families, and policy;
common-device replay reconstructs and checks that exact receipt. This is
checkpoint selection only; final development evaluation still replays all
15,659 expressible selection rows. The grouped expressible training source has
at least 1,426 rows in every primary family, so the planned 1,000-per-family
joint training sample retains its strict quota. The source-identical staged V2 trainer
SHA256 is `ece88193651b23207af0aa067681d3c5f76ad5ecae0318912305150301942c11`
and the grouped replay SHA256 is
`87ad4b453e06e1e0538957f084e31ac7096b5a95d836135c7d0071275953211a`.
A H100 metadata-only execution of those staged sources selected 1,146 rows,
including 114 event rows, with caps of 21 and 101 respectively. The replay
helper reproduced the exact ordered selected identities and source-key SHA256
`3e425fbe306625f2beb4e1f81c301b9b4d1034d1761376901f2ee9eeabcde342`.
This differs from the cache builder's separately ranked 128-per-family sample
of 117 event rows; neither sample consulted candidate outcomes.

The grouped head trainer staged as
`train_factor_consequence_probe_grouped_v2.py` (SHA256
`cedaea901017cc682fac0416f58577e6c8e3b90f7cd24db89f4dc5b5a7978be0`)
uses the same head and loss implementation, with the final receipt's caveat
corrected for fresh grouped parents and checkpoint-selection data. The earlier
hardcoded caveat described full-original-training parents and would misstate
the new cohort's provenance.

`scripts/queue_grouped_profile_pilot.py` (SHA256
`2429900e22a5efb1c7422a73155db9d94435c2d17fd858807e4b032be7dbd226`)
was deployed on A30 and started in detached tmux `grouped-profile-pilot` at
18:40 UTC on 29 September. Its preflight checked the frozen source commit,
parent plan and staged script hashes; the initial state was
`waiting_for_profile`. It waits for the completed profile and independent
selection-support audit, and refuses to launch if the held-out event profile
contains no candidate pool with both a satisfying and a violating primary
outcome. It also rechecks profile summaries, parent/cache checkpoint hashes
and the audit receipt before any training. A positive support check permits
an engineering pilot only; it is not a development or confirmation result.

The queued pilot fits seed-42 A1 and B0 frozen consequence heads on the
100-per-family training profile, then runs two matched joint epochs per arm
with strict 100-per-family training, capped 32-per-family validation selection,
frozen BatchNorm and the symmetric `1e-4` low-variance feature mask. It
replays both best checkpoints on all profile selection rows on A30 and computes
the grouped subject-paired exploratory analysis. Every stage has a log, exit
code and output checksum receipt under `grouped_profile_pilot_seed42_v1`.
The profile sample is too small for the final interaction readout; the full
three-seed cache, joint training and 15,659-row per-seed replay remain separate.

The original A1 export watcher waited for a seed key in the mutable H100 queue
status. That key is present at `seed_complete` but omitted when the queue
immediately starts the next seed, so a 60-second poll could miss it and delay
seed-42 transfer until all three runs finish. The waiting-only V1 exporter was
stopped before any manifest was written. The V2 exporter, SHA256
`31766c6d364f62d94dc59ecc8849b87c45c9d801ca93001a47825332f68bfea1`,
preflighted against the frozen H100 plan and checkout, and started at 18:46 UTC
in `grouped-parent-a1-export-v2`. It waits for each durable zero exit code and
`training_complete.json`, independently rehashes the checkpoint, config and
history against that receipt, checks the prepared config and grouped identity,
and cross-checks a queue receipt if one happens to be available. It retains
the same A30 manifest/collection interface. The V1 waiting status and log are
preserved; V2 uses `a1_export_status_v2.json` and `a1_export_v2.log`. A
synthetic receipt test passed both the missing-transient-receipt case and
checkpoint/queue mismatch rejections. No A1 seed had completed at replacement.

For the later full cache, measure capacity again after the profile completes.
At 18:49 UTC, A30 had about 103 GiB free and H100 about 155 GiB free.
The older 10,000-row training cache occupied 4.4 GiB; the grouped engineering
caches varied from roughly 0.6 to 0.8 MB per row on six training and four
selection rows. Extrapolating that tiny grouped sample to 10,000 training plus
15,659 selection rows gives a broad 15–21 GB per paired seed, or 45–63 GB for
three seeds before checkpoints, logs and scratch space. These figures are
planning bounds, not measured full-cache size. The completed 100-per-family
profile will give a better per-family estimate. Do not launch all three full
caches on A30 without a fresh disk check and a safe free-space margin.

## 29 September parent transfer and watcher repair (19:11 UTC)

The parent trainer resolves the configured `num_role_types: 4` to eight roles
from the grouped graph. This is intentional behavior in `src/07_train.py`,
using `src/modules/data_encoders.py` (SHA256
`791784a97a54938221448557e26e0075dcd9171435c5f3ace1e1374162473382`).
The initial transfer verifiers rejected this legitimate effective configuration.
`scripts/verify_grouped_parent_config.py` (SHA256
`3163ba071a263941687f10007d971ef2bab038e46da17be97845a0bdbd9b2eaf`)
now permits only this source-pinned role expansion and factor-count inference;
all other planned model settings must match exactly. The A30 A1 collector,
H100 A1 exporter and H100 B0 importer use this common check. This repair does
not alter the frozen training checkout or either running parent.

The H100 B0 importer V3 (`scripts/import_grouped_b0_parents.py`, SHA256
`8dc254bc1f140d4d80765f96d0914db0b15c267e82f0e29fbbf5c4c2a5ec935c`)
also handles the parent queue's transient per-seed receipt: when the queue is
already training a later seed, it independently checks the earlier seed's
durable zero exit, `training_complete.json`, full artifact hashes, frozen
identity/config and plan instead of waiting for the overwritten status field.
It runs in H100 tmux `grouped-parent-b0-import-v3`, with
`b0_import_status_v3.json`. B0 seed 42 was transferred and independently
verified on H100; its checkpoint SHA256 is
`9b8eb09d6a2262854fdbda7e66326b30e05db24fc41b532813547dde706508cb`,
and the import receipt SHA256 is
`f172391f5cfe8204fc1a4a8bd0ced697489876fde103b2b76e229f2ec5c92272`.
The earlier V2 failure status is preserved. The H100 A1 exporter V3
(`scripts/export_grouped_parent_results.py`, SHA256
`d2bd63c2ed8b3a77262cbd4675e5c7eede5b848305c9de50ca08cef552dca155`)
runs in tmux `grouped-parent-a1-export-v3`, waiting for A1 seed 42; it retains
the same A30 manifest interface and keeps earlier watcher statuses and logs.

On A30, the waiting-only collection, profile, audit and pilot watchers were
replaced under their original tmux session names with source-frozen V2 runtime
copies. Their prior waiting statuses and logs were preserved. The A1 collection
uses the new verifier (SHA256
`d9cfd3e0810ec1b787a43a4271d015c07f22d9d4b0533b613943ede08f0b3bcd`)
and still requires an independently verified A30 manifest. The profile watcher
(`scripts/queue_grouped_consequence_profile.py`, SHA256
`c9b3cbae30e13ec6e711ae4e69cf7172c0c876cc563fb2a74669f2af73d72f7e`)
loads the staged parent-queue verifier from its actual runtime path and checks
its source hash, resolving a latent import failure. The audit watcher is also
bound to this V2 profile source. The pilot first restart refused an existing
old waiting directory; that directory and its failed-start log were preserved,
and the pilot relaunched with a fresh status directory. At 19:11 UTC, all four
A30 watchers were alive and in expected waiting states, with no pilot GPU work
started.

At that check, B0 seed 42 had finished 30 epochs (best epoch 22) and B0 seed
43 was training on A30. A1 seed 42 was in epoch 10 on H100, with seeds 43 and
44 queued afterward. B0 seed 44 is queued on A30. No full grouped A1 export,
paired consequence result, mechanism ablation, or confirmation result exists
yet. The engineering profile waits until the B0 parent queue releases A30's
GPU and A1 seed 42 has a verified A30 collection receipt.

The imported B0 seed-42 checkpoint also passed an H100 CPU inference smoke
against an actual grouped training graph. Loading through the evaluation
model loader and running `forward_for_evaluation` produced finite edit logits
of shape `[1, 6, 12335]`. This checks runtime compatibility after transfer;
it is not an evaluation metric or a substitute for the later paired replay.

## Full grouped development seed plan preparation

`scripts/prepare_grouped_full_seed_plan.py` (SHA256
`85d7c96af2f2f22956e5762ef470825841d60579b5bafe0e6e41d44d333b9bd4`)
is staged in the isolated worktrees on both VMs. It prepares one explicit
per-host JSON plan for the existing resumable
`scripts/run_factor_consequence_pilot.py` runner; it does not start GPU work.
It refuses to prepare a plan until the pilot's complete status hash, profile
audit hash and completed readiness-audit hash have been fixed in a separate
recipe, the frozen parent plan and source files match, both seed-matched
parents and transfer receipts are complete, and the host has the recipe's
free-disk reserve. The readiness receipt must bind the same pilot and parent
plan, show positive A1/B0 stability flags and estimate that one seed fits on
A30. The runner monitors this receipt throughout the jobs. The recipe also fixes the
head/joint epoch counts and extraction batch size after the engineering profile
measures resources. The A30 runtime now has a source-identical copy of the
role-count verifier beside this plan generator.

`scripts/freeze_grouped_full_recipe.py` (SHA256
`d19ddcaea24465a0d8e4d021eafd596f1268b1b20070825b80c7330f290b94d8`)
is staged on A30. It requires explicit measured resource/epoch settings and a
decision note, then verifies the completed audit and source hashes before
atomically publishing the frozen recipe. It cannot pass while the pilot is waiting or
the readiness gate fails.

Each generated seed plan contains the same 1,000-per-family training sample
and all available expressible selection rows in a shared candidate cache,
paired A1/B0 consequence heads, equal-supervision joint runs with capped
128-per-family checkpoint selection, and common-device replay over the full
selection cache. The last step computes 2,000 subject-paired bootstrap draws.
Joint optimization uses paired seed 91427, 91428 or 91429 for parent seed 42,
43 or 44 respectively; within each pair, A1 and B0 receive the same seed.
The plan pins parent receipts, source hashes and command arguments; the durable
runner records per-stage logs and artifact hashes. The actual recipe and plans
will be frozen only after the profile audit and two-arm engineering pilot pass,
so no full grouped consequence job has been launched by this preparation.
Metadata-only counts confirm at least 1,000 expressible training rows in each
of the ten families; the smallest has 1,426 primary `oneOf` rows.

The H100 result integration path is staged separately from the bulk caches.
`scripts/transfer_grouped_full_seed.py` (SHA256
`f8bcb5feefb4350f1a0ac8a5d6e4f8a1981e5d0d241aaeed9f263a0c913e22e1`)
requires a completed full-seed runner ledger and rechecks its recorded artifact
hashes. It hard-links the completed non-cache seed outputs, checkpoints,
learning curves, replay rows/metrics/comparison, runner logs, plan, recipe,
pilot receipt and readiness audit into an immutable export tree. The candidate-cache chunks stay on
H100; their completed summary and manifest hashes, and required 10,000/15,659
row counts, are recorded in the transfer manifest. Restricted rsync sends the
file tree to the A30 isolated worktree, then sends the manifest last. An A30
verification command requires an exact file inventory and matching SHA256/size,
checks the imported runner and full-selection replay receipts, verifies the
7,510 event and 8,149 ordinary roles against its local selection Parquet, and
binds the imported joint checkpoints to the matching A30 parent checkpoints.
It also compares the imported pilot and readiness receipts with A30's local
ones and the recipe. Only then does it write a collection receipt. No full
result bundle exists yet.

`scripts/summarize_grouped_joint_seeds.py` has a portable A30 mode
(`--parent-plan-root`), staged as `summarize_grouped_joint_seeds_v2.py` with
SHA256 `256e52d205e17de64b056f9dfbb9b18a77fe905c497e9110e76c36f68912a41e`.
It checks each imported joint config/checkpoint hash against the replay
provenance and rebinds its parent hashes to the A30 worktree before computing
the three-seed event/ordinary/aggregate summaries. It does not rewrite
H100-authored provenance or treat its absolute paths as A30 paths.
Its automated event gate applies the declared numeric mean and per-seed
direction criteria, while the paired subject-bootstrap intervals remain for
manual uncertainty review. Neither the collector nor the release controller
starts sealed confirmation automatically on a numerical pass.

At 19:40 UTC, H100's active batch-256 A1 parent held about 27 GiB of GPU
memory, exceeding the A30's 24 GiB physical memory. The current parent
allocation therefore keeps A1 on H100 and B0 on A30. This observation does
not predict the memory needed by the later per-graph A1 consequence pilot;
that queued A30 engineering run is the required fit check before assigning
full consequence seeds to A30.

`scripts/audit_grouped_full_readiness.py` is staged on A30 as a read-only
post-pilot gate. It verifies the frozen source and parent plan, profile and
selection-support receipts, every cache chunk's SHA256 and byte count, both
completed head and joint checkpoints, the two-epoch learning curves, live
gradient paths into the A1 factor executors and both proposal backbones, and
the full profile-selection replay and paired comparison. It then extrapolates
measured profile cache bytes to a full 10,000-row train and 15,659-row
selection cache with a 1.5x margin and a 40 GiB disk reserve. It reports
whether one or two full seeds appear to fit on A30. The estimate is a planning
check, not a substitute for measuring actual disk and GPU use when each seed
starts. A non-finite curve, missing factor gradient, corrupt artifact, or
unacceptable small-pilot training stability prevents freezing the full recipe.
The script's preflight currently reports `waiting` because the B0 parent
queue, A1 seed-42 collection, profile, audit, and pilot have not all finished.
The A30 tmux session `grouped-full-readiness` now runs
`scripts/queue_grouped_full_readiness.py` from a source-frozen runtime copy
(SHA256 `550135bd1195e7212d11222780d3384a0327c92421fbc5e6f1ba35c93bba2eb0`).
It checks that the pilot's tmux session is alive while waiting, invokes the
auditor when the pilot completes, and records either `ready_for_recipe`,
`needs_training_stability_review`, or a concrete failure in
`grouped_full_readiness_queue_status_v1.json`. Its preflight passed and its
live status was `waiting_for_pilot` at 19:52 UTC. This watcher audits and
reports; the measured full recipe still needs to be fixed before the full
seed plans are generated and launched.

At 19:53 UTC, the staged full-seed planner's parent verifier passed directly
against B0 seeds 42 and 43 on both VMs, including H100's imported receipts.
Seed 42 completed 30 epochs with best epoch 22; seed 43 stopped after 11
epochs with best epoch 3. This is checkpoint-selection variation between
development seeds, not a transfer or runtime failure. B0 seed 44 and A1 seed
42 were still live, so no full-seed plan could yet pass its complete parent
and pilot gate.

`scripts/queue_grouped_full_seeds.py` (SHA256
`cf312700ed013f30ecfadf2f3d946bdbbaea5b0d16b9d9743ac3cdfb4cf90d41`)
is staged on both hosts, but not launched. It waits for the local parent GPU
queue to finish and for the seed-matched remote parent receipt to arrive,
requiring the transfer watcher to remain live while a receipt is missing. For
each seed it verifies the frozen recipe and parents, writes or checks an
unchanged plan, runs the durable eight-job consequence pipeline, and checks
the completed ledger. On H100 it then sends the non-cache result bundle to
A30; A30 still verifies that bundle before including it in the comparison.
The per-host queue has a lock and an explicit resume mode, so a resumed queue
cannot silently change its recipe or seed assignment. Read-only preflights
passed on both VMs with a provisional allocation of seed 42 to A30 and seeds
43–44 to H100. Both reported that local GPU training and the recipe are still
pending. The allocation will be fixed after the A30 pilot measures A1 fit and
the cache/storage projection; no full queue has started.

`scripts/collect_grouped_full_seeds.py` (SHA256
`92d14261852cb6dd32e7a0f05f8b5f31f856acfeba4a782964a61ad36dd8404a`)
is staged on A30 with a source-identical `queue_grouped_full_seeds.py` helper.
Its read-only preflight passed for the provisional 42-local/43–44-H100
allocation. Once launched with the frozen recipe, it waits for A30's local
runner receipt and H100's manifest-last bundles, verifies each H100 import
against local parents and the same recipe SHA256, then runs the portable
three-seed subject-paired summary on A30. The summary reports event,
ordinary and aggregate development results and the predeclared event
resource gate. Both a pass and a fail are retained as results; the collector
does not open the sealed confirmation cohort. It has a lock and explicit
resume contract. It is staged, not running, because no recipe or full seed
exists yet.

H100's restricted `a30-experiments` rsync route can pull the small gate files
directly from A30. `scripts/import_grouped_full_gate.py` (SHA256
`e6d8ed94013fa1253b6671a504f9825015c2940c2f446be5f596dd691bf74001`)
is staged on H100. It pulls the A30 parent plan, completed pilot status,
readiness audit and frozen recipe into a staging directory, checks their
cross-hashes and the local H100 source hashes, then publishes identical
pilot/audit/recipe files and writes a verified import receipt. It refuses a
waiting or failed A30 readiness gate and will not overwrite conflicting local
files. Its live restricted-rsync preflight succeeded at 20:15 UTC and read
`waiting_for_pilot`, with no recipe present; no gate files were published.

H100 tmux `grouped-full-gate-import` now runs
`scripts/queue_grouped_full_gate_import.py` (SHA256
`08c1252794f4f95432cd26dc5cc26d05f8fd6a0191ce3a2d950ff616616a4280`).
The restricted rsync route supports `--ignore-missing-args`, so the watcher
can distinguish an absent not-yet-frozen recipe from a transfer failure.
It polls the A30 readiness status and recipe, invokes the verified importer
when both are ready, and records the H100 import receipt. Its live status was
`waiting_for_a30_gate` at 20:21 UTC. The full GPU seed queues remain gated on
the measured recipe and host assignment.

## Grouped pressure-control initialization audit

`scripts/audit_grouped_pressure_initialization.py` was staged under the H100
isolated runtime with source SHA256
`11e5c696ed7d9af601d256bb2863a0b0a98ad15182f0f2d12a7bbc9d140b15ca`.
It reads the immutable prepared A1 configurations for seeds 42–44 and the
verified B0 seed-42 checkpoint to determine the common 12,338-node input
vocabulary. For each A1 seed, it constructs pressure-on and pressure-off
models after resetting the same seed, changing only `pressure_enabled`, and
compares all state tensors and parameter counts. It does not use a GPU or
alter any running parent model.

The H100 receipt at
`.runtime/factor-consequence-20260928/grouped_pressure_initialization_audit_v1.json`
has SHA256
`71386e4d3ee5a7d4db27e2595de3ec019b9194d328d0e841113f4dd9511c00ae`.
All three **prepared-config** pairs had 98 identical initial state tensors and
32,601,625 parameters per model. The trainer later expands role embeddings
from four to eight roles, adding 64 parameters. This receipt does not establish
the actual trainer-effective starting state. A later off-pressure training run must keep
candidate identities and symbolic labels fixed while recomputing its own
model-dependent features; the research interpretation limits are in the
[supervision protocol](../docs-conceptual/14_factor_consequence_supervision.md).
The source and receipt were also copied into A30's isolated runtime and their
SHA256 values and receipt source binding were verified there; the original H100
artifacts remain intact.

## Automatic release of the full grouped development seeds

`scripts/release_grouped_full_campaign.py` was staged identically in both
isolated worktrees as `release_grouped_full_campaign_v1.py` (SHA256
`40fbdcaf648288ce32c6048eaced80b47f50b6dec1aa780c495b5d23904fdd64`).
It has a predeclared, shared schedule: cache batch 8, four validator workers,
12 head epochs with patience 4, head batch 16, eight joint epochs with the
first two consequence-only, 0.1 imitation weight and a 40 GiB disk reserve.
Four local guard tests cover waiting on live gate sessions, the A30 audit hash
and one-seed capacity, the H100 imported recipe receipt, and the freezer's
fixed arguments. Both real VM preflights passed in their current waiting
states. The staged freezer CLI flags were also checked against its live help.

At 20:43 UTC on 29 September, detached A30 tmux `grouped-full-a30-release`
and H100 tmux `grouped-full-h100-release` were started and verified alive.
Both status receipts were `waiting_for_gate`, bound to the launcher SHA256.
Once A30's pilot and readiness audit pass, A30 atomically freezes the measured
recipe, runs full seed 42, then verifies and summarizes all three seeds. H100
waits for the already-running verified gate importer, then runs full seeds 43
and 44; its queue transfers completed non-cache bundles back to A30. Both
queues check the local parent GPU session, seed-matched transferred parent,
recipe hashes and disk reserve before starting each seed. A failed or
incomplete engineering gate stops the release before full GPU work. No full
seed was running when these waiting sessions were launched.

## Prepared full-training pressure-off control

`scripts/prepare_grouped_pressure_off_parents.py` (SHA256
`b2fe5a0b21940aadefed79067444055281b404df51e8cf9495d60eeb51a9fa15`)
was staged and run in the H100 isolated worktree after its read-only preflight
passed. It bound the frozen grouped parent plan, the completed three-seed
initialization-parity audit, each immutable prepared A1 config and the grouped
semantic identity contract. For seeds 42–44 it created separate model configs
whose `model_config` differs from the pressure-on parent only in
`pressure_enabled: true -> false`; training configs and identity contracts are
identical as parsed JSON values. The three new config SHA256 values are
`6a0a374902057ef24e56522d4ef7e3c5f41d3ab922503901f175faa0ea024ec3`,
`42d8f1b9f10d9df9589b3f15d56ae0b3f4db8f6e23d326b1056dcf3cce454671`,
and `b681f9b5576ea14bcbce55bbc62950ea4e3f9c52054b8e092faa8f317a564122`.
The roster at `grouped_pressure_off_parent_plan_v1/plan.json` has SHA256
`f27486feace7ba285de144e5c52a6345055feb8f75d438c5453b2db8de526a74`.
An independent post-write check confirmed the three config hashes, single
model-setting difference, unchanged training settings, sealed confirmation
boundary and absence of checkpoints. The plan and three configs were copied
into A30's `incoming_h100_pressure_off_prep_v1` runtime directory and their
hashes and pressure flags were rechecked there.

This is preparation, not a pressure-off training or mechanism result. A later
comparison needs independently trained off parents, recalculated off-model
features and normalizers, and identical candidate identities and symbolic
labels in both arms as specified in the
[supervision protocol](../docs-conceptual/14_factor_consequence_supervision.md).

### Trainer-effective correction before pressure-off training

The running A1 seed-42 trainer config differed from its prepared config only
in `num_role_types: 4 -> 8`; its log recorded 32,601,689 parameters. The
prepared-config parity receipt above undercounted the models actually trained
by 64 parameters. No pressure-off training had started when this was found.
The waiting-only v1 H100 tmux queue was stopped and its status marked
`superseded`; the v1 plan and files remain as an audit trail.

`scripts/audit_grouped_pressure_effective_initialization.py` (SHA256
`ba15a561e964a6e8186d4c8daa9014d0513a65dd6a5214b829584401316fd5fb`)
verified the observed seed-42 expansion against the pinned trainer and role
inference sources, then constructed pressure-on/off models at the eight-role
shape for seeds 42–44. Its H100 receipt
`grouped_pressure_initialization_effective_audit_v2.json` has SHA256
`840f385122eccc1732cf1f8453d6eef9233581a1422a04eb0088a45e77f0a792`.
All three pairs have 98 identical initial state tensors and 32,601,689
parameters each. Seeds 43 and 44 are derived from the same pinned role
inference; their **actual** trainer-resolved configs must still be verified
after the on-parent runs finish.

`scripts/prepare_grouped_pressure_off_parents_v2.py` (SHA256
`523a1b8e22d51822bed87d41f87470f3e69f2340dc4f063ef31c19b955ced72b`)
created a superseding, still-untrained three-seed roster. Its plan SHA256 is
`8e161b8788582ea8aa0926d410d1262fa02123d41872ea037ba66c5bce17bae9`.
The configs retain the v1 prepared-construction hash for provenance but
separately bind the effective eight-role initialization hashes and expected
trainer-effective on/off model configurations. A30 received the v2 audit,
plan and configs in `incoming_h100_pressure_off_prep_v2`; their exact hashes
and the audit source binding were verified there.

`scripts/queue_grouped_pressure_off_parents.py` is staged as H100 runtime
`queue_grouped_pressure_off_parents_v2.py` (SHA256
`55f9dbe37932e02a594c437fb02066c6702c71ced189cba8e3ce3dff612a915a`).
Its real preflight passed, and detached tmux `grouped-pressure-off-parents-v2`
was verified live at 21:03 UTC, waiting for the primary H100 full-seed release
to complete. Before any off GPU work, the queue must verify all three actual
pressure-on parent completion receipts and their trainer-effective model
config hashes against the corrected audit. It then trains the off parents
sequentially and verifies each effective config, checkpoint and log receipt.
Two local tests exercise the acceptance of eight-role actual parents and
rejection of an unexpanded seed-43 parent. No off parent was training when
the v2 queue was launched.

### Fixed-candidate pressure-off feature extraction

`scripts/recode_grouped_pressure_off_cache.py` (SHA256
`4e83b00c10081e7b3ae9a3be61b3f5685c96346b3a51c16b12b1e786c8a80da6`)
is staged in both isolated runtimes. It verifies the completed source cache,
the independently trained pressure-off parent receipt, and the original
pressure-on parent hash, then reloads the identical A1 graph rows. It replaces
only A1 factor states, graph embedding, input-embedding factor metadata,
six-slot edit embedding, proposal scores, and existing post-head logits with
outputs from the pressure-off parent. It preserves candidate slots and order,
B0 features, factor identities, symbolic outcomes, validator events, fidelity,
and applicability fields. Per-chunk receipts bind a hash of every fixed field;
new train/validation manifests bind the source cache, off parent, recoder,
and extraction arithmetic. The two splits share one derived root contract.

The recoder does not run validators or propose new actions. Its explicit
candidate-pool provenance records that the original pool includes pressure-on
A1 proposals, so the resulting comparison remains conditional on that pool.
Two H100 unit checks passed for fixed-field change detection and rejection of
a tampered source chunk; a real grouped two-row cache passed source-contract and
fixed-field hashing checks. A separate smoke on the grouped cache's graph
selection verified the A1 sample receipt and row identity digest. GPU feature
extraction awaits completed off parents and the primary full caches. It has
not produced off-pressure cache results.

An A30 CPU engineering smoke loaded two real grouped profile training rows,
their checksum-verified A1 graph shard, and the completed seed-42 on parent.
It disabled pressure only in memory, ran the off-feature extraction path, and
confirmed unchanged candidate outcomes and symbolic row summary. The result
had 109 factor states of width 400 and eight candidate edit vectors of width
400, with a fixed-field SHA256 receipt. This validates the recoder's feature
path on actual graph structure; a post-training toggle is not an independently
trained off-parent result and was not entered into the research comparison.

The off-parent joint trainer is staged on H100 as
`train_joint_consequence_pressure_off_parent_v1.py` (SHA256
`2189a6d08a684bdc4fe71457175c9aef0020f7cea1adae051092896837c9b045`).
It accepts an independently trained A1 parent whose pressure pathway is
already disabled when `--pressure-mode off` is requested, and records the
parent's loaded pressure state. The earlier post-training toggle diagnostic
still works. Its focused H100 mode check passed. The primary campaign's frozen
trainer copy and source hash remain unchanged. The off joint trainer has not
started; it needs derived caches and a matching off-arm head first.

`scripts/transfer_grouped_pressure_off_parent.py` (SHA256
`931d48d0e59665fd0805740bab44718b6d62dc2ad4807ca5b79ecb84a5a1fad4`)
uses the existing restricted H100-to-A30 rsync route to send the verified
seed-42 off-parent artifacts, training log, exit code, plan, audit, and queue
receipt. It sends a file-hash manifest last. A30 independently verifies that
manifest and the training receipt before publishing an import receipt. Both
host preflights and a local tampered-checkpoint rejection test passed. Detached
tmux sessions `grouped-pressure-off-export` on H100 and
`grouped-pressure-off-import` on A30 were verified live at 21:34 UTC, in
`waiting_for_off_parent_queue` and `waiting_for_manifest` states respectively.

`scripts/evaluate_grouped_pressure_off_a1.py` (SHA256
`d681f449339f7721d99691236cb4d5598ab2ad07281ef5373f3a378ce0cd1915`)
replays the off-arm A1 joint checkpoint over the complete grouped selection
cache. `scripts/compare_grouped_pressure_control.py` (SHA256
`5a635f0ba851f748844e8637f0fd7a6d546569eb130d2dfb6077f78a2fb74e67`)
verifies the original pressure-on replay and new off replay, parent training
settings, source identities, selection rules, and source cache manifest. It
uses the existing subject-paired bootstrap helper for event, ordinary, and
aggregate contrasts. The two new tools are staged on both VMs; H100 imports
against the frozen staged paired helpers passed. A local mismatch test rejects
an off parent with a changed hidden width.

`scripts/queue_grouped_pressure_off_consequence.py` (SHA256
`b376c304baa95f478a3b626237197c151858ddaf303c1c36cabf717c20b2ff32`)
is live as `grouped-pressure-off-consequence-a30` and
`grouped-pressure-off-consequence-h100` in detached tmux. Both source/hash
preflights passed, and their 21:44 UTC status receipts were
`waiting_for_prerequisites`. After the frozen primary release and independent
off parents are verified, A30 runs off seed 42 and H100 runs off seeds 43–44.
For each seed, the durable runner will recode train and validation features
without validator calls, fit an off-arm head, train the matched joint model,
replay all 15,659 selection rows, and save the subject-paired on/off analysis.
The same frozen primary recipe fixes the head and joint schedules and 40 GiB
free-space floor. One local test checked the seed-43 fixed-pool job and matched
optimization arguments. No off consequence seed has begun; H100-to-A30 result
consolidation is described below.

`scripts/transfer_grouped_pressure_off_results.py` (SHA256
`564afed8ae42c05549a04a4fff21ccbe54d8c7ba1f748c90e4f71f153caa7f4d`)
will send completed H100 off-parent runs for seeds 43–44, their full non-cache
head/joint/replay results, comparison files, logs, plans and runner ledgers to
A30. It leaves the bulk fixed-candidate caches on H100 and sends a file-hash
manifest last over the restricted rsync route. A30 independently verifies the
manifest, parent receipts, runner ledgers and comparison results before
publishing its import receipt. Both host preflights and a local rejection test
for an incomplete result file passed. Detached tmux
`grouped-pressure-off-results-export` and
`grouped-pressure-off-results-import` were verified live at 21:49 UTC in
`waiting_for_off_results` and `waiting_for_manifest` states.

`scripts/summarize_grouped_pressure_control.py` (SHA256
`4d799a1c3d0efc888a474b1b43407e9c8c7136f9951c3aae8898d279c384a3ec`)
waits on A30's local seed and the verified H100 import. It checks each
15,659-row paired comparison, matching subject/role identities across seeds,
the event and ordinary cohort sizes, per-seed hashes and source receipts.
For each metric it reports the three individual on-minus-off estimates and
subject-paired intervals, the arithmetic mean and range of seed deltas, and
how many seeds favor pressure-on in the metric's declared direction. It does
not open confirmation data or manufacture a significance claim from three
seeds. The local summary test and live A30 preflight passed. Detached tmux
`grouped-pressure-three-seed-summary` was verified live at 21:52 UTC in
`waiting_for_prerequisites` state. No result summary exists yet.

### Grouped frozen-head role diagnostic after the profile gate

The seed-42 grouped engineering pilot completed on 29 September, and its
readiness audit returned `ready_for_recipe` with both joint-training stability
flags true. The resulting frozen full-development recipe has SHA256
`5d34e57dfc5e496da45dfa0604f57ccec929f3481a6a0d1485d49f9099a6fbcb`.
The new, read-only `scripts/analyze_grouped_profile_head_roles.py` checks the
saved head-prediction hashes, cache receipts, and selection Parquet identities,
then applies the same canonical-subject paired bootstrap used by the later
full-seed comparison. Its A30 runtime copy has SHA256
`4b9426aeb00f434e91ad356705a1592c0dddf3f56a5cc317e0b9b5d408b3d4b6`;
the completed JSON diagnostic is
`grouped_profile_head_role_diagnostic_v1.json` (SHA256
`febee2a53605933e0ea06df4ca0ecc95161feed250387bec44ffb9db306b5a82`).
The A1 and B0 learned heads contain 998,790 and 999,235 parameters,
respectively.

| Profile selection scope | Rows / subjects | A1 vs B0 known-outcome contrast | A1 vs B0 EPPF | A1 vs B0 risk regret |
| --- | ---: | ---: | ---: | ---: |
| All | 921 / 883 | 0.869 vs 0.754 | 0.722 vs 0.547 | 0.237 vs 0.411 |
| Grouped event | 95 / 95 | 0.512 vs 0.600 | 0.032 vs 0.179 | 0.901 vs 0.755 |
| Ordinary | 826 / 788 | 0.910 vs 0.772 | 0.801 vs 0.590 | 0.161 vs 0.371 |

For the event rows, the paired A1-minus-B0 EPPF difference is -0.147
(2,000-draw canonical-subject 95% interval [-0.221, -0.084]); the regret
difference is +0.145 ([+0.082, +0.216], where lower is better). All 95 event
pools have a primary-safe candidate, but the frozen heads select one in only
3 A1 and 17 B0 rows. A1's all-row checkability-loss rate is 166/32,265
versus B0's 106/32,265; its paired interval includes zero. These are
single-seed frozen-head **development profile** diagnostics. The ordinary-row
gain must not be mistaken for a grouped-event gain; neither the joint model
nor the three full seeds are represented by this table.

The separately completed two-epoch **joint** profile replay over the same
921 rows is saved in `grouped_profile_pilot_seed42_v1/replay_all/paired_subject_analysis_v2.json`
(SHA256 `30c89092d661a16e7983e5e627053b51d49eff08d82afcd9f36088f4b363d6ce`).
Joint A1 improves overall EPPF (0.757 vs 0.642 for B0) and lowers the
overall checkability-loss rate (0.00118 vs 0.00459), yet the grouped event
remains adverse: event EPPF is 6/95 vs 13/95, and event risk regret is 0.870
vs 0.796 (paired A1-minus-B0 interval [+0.005, +0.147]). The event contrast
accuracy gap largely disappears (0.571 vs 0.561), so classification contrast
alone would conceal the remaining action-selection problem. This is still a
single-seed, small-profile development result; the released full campaign is
the planned next check.

`scripts/analyze_grouped_profile_event_feasibility.py` (A30 runtime SHA256
`287ac57e45058942da59e852381094d5b6c17923c58ba33788c0b69c9cad05f3`)
joins the receipt-verified profile cache, source Parquet and joint replay. Its
completed artifact `grouped_profile_event_feasibility_v1.json` has SHA256
`1869eec266c4f52ec2abc999f8ab47604c25669ede5afb232d3b5c68d507fabb`.
All 95 event pools contain a primary-safe action, and **92** contain one that
also preserves the base. Of the 95 paired choices, both arms obtain EPPF on
3 rows, B0 alone on 10, A1 alone on 3, and neither on 79. The 100 training
`conflictWith` profile rows have mean 78.7 factors and 29.7% unknown
candidate/factor labels; the 95 event rows have mean 80.3 factors and 30.6%
unknown labels. Those means do not show a large factor-count or unknown-rate
shift, but the factor-count distributions and interaction semantics can still
differ. The result leaves action ranking or consequence generalization as a
live question for the full three-seed run.

### H100 full-release coordinator recovery

The verified gate reached H100 and A30 began full seed 42. H100's original
release then stopped before preparing seed 43: its queue incorrectly required
the completed B0-import tmux session to remain live while it waited for the
still-running A1 parent. The B0 transfer receipts for all three seeds were
already complete. This was a coordinator wait-condition error, not a training
failure. A regression test now covers the case of a completed transfer and
an unfinished local parent.

The repaired coordinator is staged only as H100 runtime
`queue_grouped_full_seeds_recovery_v2.py` (SHA256
`3a58e4b4de933e444500e5f7c29bbc5ed9dea139509e9ab758142e3e1de5da69`).
It waits for the parent queue independently and checks a transfer watcher only
when the corresponding transfer receipt is absent. The recovery controller
`recover_grouped_full_h100_release_v1.py` (SHA256
`bbf19b79bd9b28dd7c75b3b1d410eaa9978e7be66f47e403af265485aeafb339`)
verified the unchanged Git checkout, frozen recipe and gate, and exact known
failure. It preserved the original failed release, queue and log with manifest
SHA256 `b9f3e352db2c4ae2caaa89d17d702d06fa3f97c5c32072a3890645178087d141`.
The failed pressure-dependent watcher statuses/logs were likewise preserved
under `recovery_h100_v1/dependent_failures` (manifest SHA256
`ad19b5a564219bf740bf9120c9dbed9136ce51eb921531469510e21f95d14e56`).

At 22:31 UTC, the repaired H100 queue was live in tmux
`grouped-full-h100-release`, waiting for A1 parent seed 43. The pressure-off
parent, parent export, consequence, and result export sessions were restarted
and verified in their corresponding waiting states. No H100 full-seed plan or
scientific job had started before recovery, and this coordinator fix changes
none of the frozen candidate, model, training, replay, or comparison commands.
The H100 release remains incomplete until seeds 43 and 44 finish and their
transfer manifests pass verification.

### Full-cache representation-collision spot check

The A30 seed-42 full **training** cache completed 10,000 rows at 22:55 UTC.
Its receipt-bound summary reports two exact ordered
graph-input/candidate/factor-index keys with conflicting symbolic outcome
labels **within chunks**. Both occurred in `chunk-00026.json` of the
`itemRequiresStatement` family; an earlier check of the first 59 chunks
(7,552 rows) found contiguous coverage and one split-manifest hash. The
summary's count excludes cross-chunk and train/validation pairs, so it is
not a full-population collision rate.

Inspection of the two underlying rows (`source_index` 712615 and 719277)
shows different raw subjects and objects but the same saved graph-input
SHA256. All four raw terms map to the threshold-100 encoder's unknown input
feature ID 7. Their symbolic evaluator retains the distinct semantic IDs:
for the same focus-deletion candidate, factor indices 5 and 7 have opposite
`satisfied`/`unknown` outcomes across the two rows. Thus these two label
conflicts are explainable by input-feature aliasing; they do not by themselves
show incorrect validator labels. They also demonstrate a real ceiling on
predicting every symbolic outcome from this neural representation. The frozen
three-seed recipe remains unchanged. Check the completed cache summaries and
cross-chunk duplicates before interpreting any factor-supervision ceiling.

`scripts/audit_grouped_cache_input_collisions.py` (A30 runtime SHA256
`7299155245c42e220acfe7f5c56d12f9d96f5b2d4c04eca87db6a322e6b83df9`)
uses the existing cache reader's chunk-hash and identity checks, then scans
repeated exact graph inputs across train, validation and chunk boundaries.
Its completed pilot-cache smoke audit
`grouped_profile_cache_input_collision_audit_v1.json` has SHA256
`4ab4c017494c6889f4f0ea36c8dc71d81d58b15915ebac9e9a6e3028c7a77195`:
among 1,000 training and 921 validation pilot rows, 88 graph inputs repeat,
but no common candidate/factor key has conflicting labels. This validates
the audit on a completed cache. A30's full seed-42 validation cache finished
15,659 rows in 123 chunks by 23:34 UTC; its completion summary has SHA256
`5943605c68727ec29eab291b97e55b8cc556106f7ae444d088adf8253ef92ce7`.
It reports 420,600 of 942,821 factor instances with candidate-label
variation and zero **within-chunk** exact-input label collisions. The full
training summary has SHA256
`3e14701e78db568101c28c0456953bb5c7783eef7555dc2938d7c159c1f68959`.
The cross-chunk/full-split audit still waits for the complete eight-job
seed-42 runner so it does not compete with head or joint training.

`scripts/queue_grouped_cache_input_audit.py` (A30 runtime SHA256
`18cdaf1704403c9d9055f38d6b87fb5918f0fd05b03e483468c99f1aca9fb0c9`)
waits for the frozen A30 seed-42 runner's complete eight-job receipt before
running that audit. It verifies the unchanged source and plan, checks both
cache extraction contracts, and uses a symlink view of the separate train/val
cache roots without copying their tensor chunks. The read-only preflight
passed; detached tmux `grouped-full-seed42-cache-audit` and its Python
process were verified live at 23:00 UTC, with status
`waiting_for_runner`. Its eventual output and SHA256 will be recorded in
`seed42/cache_collision_audit_queue_status_v1.json`.

### Grouped focus-predicate feature coverage

`scripts/analyze_grouped_predicate_coverage.py` was staged as A30 runtime
`analyze_grouped_predicate_coverage_v1.py` (SHA256
`15d06c8ddceb28006272d3e1c2861156e8a3d4d9dcee11e811efd3e0eca50e64`).
It reads only the grouped training and checkpoint-selection Parquet roles,
the threshold-100 identity encoder and the receipt-verified, paired 921-row
joint-profile replay. It checks source-row identities and the saved profile
cache/replay provenance before stratifying the inspected grouped-event choices.
The completed `grouped_predicate_coverage_diagnostic_v1.json` has SHA256
`04a3afdb1b5bce2ff0cdc77f0ff46cc28c17c07adbac38348551cbe6423a9413`.
It reports the unknown input feature ID 7, per-role primary-`conflictWith`
feature counts and the known/unknown focus-predicate pilot choice metrics.
The research interpretation and post-result limitation are in the
[pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md).

### Full grouped seed-42 A1 consequence head

On 30 September 2026 at 00:58 UTC, the A30 full seed-42 runner completed
`head_a1` and automatically started `head_b0`. The A1 head stopped after
10 epochs with patience four and selected epoch 6 by validation macro-family
NLL (`0.2421505196598508`). Its `status.json` records SHA256
`5e12a7b32715a29f7e0e28308d011e68b4b08419df674c7e734fb40bf9f08de2`
for `best.pt`, `84be98752b7df842cf2d9c655e031317e5719fddb1b788d5661d33dcce725fc7`
for `summary.json`, and
`3c9ba682d584079f18e683b9227ee84c73a1cd9bc45df6462f3d100de1783e8c`
for `validation_rows.jsonl`. These three hashes were checked against the
files on A30. Each of the six summary methods covers all 15,659 grouped
checkpoint-selection rows.

At the `0.05` B0 proposal-prior coefficient, the selected learned head has
EPPF `0.6570662238968006` and candidate regret `0.3049403687733442`.
Its prior-weight-independent known-contrast accuracy is `0.8569310010147181`.
The existing A1 binary head
has EPPF `0.5215531004534134` and regret `0.44188974257194`; the
training-family class-prior control has EPPF `0.5224471549907401` and regret
`0.44055416229537187`. The exact-symbolic finite-pool control reaches EPPF
`0.8983332268982693` at that prior coefficient. These are development-set,
shared-candidate-pool diagnostics. At this stage the equally
consequence-supervised B0 head, joint models, paired replay, and three-seed
comparison had not yet completed, so it could not establish an A1
architectural benefit.

The B0 head began immediately afterward. Its saved configuration and the A1
configuration match on seed 42, all 79 training and 123 validation cache chunk
hashes, both cache manifests, dropout, batch size, optimizer settings,
checkpoint selection, risk contract, and the one-million-parameter cap. The
model-specific input dimensions differ by design; their fitted head sizes are
998,790 parameters for A1 and 999,235 for B0. This verifies that the two
heads receive the same symbolic candidate-outcome supervision and a closely
matched parameter budget.

The full A1 head's aggregate selection score masks a large role difference.
An exploratory role audit used the frozen selection Parquet (SHA256
`35b7d477872f04c8b705555b59e4e27307e6be7dabdc664c6656687b63a3b3f9`),
the seed-42 validation-cache manifest (SHA256
`4366ff466de0672b4c9e4ebe4314ddca80849738d62b0544da095e7eb17daa4b`),
and the A1 `validation_rows.jsonl` hash above. For each `learned` row, its
`split_row_index` and source key, index, and family matched the Parquet before
joining `grouped_partition_role`; the counts were 7,510 `selection_event` and
8,149 `selection_ordinary` rows. At the `0.05` prior coefficient, event EPPF was
`0.3474034620505992`, mean candidate regret `0.591729873273467`, and
checkability loss `0.011057474997896517`. The corresponding ordinary figures
were `0.9424469260031906`, `0.04063932830262104`, and
`0.003515281351340408`. EPPF and regret are row means; checkability loss is
the sum of lost-checkable factors divided by the sum of pre-checkable factors.
Known-contrast row means over the 7,507 informative event and 8,147 informative
ordinary rows were `0.7789971432675935` and `0.928742645805153`.
For context on the same rows and candidate pool, the existing A1 binary head
had event EPPF `0.09866844207723036`; the exact-symbolic finite-pool control
had event EPPF `0.8237017310252996`. This is a development-set diagnostic,
not an event-specific A1/B0 result: the B0 consequence head was still training
when it was calculated, and the full joint replay gate remains pending.
The read-only `scripts/audit_grouped_head_roles.py` (SHA256
`7738f3f6ffccd28c982ff9c1ef3f504a9172be493911f12ea34dcec3515b6a23`)
reproduces the role audit from the selected checkpoint's hashed summary and
row file, verifies all learned-row identities against the cache-bound Parquet,
and reconciles the pooled metrics to `summary.json`. It audits either B0
proposal-prior coefficient `0.0` or `0.05`. Its seed-42 A1 outputs
`role_audit_prior0_v2.json` and `role_audit_prior005_v2.json` have respective
SHA256 values `3cc1eea9b27709af3b6140d3177a1709bc93d61d25011a366423a8aa5533abf1`
and `0a33cf12b6f91d3b005e6521a67910061dacf7cce27063008d118d5821eb9ed9`.
The source-identical V2 audit script was staged on both VMs. The earlier V1
audit output remains as a draft receipt, but its `base_preservation_penalty`
metadata key mislabeled the `0.05` B0 prior weight; the calculated metrics
were unaffected. Base disappearance has its own fixed term in candidate risk.
These audit scripts do not select checkpoints or alter the frozen recipe.

### Full grouped seed-42 paired consequence heads

The A30 runner completed `head_b0` on 30 September 2026 at 02:07 UTC after
11 epochs and patience four, selecting epoch 7 by the frozen validation
macro-family NLL (`0.2860524802200351`). The completed B0 `status.json`
records SHA256 `36bf80f7f3ab0111145ec19865f821202cf07adbb238f6cf4799ab680616d4a4`
for `best.pt`, `17f3ea23a7fbf7f9e5693fe719aaa16b06c9c62ec23e96494acfcaa3c43a16dc`
for `summary.json`, and
`21c546921090f69c7ba7806b99b3abebd8f2bfb726f35b051aab111955653452`
for `validation_rows.jsonl`; all three file hashes matched. The B0
`role_audit_prior0_v2.json` and `role_audit_prior005_v2.json` hashes are
`9c9a6725f35dde8b4af486f0e7e9e33199aad8c3bdc82253625edb9cbe8ebc0b`
and `59ea8836a1b601f7a86a8d62db456a8befc8233b15234716f98a4ba3b9936d8f`.
Both head audits reconcile their 15,659 learned rows to their saved aggregate
summaries. A pairwise pass additionally checked identical train/validation
cache provenance and paths, seed, head schedule, optimizer/risk settings,
row identities, candidate counts, unknown-pair counts, and exact-symbolic
finite-pool control rows.

At the `0.05` B0 proposal-prior coefficient, the completed heads have:

| Selection role | Head | Known-contrast row mean | EPPF | Mean candidate regret | Checkability loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Event (7,510 rows) | A1 | 0.778997 | 0.347403 | 0.591730 | 0.011057 |
| Event (7,510 rows) | B0 | 0.576527 | 0.106125 | 0.825541 | 0.001266 |
| Ordinary (8,149 rows) | A1 | 0.928743 | 0.942447 | 0.040639 | 0.003515 |
| Ordinary (8,149 rows) | B0 | 0.867798 | 0.911277 | 0.070325 | 0.002963 |

On the event rows, A1 minus B0 is `+0.2024705960` in known contrast and
`+0.2412782956` in EPPF, with a `28.322%` relative reduction in candidate
regret. The same comparison has **worse** checkability loss for A1: `5,651`
of `511,057` pre-checkable factors versus B0's `647` of `511,057`, an
absolute rate increase of `0.0097914714`. The paired event EPPF table has
775 rows fixed by both, 1,834 by A1 only, 22 by B0 only, and 4,879 by
neither. Grouping those rows by the frozen canonical subject gives 6,402
subjects: A1 has more EPPF rows in 1,767 subjects, B0 in 11, and 4,624 tie.
This is a one-seed exploratory **head-stage** result. The paired joint
training/replay, three-seed bootstrap summary, and pressure-off control are
still needed before testing the declared gate or attributing the difference
to factor-message pathways rather than factor supervision or other A1 features.

The staged joint trainer and planned full replay use the **`0.0` B0
proposal-prior coefficient** for action selection. The V2 audits therefore
also evaluated both completed heads at `0.0` without retraining or changing
checkpoints. On event rows, A1/B0 EPPF was `0.435419/0.126631`, mean regret
`0.507997/0.806216`, and checkability loss `0.018411/0.003673`.
The paired event EPPF table at `0.0` has 729 rows fixed by both, 2,541 by
A1 only, 222 by B0 only, and 4,018 by neither. On ordinary rows, A1/B0 EPPF
was `0.884526/0.737759`, regret `0.097436/0.243739`, and checkability loss
`0.002312/0.002882`. The event gain is larger under this selection rule,
but so is A1's event checkability cost. This remains a frozen-head diagnostic;
the paired joint checkpoints have completed, but the full replay has not.

### Development head checkability-loss decomposition

The read-only `scripts/analyze_grouped_head_checkability.py` (SHA256
`f891101f92b0cc7d93de1596503644d0d4d939153606f65580f04c4599c2267f`)
verified the frozen selection Parquet, both completed head row-file hashes,
and every selected row identity before decomposing the `0.0`-prior head
diagnostic. Its A30 seed-42 output
`.runtime/factor-consequence-20260928/head_checkability_seed42_v1.json` has
SHA256 `1b355bae7042cc3e95d99a6c25b6515b50dbe6c00ce2be646aad4b3911a4e826`.
On the 7,510 event rows, A1 lost checkability in 2,148 rows (9,409 factor
events), versus B0 in 484 rows (1,877 factor events). A1's selected action
already attained the minimum *frozen candidate risk* in 2,116 of its 2,148
loss rows; B0 did so in 461 of 484. Of 1,868 rows where A1 alone lost
checkability, 1,846 were A1 minimum-risk selections. The exact-symbolic pool
selector also lost checkability on 1,852 of those 1,868 rows, though its one
selected minimizer does not reveal whether an equal-risk safe candidate was
available. Only four of those rows had a checkability-safe EPPF choice from
that exact-symbolic selector.

Literal zero-risk choices account for 279 of A1's 9,409 lost factors and 43
of B0's 1,877. Their difference (236) is small relative to the total event
loss gap (7,532 factor events), but positive-risk selections can also lose
pre-violated factors without an explicit penalty. The zero-risk count therefore
does not measure the entire effect of that omission. The frozen risk objective
can prefer repairs that sacrifice checkability while improving primary
satisfaction or already-satisfied secondary factors. The candidate-by-candidate
audit below resolves support and equal-risk alternatives within this fixed
pool. These remain one-seed head diagnostics, not the joint three-seed gate or
a causal test of factor-message pathways.

### Full fixed-pool support behind event checkability losses

The read-only `scripts/audit_grouped_head_pool_support.py` (SHA256
`f857f1b39cf94eba674efb3a0fad0d8cc4f0d34397d1821a5c969ff99a26f1a4`)
completed on A30 with exit code zero. It verified the frozen selection Parquet,
both head row receipts and identities, every validation cache chunk through
the canonical `Cache` loader, and each selected action against the cached
candidate outcomes and frozen risk calculation. The result is
`.runtime/factor-consequence-20260928/head_pool_support_seed42_v1.json`
(SHA256 `763d0e9c5f554939d7c983cab69b9867ec52663243bfb903172481157f35fb04`;
cache provenance digest
`b47390ca1f135bb936b45a4029dc62452dea788c0cb9f84df7eb92d764397da6`).

On 7,510 event rows, the eight-candidate pool contains an evidence-preserving
primary fix on 7,252 rows, a fix with **no lost checkability** on 1,679, and
one with neither lost checkability nor secondary regression on 1,094. Every
row with a checkability-safe fix has one at the minimum frozen candidate risk.
Among the 1,868 rows where A1 alone lost checkability, only **four** have a
checkability-safe evidence-preserving fix in the same pool, and only three
have one with no secondary regression. All four safe fixes are available at
minimum risk. Thus a better ranking or tie-break rule over this fixed pool
could remove the measured loss while retaining an evidence-preserving primary
fix on at most four of those 1,868 rows; it cannot resolve the bulk of this
specific head-stage
tradeoff without new candidates.

The audit decomposes A1's 9,409 event lost-checkability factor events into
7,219 that were satisfied before the edit and 2,190 that were violated.
For B0 the corresponding counts are 1,536 and 341 of 1,877. On A1-only
loss rows, 6,561 of 8,645 lost factors were previously satisfied and 2,084
were previously violated. The unpenalized pre-violated-factor case is therefore
a minority of the observed factor losses, although this decomposition alone
does not estimate its causal contribution to selected actions. The support
ceiling is specific to the frozen eight-candidate development pool; it says
nothing about edits that were never proposed. This remains a one-seed head
diagnostic, separate from the joint three-seed gate and sealed confirmation.

### A30 joint A1 seed 42 completed

The A30 full-seed runner completed `joint_a1` on 30 September 2026 at
06:50:41 UTC after all eight planned epochs. Validation macro-family NLL
selected epoch 7 (`0.10669787833594264`); epoch 8 had NLL
`0.11337997204450911`. The runner's artifact receipt independently matched
the SHA256 and size of `joint_a1/best.pt` (`51de0c034ceadd476f119c32e9d7f68c061a4c95a66e19df463655e3b2f8fc4f`,
363,075,643 bytes), `config.json`, `learning_curve.json`, and `status.json`.
The runner automatically started `joint_b0` at 06:50:42 UTC. These NLL values
come from the capped checkpoint-selection validation subset; they do not
replace the full 15,659-row paired replay or the three-seed gate.
The first joint-training graph recorded nonzero gradient norms for the A1
factor executors (`3.1149`) and each of the three pressure roles (`0.0446`,
`0.0931`, `0.0036`). This checks that the intended pathways participated in
optimization; it does not isolate their contribution to the final result.

### A30 joint B0 seed 42 completed; full replay started

The A30 runner completed `joint_b0` on 30 September 2026 at 08:35:28 UTC
after eight epochs. Validation macro-family NLL selected epoch 7
(`0.10925247005815804`), compared with A1's selected epoch-7 NLL
`0.10669787833594264` on the same capped checkpoint-selection protocol.
These are checkpoint-selection figures, not full replay outcomes. The runner's
artifact receipt matched the SHA256 and size of `joint_b0/best.pt`
(`fe08c9a604e65d78b34ed3e803027474b98f3b627e5a607541b4e3575da9e4ad`,
101,461,481 bytes), `config.json`, `learning_curve.json`, and `status.json`.
The runner automatically started `replay_all` at 08:35:29 UTC with both
selected joint checkpoints. Its full 15,659-row paired result and subject-
grouped comparison remain pending.

### Grouped parent seed 43 collected from H100

H100 completed the seed-43 A1 parent after 20 epochs with early stopping and
selected epoch 12 by validation loss (`0.7166972673444031`). That selected
checkpoint has all-six edit accuracy `54.27549651957341%` on the grouped
checkpoint-selection split. The matched B0 parent selected epoch 3 after
11 completed epochs, with validation loss `0.8004925159196362` and all-six
accuracy `51.0952168082253%`. These parent figures include A1's additional
factor supervision and are not an isolated factor-message effect.

H100's A1 seed-43 checkpoint SHA256 is
`c781b723f25d22facb4ed8ad889d52eff98bd90bdb59ff96eac95e927ac74c44`;
the export-manifest SHA256 is
`76a774b9813f918c0fa074f4b3ab552b1fee4423260b2891d999d6d373b16f33`.
A30 independently hashed the imported checkpoint to the same value and wrote
verified collection receipt `collection_a1_seed43.json` (SHA256
`1625e9a41fc2ef5157cbc8ee2d9821ebb94716ae44f02a9fb50246b0bbba1941`).
The A30 collector is waiting for seed 44, while H100 trains its A1 parent.

### A30 full joint seed-42 replay and paired comparison completed

The frozen A30 runner finished all eight seed-42 jobs at 09:20:42 UTC on
30 September 2026. The complete CUDA replay used both selected joint
checkpoints on the same 15,659 grouped selection rows (7,510 event and 8,149
ordinary). Its seven provenance/metric/row/role artifacts and replay status
passed independent SHA256 checks. The subsequent 2,000-draw comparison is
`grouped_full_consequence_v1/seed42/replay_all/paired_subject_analysis_v2.json`
(SHA256 `e00dfcec30328ce8d1a9c9e8e9c63491ae4679e88aed88da1f48ae01a63cf754`,
14,862 bytes), matching the `compare` runner receipt. The comparison groups
rows by canonical subject, preserves role and primary-family strata, and
reports 6,402 event and 7,104 ordinary subject groups. Both arms preserve
base evidence on every replay row.

| Grouped event metric | A1 | B0 | A1 minus B0, 95% paired-subject interval |
| --- | ---: | ---: | ---: |
| Known-contrast accuracy | 0.719335 | 0.656640 | +0.062695 [+0.056383, +0.068465] |
| Evidence-preserving primary fix (EPPF) | 0.399201 | 0.140746 | +0.258455 [+0.245099, +0.270611] |
| Candidate regret (lower is better) | 0.542462 | 0.791339 | -0.248877 [-0.260666, -0.235832] |
| Checkability-loss rate (lower is better) | 0.021657 | 0.002352 | +0.019305 [+0.018265, +0.020450] |
| Historical-fidelity micro-F1 | 0.309182 | 0.116012 | +0.193170 [+0.180901, +0.205180] |

Event EPPF and contrast improve, and event regret falls by 31.45% relative
to B0. The adverse checkability difference is 1.93 percentage points; it
violates the no-worse-checkability direction of the declared development
gate for this seed. The interval quantifies uncertainty across grouped
selection subjects conditional on these trained checkpoints, not training-
seed variation. Historical imitation also improves, so this seed does not
support the originally hoped worse-imitation/better-symbolic contrast.

On ordinary rows, EPPF is 0.914591 for A1 versus 0.892011 for B0 (paired
delta +0.022579, interval [+0.016546, +0.028527]); regret is 0.067466
versus 0.089220 (delta -0.021754, interval [-0.027668, -0.015744]).
Ordinary checkability loss is 0.002628 versus 0.002661 (delta -0.000033,
interval [-0.000620, +0.000491]), so there is no resolved ordinary
checkability difference. A1 ordinary secondary-regression rate is worse:
0.006341 versus 0.001898 (delta +0.004443, interval [+0.003182,
+0.005787]). The full three-seed joint gate and matched pressure-off
pathway controls remain pending. The sealed confirmation cohort remains
unopened.

### Full seed-42 saved-input label-collision audit

The read-only cache audit completed at 09:31:36 UTC on 30 September 2026.
Its output `grouped_full_consequence_v1/seed42/cache_collision_audit_v1.json`
has SHA256 `344054501040052a9efb51e36c9374daae6e233c8a8f17ce47adedd75c614b2e`,
matching the queue receipt. It inspected all 10,000 training and 15,659
selection-cache rows and their saved ordered neural input hashes. Of 18,910
distinct input hashes, 1,515 repeat; 3,822 training and 4,442 selection
rows share an input hash with another row. Across 404,759 observed
candidate/factor keys on repeated inputs, 48 keys have conflicting symbolic
outcome labels for the same saved input, factor position, and six-slot
candidate. Six conflicting keys are in the `type` family and 42 are in
ordinary families (`inverse` 2, `itemRequiresStatement` 30, `single` 8,
`valueRequiresStatement` 2). The 48 include 16 with conflicts within
training, 19 within selection, and 42 across splits; these categories
overlap. Only two within-chunk collisions appeared in the original training
summaries, so the completed cross-chunk audit adds information.

These are exact equality checks on saved ordered model inputs. They show
that the representation aliases some symbolically distinct cases; they do
not imply erroneous validator labels or quantify the effect on the joint
result. They cannot detect collisions without repeated inputs, semantic
near-duplicates, or graph-isomorphic inputs with different ordering. This
diagnostic leaves the frozen campaign unchanged and motivates a later
representation/ID-coverage study if the three-seed pattern persists.

### Full joint seed-42 fixed-pool and safe-repair diagnostics

The read-only joint candidate-pool audit finished at 09:48:31 UTC with exit
code zero. `grouped_full_consequence_v1/seed42/joint_pool_support_v1.json`
has SHA256 `dcc9c542c313206ff762acff62c18f5305e65af28fff66255aaa865c9f5aff68`.
The analysis source SHA256 is
`fe0bcdb30064ae342cf0ab7dd9208556937df9c589fe9cd24f15e1c2b900441b`;
it reuses the previously audited fixed-pool arithmetic helper at SHA256
`f857f1b39cf94eba674efb3a0fad0d8cc4f0d34397d1821a5c969ff99a26f1a4`.
It verified the frozen source commit, selection Parquet, validation cache
manifest, complete replay status and provenance, both selected-row receipts,
all 15,659 row identities, selected candidate risks and outcomes, and all
7,510 event rows before reporting counts.

A1's joint policy loses checkability on 2,181 event rows (11,068 factor
events), versus B0 on 453 rows (1,202 factor events). A1 makes an
evidence-preserving primary fix on 2,150 of its loss rows. On 1,890 rows
where A1 alone loses checkability, it repairs on 1,865; only **eight** of
those 1,890 fixed eight-candidate pools contain any evidence-preserving
primary fix without checkability loss, and only six also avoid secondary
regression. All eight safe fixes have minimum frozen candidate risk. Across
the entire event cohort, 1,679 rows offer a checkability-safe primary fix
and 1,094 also avoid secondary regression. A reranker over the same pool
therefore cannot preserve a primary repair and eliminate checkability loss
on the other 1,882 A1-only-loss rows. This is a finite-pool support fact,
not a claim about possible edits that were never proposed.

A separate post-result metric asks how often a selected action *both*
repairs the primary constraint without deleting base evidence and preserves
checkability. The receipt-bound 2,000-draw subject-paired analysis is
`seed42/replay_all/exploratory_safe_repairs_v1.json` (SHA256
`4c657c09d7df37e992f3140ca159daa68b65bc6569b8ac329da0a54bcf4a1158`;
analysis-source SHA256
`b48a11c47b83c9099a7a820fa879dfa8077aad696d2bee7672171668c111e89d`).
A1 makes 848 such safe repairs (11.29% of event rows) versus B0's 613
(8.16%): A1-minus-B0 +3.13 percentage points, 95% paired-subject interval
[+2.39, +3.84] points. But A1 also makes 2,150 repairs with checkability
loss versus B0's 444; among each arm's own repairs, the loss fractions are
71.7% and 42.0% respectively. Thus A1 improves the *number* of safe
repairs while worsening the overall checkability-loss rate and repair
safety conditional on repair. This safe-repair readout was defined after
seeing seed 42 and is exploratory. It does not replace the declared
no-worse-checkability gate, the three-seed analysis, the pressure-off
mechanism test, or sealed confirmation.

### Exploratory predicted-checkability policy sweep on A30

With the frozen A30 seed-42 campaign complete and H100 still training its
seed-44 parent, A30 launched a separate read-only GPU replay at 10:15 UTC
on 30 September 2026 in detached tmux session
`grouped-checkability-sweep-42`. The staged
`sweep_grouped_checkability_policy_v1.py` has SHA256
`d409d6cd1f423ae4bcb86a5f8a96f2de5be85be1691d688530e41db982626917`.
It uses the same two selected joint checkpoints, the original eight
candidates and full grouped event selection rows, and the frozen evaluator,
trainer, cache, graph shards and role map. For each candidate it adds a
coefficient times the model's mean predicted **unknown** probability over
pre-edit known factors to the existing predicted candidate risk. The fixed
coefficient grid is `0, 0.5, 1, 2, 4, 8, 16`, with zero proposal prior.
Before recording a row, the coefficient-zero choice and symbolic outcomes
must match the completed original replay exactly for that source identity.
The output is isolated in
`.runtime/factor-consequence-20260928/exploratory_checkability_policy_seed42_v1`;
the main three-seed campaign and pressure-off controls are unchanged.

The sweep probes whether existing A1 factor-outcome predictions can move its
repair/checkability frontier when the selector explicitly charges predicted
loss of validator evidence. It also applies the identical policy to the
equally supervised B0. Any apparent best coefficient is selected after
inspecting seed-42 development results and cannot replace the frozen
development gate or be called confirmatory.

The sweep finished at 10:30:04 UTC with exit code zero. Every coefficient-
zero choice and symbolic outcome matched the saved seed-42 joint replay
row by row for both arms. Its status receipt records SHA256
`71076f4516e0d8b0bd46cb4bf4097a690d1b8069dbe9281c7d568b4658bb36fa`
for A1 rows, `d52ae9506d22800dbe955d853400ced68bc5e0bc55d50d18d891bf511b7c2a2e`
for B0 rows, and `1f226f541c709831f401fbd02a025ae57bf38b923f134310c681f0a998aac6b7`
for provenance. The separate 2,000-draw canonical-subject paired comparison
completed with exit code zero at
`.runtime/factor-consequence-20260928/exploratory_checkability_policy_seed42_v1_paired.json`
(SHA256 `37568e8f9a2a54a7aed12a7385eb42c761358d7ff24484c710c26b0122f23dfb`,
analysis-source SHA256
`088b7eea33c4895bc14deee7ed972ddb668faa4e79cfae5b612c135309487a71`).
It verified all sweep outputs, source replay receipts, exact row identities,
and 6,402 canonical event subject groups.

| Predicted-loss coefficient | A1 safe EPPF | B0 safe EPPF | A1 checkability loss | B0 checkability loss |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.11292 | 0.08162 | 0.02166 | 0.00235 |
| 0.5 | 0.09880 | 0.07337 | 0.01867 | 0.00111 |
| 1 | 0.08988 | 0.07071 | 0.01762 | 0.00087 |
| 2 | 0.07843 | 0.06471 | 0.01572 | 0.00074 |
| 4 | 0.05846 | 0.06205 | 0.01297 | 0.00059 |
| 8 | 0.04780 | 0.06245 | 0.01133 | 0.00057 |
| 16 | 0.03036 | 0.05912 | 0.01081 | 0.00058 |

At coefficient zero, the A1-minus-B0 safe-EPPF interval is [+0.02420,
+0.03831]. At coefficient four, it is [-0.00895, +0.00185], while the
checkability-loss difference is still +0.01238 (interval [+0.01168,
+0.01310]). Raising the simple predicted-unknown penalty reduces A1's
checkability loss, but also removes many of its safe repairs. Even at the
largest fixed coefficient, A1's loss rate remains 0.01081, above B0's
original 0.00235. The policy therefore does not remove the seed-42
checkability tradeoff or supply a new gate pass. This one-seed, post-result
development sensitivity cannot establish whether the bottleneck is
calibration, action-level supervision, candidate support, or a combination.

The receipt-bound selected-score diagnostic
`.runtime/factor-consequence-20260928/exploratory_checkability_policy_seed42_v1_selected_scores.json`
completed with SHA256
`e5ba4512ecfca4f16eb619895c66acd5bc74bf3c0705a5aaf8287ba838523cc4`
(analysis-source SHA256
`d15c288ab4a05a25b8b30f05a768f7c51541306045399041d950f67a4bfe8538`).
Its AUC implementation passed perfect/inverted/tied rank checks, and the
output verified the sweep status, provenance and both row-file hashes. For
**all selected event actions**, higher predicted unknown rate distinguishes
any actual checkability loss with AUC 0.664 for A1 and 0.708 for B0.
Conditioning on selected **primary repairs** reverses the A1 relation:
its 848 repairs without loss have mean predicted unknown rate 0.0943,
versus 0.0710 for its 2,150 repairs with loss (AUC 0.390). B0's 613 safe
repairs average 0.0239 versus 0.0528 for its 444 repairs with loss (AUC
0.633). This is a selected-action association, subject to selection bias.
It does not measure candidate-level discrimination within each eight-action
pool or establish that miscalibration caused the policy sweep result. It
motivates a direct candidate-level test of loss prediction *conditional on
repair*, using train-only validator supervision and the same targets and
candidate pools for A1 and B0.

### Conditional safe-repair support audit

The read-only fixed-pool audit
`.runtime/factor-consequence-20260928/grouped_conditional_repair_support_seed42_v1.json`
completed on A30 with exit code zero. Its receipt has SHA256
`c3ea9925ee5ab706ca849b67e0ed4abc144c99deb436f9e1a2708ea6fb681351`;
the staged analysis source has SHA256
`27b2ab40fa4756a928b55a8a048f258343c94ed13124ead00e7aa418ebfe164b`.
It verified matching A1/B0 cached sample manifests and selection identities,
then classified every cached candidate by evidence-preserving primary fix
and loss of a previously known factor.

| Cohort | Rows | Any safe repair | Any harmful repair | Both in same row |
| --- | ---: | ---: | ---: | ---: |
| Training `conflictWith` | 1,000 | 607 | 366 | 9 |
| Selection event | 7,510 | 1,679 | 5,597 | 24 |
| All training families | 10,000 | 8,316 | 622 | 108 |

The current eight-candidate pool supplies only nine **primary-`conflictWith`
training rows** in which a learner can directly compare a safe and harmful
primary repair for the *same input*. These are ordinary-subject training rows:
the frozen partition excludes every `conflictWith|type` event subject from
training. A binary candidate-outcome model can still learn from safe and
harmful repairs on different ordinary rows, but a within-row contrastive
objective for conditional repair safety has extremely sparse training support
and no direct event-interaction examples. A larger top-k from the same
proposal source does not by itself establish more
useful support; previously inspected expansion attempts rarely added safe
event actions. The next exploratory study should first improve and freeze
evidence-preserving proposals in the **training** cache, under a fixed
candidate/validator-call budget, then compare equally supervised A1 and B0
selectors on identical pools. The selection counts diagnose the current
development pool only and must not be used to construct training examples or
alter the ongoing three-seed gate.

The follow-up **training-only** proposal-shape audit
`.runtime/factor-consequence-20260928/grouped_repair_proposal_shapes_seed42_v1.json`
completed on A30 with exit code zero and receipt SHA256
`52a9ef4e2bbf6908a5b0367365f5a1e5b15ddc074ba105e14bd47958ccfade87`
(analysis-source SHA256
`6573eb900ac3737d7a36261596030a754a43ffd30bc2ea4645736d17f13f2b65`).
It verified the frozen cache receipts and matching A1/B0 training sample
manifests. Across the 1,000 cached training `conflictWith` rows, the 8,000
candidate slots contain 767 safe repairs, 447 repairs that lose checkability,
and 6,786 other actions. Safe repairs are 608 delete-only and 159 paired;
harmful repairs are 416 delete-only and 31 paired. Among the other actions,
1,170 are **partial** six-slot requests, comprising 824 from A1's proposal
stream and 346 from B0's. The credited safe repairs come 313 from the
deterministic stream, 206 from A1 and 248 from B0; source attribution uses
the frozen merge order, so duplicates credited to an earlier stream do not
establish unique causal contribution. This diagnostic supports a grammar-
validity and candidate-support study, but does not show that replacing partial
requests will produce new safe repairs. The earlier generic cap-80 and atomic
pair probes already found little new safe `conflictWith` support.

### Full grouped-event frozen-head repairability diagnostic

The separate A30 CPU probe
`.runtime/factor-consequence-20260928/grouped_event_repairability_head_seed42_v1`
completed with exit code zero. Its status receipt has SHA256
`2c6279ba0d873c744149deda234b1aeb3bd937aac251cc5e609bc89a417bb68c`,
provenance SHA256
`a6978e31980af29d2ae3df8edea0b82e21c815fd844dc54ffe1440f097aabec8`,
and staged analysis-source SHA256
`09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8`.
It reloads the completed seed-42 **frozen pre-joint consequence heads**,
verifies their checkpoint/statistics and shared cache receipts, and scores all
7,510 grouped event selection rows using the original eight candidates. The
candidate score is the minimum of predicted primary satisfaction and
predicted preservation of each other pre-edit known factor, with an exact
base-preservation mask applied equally to both arms. It uses no candidate
outcome label to compute a score, but the base mask is symbolic side
information. Validation-selected heads and this post-result score make the
readout exploratory.

| Seed-42 event readout | A1 | B0 |
| --- | ---: | ---: |
| Graph AUROC for whether any safe repair exists | 0.4141 | 0.4500 |
| Mean safe-versus-other candidate pair accuracy on 1,679 supported rows | 0.7420 | 0.6692 |
| Mean safe-versus-harmful-*repair* pair accuracy on 24 mixed rows | 0.7708 | 0.6250 |
| Safe action selected among 1,679 supported rows | 732 (43.6%) | 315 (18.8%) |
| Selected actions losing checkability, all 7,510 rows | 1,030 | 563 |

The 2,000-draw canonical-subject paired comparison
`.runtime/factor-consequence-20260928/grouped_event_repairability_head_seed42_v1_paired.json`
completed with exit code zero and SHA256
`1f39fb37206af928bb99f97a3814d0abce11dc569df6cb5d321b62c93f969c7e`
(analysis-source SHA256
`5c9157adea1a1702961fad09f83f75ab51393148a1c79d3e7d5cee6e00091fe5`).
It verified 6,402 subject groups and identical candidate labels across arms.
A1-minus-B0 safe-versus-other pair accuracy is +0.0728 with 95% paired
interval [+0.0611, +0.0850]; safe selection on supported rows is +0.2484
with interval [+0.2243, +0.2727]. The more specific 24-row safe-versus-
harmful-*repair* accuracy difference is +0.1458, but its interval
[-0.1200, +0.4063] includes zero. Graph repairability AUROC is **lower** for
A1 by 0.0359 (interval [-0.0547, -0.0168]); both arms are below 0.5 for this
raw graph score. A1 also selects checkability-losing actions on 13.72% of
event rows versus B0's 7.50%, so the improved within-pool safe ranking is
not an overall safe-policy win. The frozen three-seed joint gate and
pressure-off pathway test remain separate and pending.

The same frozen heads and score were then applied to the 612
`selection_ordinary` rows with primary `conflictWith`, using the read-only A30
artifact `.runtime/factor-consequence-20260928/grouped_ordinary_conflictwith_head_seed42_v1`.
It completed with exit code zero, status SHA256
`4f609cd043e5e23d9b4f8a4a4757a140159a97262ad483bd5fa31142306c076b`,
provenance SHA256
`af7370218621b586b61be21d8b056ab5f980e05abede63703c7d16b9189aaf8bd`,
and analysis-source SHA256
`ebbf7ade8d56621ce39585152ea8bfbca043ab8125cf3ac3d427e33022ee5671`.
The script verified the original event probe, identical frozen heads, cache
receipts and source identities before scoring.

The ordinary cohort has a safe option in **365/612 (59.6%)** rows, versus
**1,679/7,510 (22.4%)** held-out event rows. Graph safe-availability AUROC
is 0.499 A1 and 0.485 B0 on ordinary rows: the raw maximum bottleneck score
is near chance there too, while it is below chance on the event cohort.
Mean safe-versus-other within-row pair accuracy is 0.903 A1 versus 0.766 B0
on ordinary rows, compared with 0.742 versus 0.669 on events. The more
specific safe-versus-harmful-*repair* contrast has only four informative
ordinary rows. This is a descriptive, validation-selected single-seed
comparison, not a calibrated threshold result. It motivates direct
**train-only graph-level repairability supervision** in matched A1/B0 heads,
followed by unchanged event and ordinary readouts; selection outcomes must
not determine training labels or hyperparameters.

An exact-replay score-form sensitivity finished separately on A30 at
`.runtime/factor-consequence-20260928/grouped_repairability_score_forms_seed42_v1`.
Its completion status has SHA256
`3dcc93e2a95f3efa2268da0af435d5ce67fc38248fb26f08dc89c314f8271bd1`
and summary SHA256
`349ef18f2b7ecca2365ad6a5e0ad788315210bc038acb3c89a3ea409b4dc755e`
(analysis-source SHA256
`f26c95b4296ba28f13d9a29f7b253eb0a34117c515dd6a542aaa9cff5f5e1378`).
The score reproduced every saved candidate-level minimum score for both arms
and both cohorts before comparing a maximum product and noisy-OR product of
the same required predicted factor probabilities.

| Grouped event graph safe-support AUROC | A1 | B0 |
| --- | ---: | ---: |
| Maximum minimum (original diagnostic) | 0.414 | 0.450 |
| Maximum product | 0.488 | 0.564 |
| Noisy-OR product | 0.500 | 0.567 |

For ordinary primary-`conflictWith` rows, noisy-OR product AUROC is 0.560
A1 and 0.588 B0. On events, replacing the candidate-level minimum by a
product cuts A1's selected checkability-loss rows from 1,030 to 488, but
also cuts safe selections among 1,679 supported rows from 732 to 200.
Thus aggregation affects the graph-level score and repair/checkability
tradeoff, but no inspected form produces an A1 graph-level advantage on
seed 42. These are post-result development sensitivities, not a score
selection for the frozen gate or confirmation.

### Matched train-only safe-existence auxiliary pilot

The next separate exploratory pilot warm-starts the completed seed-42 A1 and
B0 consequence heads, then applies **the same** two-epoch, fp32 AdamW
fine-tuning schedule on the unchanged 10,000-row training cache. The original
per-factor three-outcome weighted cross-entropy remains on every row. For
the 1,000 ordinary-subject training rows with primary `conflictWith`, it adds
weight 0.5 times binary cross-entropy for the train-validator label “at
least one of the eight candidates is a base-preserving primary fix that
retains every pre-edit known factor.” Its predicted graph probability is a
noisy OR of candidate primary-satisfaction probability times the product of
other-known-factor preservation probabilities; the exact base-preservation
mask is shared by both arms. The learning rate is `1e-4`, weight decay
`1e-4`, batch size 16 rows, and checkpoint is the fixed final epoch.
Validation rows are not used for optimization or checkpoint choice. The
held-out interaction remains absent from training. This pilot follows
inspection of seed-42 results and cannot replace the frozen three-seed gate
or demonstrate a factor-pathway effect without the pressure-off control.

The staged training source has SHA256
`0ed7346d0049c4032246718fba24729b4151e5ff7d0c5c6e067193de38fcb506`;
the sequential matched queue source has SHA256
`6aaef564c5d9b6513224c72e5636392579f3c1ba873566de112523fb6a3938cf`.
A30 launched detached session `grouped-safe-existence-aux-42` at 12:08 UTC
on 30 September 2026. Both arms completed automatically by 12:17 UTC.
The queue completion receipt at
`.runtime/factor-consequence-20260928/grouped_safe_existence_aux_seed42_v1/status.json`
has SHA256
`820e35e2e32fb079fc9939b9bbbc749043031d745c65a33612bb9cc7309b1330`;
its arm receipts bind A1 final checkpoint SHA256
`1c24c93e9e8e707a63f6505be9469565abaa1c28a4234dd37f95924fb3493b37`
and B0 final checkpoint SHA256
`aa0a672afeb92b706be9a46e35bd861378c45bc1d5fb4889f0c3d50869d2b734`.
Training-only primary-`conflictWith` auxiliary BCE fell from 0.899 to
0.608 for A1 and from 0.666 to 0.436 for B0 over the two fixed epochs.
These are training losses, not validation results or evidence of
generalization.

The dependent, fixed-population evaluation completed at 12:23 UTC with
exit code zero at
`.runtime/factor-consequence-20260928/grouped_safe_existence_aux_seed42_v1_eval_v1`.
Its status SHA256 is
`1cfd0d9488d8717afb31d3133000de59e0c37487b598cf46009fc7416060c916`,
summary SHA256 is
`5e3c44bbfcaf980a6c5886009fd1c7864417077bad3d5c61c26acc0873ca6c90`,
and provenance SHA256 is
`b9da586a3645da9ee130633953485a15bd2317a14857ff9c626f9a47a1b1c670`.
The staged evaluator's source SHA256 is
`b1401c497c565332acac950967bb87ddce9587a856ef25150161a65880109315`.
It verified the completed training receipts, unchanged source identities,
labels and candidate pools, and all 15,659 validation-cache rows before
scoring the 7,510 event and 612 ordinary primary-`conflictWith` rows.

| Graph safe-availability AUROC, noisy-OR product | Original A1 | Fine-tuned A1 | Original B0 | Fine-tuned B0 |
| --- | ---: | ---: | ---: | ---: |
| Held-out interaction event | 0.500 | **0.564** | 0.567 | 0.501 |
| Ordinary primary `conflictWith` | 0.560 | 0.860 | 0.588 | **0.905** |

The 2,000-draw canonical-subject paired analysis at
`.runtime/factor-consequence-20260928/grouped_safe_existence_aux_seed42_v1_paired.json`
completed with exit code zero and SHA256
`20862c30c0a616f8b39492c144345414f29e1f7f6a7b07bfab76b29e612c1693`
(analysis-source SHA256
`3b234f4c158a395c853b5136350df77b4c40f6c1e32bc8879b12a8766694707c`).
It grouped 7,510 event rows into 6,402 canonical subjects and 612 ordinary
rows into 554 subjects, checked both A1/B0 labels and the evaluation
summaries against hashed row-level outputs, and used paired resampling.
On events, fine-tuned A1-minus-B0 AUROC is +0.063 with 95% interval
[+0.047, +0.079]. A1's gain from its own original head is +0.064
[+0.056, +0.071], while B0's change is -0.066
[-0.076, -0.056]. The difference in improvement is +0.130
[+0.118, +0.141]. On ordinary rows, the final A1-minus-B0 AUROC is
-0.045 [-0.072, -0.018]: B0 fits that closer-to-training cohort better.

This is a **repairability readout, not a safe-action policy win**. With the
original candidate minimum selector on events, A1's safe selections among
1,679 supported rows rise from 732 to 867 and its safe-versus-other pair
accuracy from 0.742 to 0.843; B0 falls from 315 to 147 safe selections and
from 0.669 to 0.600 pair accuracy. However A1's selected checkability-loss
rows also rise from 1,030 to 1,199, while B0 falls from 563 to 75.
Under the product selector, A1 has 296 safe selections and 268
checkability-loss selections; B0 has 127 and 165. Product reduces A1's
losses but also its safe selections relative to the minimum selector.
The noisy-OR probability is not calibrated on events: A1's Brier score
worsens from 0.310 to 0.327 and its mean predicted safe probability is
0.393 versus 0.224 observed. Both arms improve ordinary Brier scores,
with B0's final 0.110 below A1's 0.150.

The event cohort was excluded from training, but this pilot was designed
after inspection of seed-42 event results and both warm starts were selected
using validation data. These intervals measure uncertainty across observed
subjects within this development seed; they do not account for seed or
post-selection uncertainty. The frozen three-seed gate, pressure-off
mechanism control and sealed confirmation remain unchanged and pending.

### Matched repair-conditioned preservation auxiliary follow-up

A second, separate seed-42 development pilot tests whether explicit
action-level supervision improves the graph-only auxiliary result. Both
arms start from their original frozen pre-joint consequence heads and use
the **same** 10,000-row training cache, two epochs, row order, optimizer,
learning rate `1e-4`, batch size 16, factor cross-entropy, and weight-0.5
graph safe-existence auxiliary as above. The only added term, also weighted
0.5, is binary cross-entropy on each base-preserving primary-`conflictWith`
repair candidate: its target is whether every pre-edit known non-primary
factor remains checkable, and its prediction is the product of
`1 - P(unknown)` over those factors. The exact base-preservation and repair
conditions choose **training** candidates for the loss; no event or
confirmation labels enter training. The checkpoint remains the fixed final
epoch. The graph-only auxiliary pilot is the matched comparator on the same
selection rows and candidate pools.

The target/gradient smoke check on A30 verified all 1,000 ordinary training
`conflictWith` rows: 964 contain a primary repair, with 767 safe and 447
checkability-losing repair candidates; the candidate loss backpropagates
finite nonzero gradients. These are the previously audited fixed-pool
counts. Only nine training rows contain both a safe and harmful repair, so
the extra labels do not solve within-input support scarcity.

Training source SHA256
`6569560ce012f90833dfc19a8d95fd16f6b0667738f5be8d8bc176ccd380244a`,
sequential queue source SHA256
`6a80183bee6e5a22597b5536477b5bf4d2e22cb5079a860b5158fb698e4f8c36`,
and dependent evaluator source SHA256
`560dc32bbc78aa6dae6e93830a075110cf2496caf6de15cb3ffb0c7157ee950f`
were staged beside the immutable grouped checkout on A30. The queue checks
the frozen source commit and hashes; each arm writes a fixed final checkpoint
and hashed config/curve/status receipt. Detached training session
`grouped-repair-preservation-aux-42` started at 12:51 UTC on 30 September
2026, and dependent session `grouped-repair-preservation-eval-42` started at
12:52 UTC. The evaluator waits for verified completion, compares against the
completed graph-only auxiliary evaluation, checks every selection source
identity and validator label, and writes separate ordinary/event results to
`.runtime/factor-consequence-20260928/grouped_repair_preservation_aux_seed42_v1_eval_v1`.
This exploratory pilot was designed after inspecting seed-42 outcomes; it
does not alter the frozen campaign or establish a pathway effect by itself.

Both matched arms completed automatically by 12:59 UTC. The queue status
SHA256 is
`afab57a20efde9c719924cd071fdd80874ca767f4af0d4ac2e8d3d39d9947457`,
binding final A1 checkpoint SHA256
`8803b82b117ac951bfc02def0571b8749f8c5cceeeeb792cd827548b801d3ba7`
and B0 checkpoint SHA256
`2a9fd4badaa441ab2c589806d5e6cac9bf1411f0af6820ab088cb114310aea31`.
Training repair-preservation BCE on repair-containing rows fell from
1.059 to 0.555 for A1 and from 1.008 to 0.550 for B0 over the two fixed
epochs. These are training losses, not evidence of transfer.

The dependent evaluation completed at 13:05 UTC with exit code zero.
Its status SHA256 is
`d1b1f658c6c87435f7f068e2f0b836949ef014a0566b28c8c1ea61cb8d28fbdb`,
summary SHA256
`7814b0fccca3b9ec266215c303cdb8bef65e956ade72cb7968312ff20a9af42f`,
and provenance SHA256
`dedc5fd7db960297c9fbda3fff48debbee0f95aa9ad51f636db47dc27a264d11`.
The automatic 2,000-draw canonical-subject paired analysis completed with
exit code zero and SHA256
`58afe58b1d0efccb91fefda9f36a545d911c9c12df452e9312df2a76eca4c6f6`.
It checked the action/graph-only input receipts, identical candidate labels,
7,510 event rows in 6,402 subject groups and 612 ordinary primary-
`conflictWith` rows in 554 groups.

| Held-out event result | Graph-only A1 | Graph+action A1 | Graph-only B0 | Graph+action B0 |
| --- | ---: | ---: | ---: | ---: |
| Graph safe-availability AUROC, noisy-OR product | 0.564 | 0.551 | 0.501 | 0.541 |
| Safe-versus-other pair accuracy, minimum score | 0.843 | **0.961** | 0.600 | 0.810 |
| Safe selections / 1,679 supported rows, minimum score | 867 | **1,465** | 147 | 638 |
| Checkability-loss selections / 7,510 rows, minimum score | 1,199 | **5,184** | 75 | 1,807 |
| Brier score, noisy-OR graph probability | 0.327 | 0.398 | 0.453 | 0.445 |

The A1 action-loss gain in safe selection on supported event rows is +0.356
with paired 95% interval [+0.333, +0.380]. Its increase in *overall*
checkability-loss selection is +0.531 [+0.517, +0.544]. Its graph AUROC
falls by 0.013 [-0.017, -0.008], while B0's rises by 0.040
[+0.035, +0.045]; final A1-minus-B0 graph AUROC is only +0.010
[-0.004, +0.025]. Ordinary graph AUROC improves to 0.880 A1 and 0.925 B0.

Stratification isolates the policy failure. On the 1,679 event rows **with**
a safe candidate, A1's minimum-score safe selections rise from 867 to
1,465, while selected checkability-loss rows fall from 43 to 17. On the
5,831 rows **without** a safe candidate, selected checkability-loss rows
rise from 1,156 to 5,167. For B0, the corresponding supported safe
selection is 147 to 638 and unsupported checkability loss is 72 to 1,796.
Thus action-level supervision improves conditional ranking but drives both
models toward risky action when the fixed pool has no safe option. The
additional labels cannot repair the proposal ceiling or calibrate an
abstention gate by themselves.

The fixed event pool has only 24 rows, each from a distinct canonical
subject, containing **both** a safe and harmful primary repair. A separate
read-only paired contrast at
`.runtime/factor-consequence-20260928/grouped_repair_preservation_mixed_pairs_seed42_v1.json`
has SHA256
`3eb094ae1ba63cef4e1dbf0556fb00dc8c9c51fe351c972c62524e35c2020143`
(analysis-source SHA256
`ee202218bb121c70e05ebe611bb0820bc8716010901b1d1060ec0cdc7bdbe861`).
With the *product* candidate score, A1 safe-versus-harmful repair pair
accuracy rises from 0.521 under graph-only training to 0.979 under added
action loss; B0 rises from 0.479 to 0.604. The final A1-minus-B0
difference is +0.375 with paired 95% interval [+0.208, +0.583], and A1
selects a safe repair in 23 of 24 rows. With the minimum score, the final
A1/B0 accuracies are 0.771/0.729 and the interval for their difference
includes zero. The product readout and this 24-row contrast are post-result
development analyses with score-form multiplicity; they need independent
seed replication and the pressure-off mechanism control before any claim
about factor pathways.

An exploratory two-head acceptance-gate replay then used each arm's
**graph-only** noisy-OR score to accept or abstain from its separately
trained action head's product-score choice. Thresholds were fit on only
the 612 ordinary primary-`conflictWith` selection rows: maximize ordinary
safe selections subject to at most 5% or 10% selected checkability loss.
The held-out event outcomes did not choose a threshold. The result at
`.runtime/factor-consequence-20260928/grouped_selective_action_gate_seed42_v1.json`
has SHA256
`f3a92374cee8a9f7a6da91742d9092f7a283b61dec9af898fe282fc0bff3ba0a`
(analysis-source SHA256
`576747891f9104ef687c90f27c625261cd5f70cddd1f137acacbd97f9e3586cc`).

At the **5% ordinary loss budget**, the ordinary-calibrated A1 gate retains
274 safe choices with 30 checkability losses out of 612 rows. On the
held-out event cohort, however, it retains 619 safe choices and **2,059**
checkability losses out of 7,510 rows (27.4%). B0's corresponding event
counts are 568 and 1,815. At 10%, A1 rises to 687 safe choices but 2,404
event losses. Thus this existing graph head does not transfer an ordinary
safety budget to the withheld interaction; thresholding it does not turn
the candidate-ranking improvement into an overall safe policy. The
ordinary threshold fit itself used validation outcomes and was designed
after seed-42 inspection, so even a favorable event readout would have
remained development evidence only.

### Fixed remaining-seed action-supervision replication queue

The decision-level protocol is fixed in
[the joint pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md#fixed-model-seed-replication-readout-for-the-action-supervision-lead).
The H100 source checkout remains at frozen commit
`85d47d9cba30f148f25554fa17773f61305b456a`; these additions are
individually hashed runtime scripts, so the primary three-seed release
recipe and its tracked code are unchanged.

`scripts/train_grouped_action_auxiliary_replication.py` (SHA256
`bf2978f8b47867540ef921860bc9aeffc62019772ac540074fa269c61acb7f07`)
starts each matched A1/B0 arm from the verified pre-joint seed head. It
checks that seed's cache and repair-support audit, uses the same train rows
and schedule, and writes a fixed final checkpoint, configuration, curve and
completion receipts. `scripts/queue_grouped_action_auxiliary_replication.py`
(SHA256
`40755af06ac1cbb809f3c100c4c295cce523c5c01095156e26dafe775b3a7e9e`)
waits for both the H100 primary and pressure-off queues to finish and for a
free GPU. It then verifies or runs the seed-43/44 support audits and trains
eight jobs sequentially: both supervision variants for A1/B0 on each seed.
Its detached tmux session is `grouped-action-aux-replication`, with status at
`.runtime/factor-consequence-20260928/grouped_action_aux_replication_v1/status.json`.
The seed-43 support audit was also started early in the separate
`grouped-support-seed43` session; the queue reuses its verified output if
complete. The waiting state is expected while the primary campaign owns
the H100 GPU.

`scripts/evaluate_grouped_action_auxiliary_replication.py` (SHA256
`319e61d976eadf8d177f707215c2a243bd5d6c164f579753955f8ffc9f2200c6`)
loads the verified eight final checkpoints and replays the identical
seed-specific selection cache across arms and supervision variants. It
records event and ordinary row-level labels and scores, graph calibration,
supported/unsupported checkability loss, and the fixed product-score
safe-versus-harmful repair contrast with a 2,000-draw canonical-subject
paired bootstrap. It uses the unchanged score source
`scripts/probe_grouped_repairability_score_forms.py` (SHA256
`f26c95b4296ba28f13d9a29f7b253eb0a34117c515dd6a542aaa9cff5f5e1378`).
Its frozen-source preflight passed on H100. The detached session
`grouped-action-aux-replication-eval` waits for training completion and
writes status at
`.runtime/factor-consequence-20260928/grouped_action_aux_replication_v1_eval_v1/status.json`.
All of these jobs and the seed-43 audit run on the remote VM, so a laptop
disconnect does not interrupt them. Completion and scientific conclusions
require the final receipt checks and all seed-43/44 results; a live tmux
session or a waiting status alone is not a completed experiment.

### Pressure-off action-supervision pathway comparison

The pathway readout now applies **both** fixed auxiliary schedules to the
independently trained pressure-off A1 heads. This permits a paired
difference-in-differences comparison of the action-supervision gain with
and without explicit residual factor messages, rather than comparing only
two final heads with potentially different starting scores. The research
contrast is recorded in
[the joint pilot interpretation](../docs-conceptual/15_joint_consequence_pilot_interpretation.md#fixed-model-seed-replication-readout-for-the-action-supervision-lead).

`scripts/train_grouped_pressure_off_action_auxiliary.py` (SHA256
`ee34516cb168343143d5b031c1dad3551ac22913d6d74572bd3a350f7d94fc55`)
imports the frozen action trainer loss implementation and applies its
two-epoch schedule to each pressure-off A1 consequence head. Before
training, it verifies the recoded cache manifest, the pressure-off parent,
each recoded chunk's reference to the pressure-on source chunk, and the
seed-specific symbolic support audit. The recoder preserves candidate
identities, candidate outcomes, base masks and factor labels while
recomputing neural features. The new trainer uses the same graph-only and
graph-plus-action losses, training-row order and fixed final checkpoint
rule as the full A1 arm.

`scripts/queue_grouped_pressure_off_action_auxiliary.py` (SHA256
`afaf29d8313b6454ef9cb0d624dd62fd768ab646e5033812b3316d168c17dc2e`)
has detached sessions `grouped-pressure-off-action-a30` for seed 42 and
`grouped-pressure-off-action-h100` for seeds 43/44. They wait for the
existing pressure-off campaigns, verified full A1 fine-tunes and a free
GPU before training; each writes
`.runtime/factor-consequence-20260928/grouped_pressure_off_action_aux_v1/queue_<host>_status.json`
on its own VM. Preflight passed on both hosts. Waiting consumes no GPU.

`scripts/evaluate_grouped_pressure_off_action_auxiliary.py` (SHA256
`47b3feaefc35fbcf302a8a4ad9f723e2efa7fa6e7ad3e1931c6520f2103bf11c`)
replays pressure-off validation features with both verified final heads,
checks their symbolic labels against the original full-A1 scored rows,
and computes row-level product and minimum-score diagnostics, including
subject-paired intervals for the product-score difference in differences
and direct full-minus-pressure-off contrast. It reads the completed
seed-42 full-A1 exploratory score files on A30 and the queued seed-43/44
full-A1 replication score files on H100. Its detached sessions are
`grouped-pressure-off-action-eval-a30` and
`grouped-pressure-off-action-eval-h100`; per-host status is under
`.runtime/factor-consequence-20260928/grouped_pressure_off_action_aux_eval_v1/status.json`.
Both preflights passed, and the paired-bootstrap implementation passed a
24-subject synthetic difference-in-differences check. The evaluator's
full/pressure-off label pairing also passed against 100 actual seed-42
event-cache rows and their recorded full-A1 scores. A complete read-only
replay over all 7,510 seed-42 event rows then recovered the exact 24 mixed
safe/harmful-repair rows and product-score A1 pair accuracies of
0.520833 under graph-only training and 0.979167 under graph-plus-action
training, matching the existing seed-42 report. These are queued
development analyses; no pathway result exists until the head checkpoints,
row-level outputs and final receipts complete.

The seed-43 support audit initially used about seven CPU cores while the
H100 container had an eight-core quota, lengthening one primary-head epoch
to 3,881 seconds. Its live read-only process was limited to two CPU cores
without restarting it; subsequent primary-head epochs returned to about
490 and 473 seconds. This scheduling change does not alter cache rows,
model code, training labels or checkpoints.

`scripts/queue_grouped_support_audit_seed44_early.py` (SHA256
`2a681895246fb8698b4a7c82cb5b104103d9ee09123471f43e596a4bc9df967f`)
is staged as H100 runtime
`queue_grouped_support_audit_seed44_early_v1.py`. Its preflight verified the
frozen checkout and audit source, and detached session
`grouped-support-seed44-early` started at 16:13 UTC on 30 September. It waits
for both seed-44 cache summaries and matching manifest hashes, then waits for
the seed-43 audit to release its CPU cores. It runs the same read-only support
audit at low priority on two CPU cores and verifies the complete 10,000-row
training and 15,659-row selection populations. The later action-replication
queue verifies and reuses the resulting
`grouped_conditional_repair_support_seed44_v1.json` rather than recomputing
it after the pressure-off campaign. This changes scheduling only; the frozen
training and evaluation sources, labels and model inputs are unchanged.

### Early seed-42 pressure-off parent handoff

The original pressure-off parent transfer waits for all three H100 parents
before sending seed 42 to A30, even though seed 42 is the first completed
job. `scripts/transfer_grouped_pressure_off_parent_early.py` (SHA256
`b6adbbfae37984f795333c4b63b9f0126485db499b7d0d31563b71f2563aa7dc`)
is an operational early handoff. It waits for the seed-42 entry in the
unchanged H100 parent queue, verifies the exact prepared plan, effective
model config, completion receipt, checkpoint, history, log and exit code,
then transfers the parent files and a manifest through the existing
restricted H100-to-A30 route. A30 verifies each transferred byte and
publishes the dependency receipt already consumed by its unchanged
pressure-off consequence queue. The transfer manifest is sent last.

The source was staged identically as
`transfer_grouped_pressure_off_parent_early_v3.py` beside both frozen
checkouts. Both real preflights passed on 1 October 2026. A synthetic receipt
check accepted a valid parent and rejected a tampered checkpoint; two targeted
handoff tests also passed. Detached sessions
`grouped-pressure-off-export-early-v3` on H100 and
`grouped-pressure-off-import-early-v3` on A30 started at 07:58 UTC. Their
statuses are `grouped_pressure_off_parent_transfer_v1/early_export_status_v3.json`
and `early_import_status_v3.json`. They were verified live and waiting for
seed 42 and its manifest, respectively. Once the early handoff succeeds,
each controller retires its original all-parent transfer waiter; the H100
parent queue itself continues unchanged. This modifies the handoff schedule,
not the parent training, consequence training, fixed candidates, labels or
three-seed comparison. Final completion still requires the A30 pressure-off
seed-42 runner and both H100 pressure-off seeds to finish with their original
receipts.

The initial v2 waiting controllers were retired before any parent transfer;
their original statuses and logs are preserved under
`grouped_pressure_off_parent_transfer_v1/early_v2_retired/`. Version 3 publishes
the verified import dependency before retiring the original A30 waiter, so
the consequence queue cannot observe a missing waiter while still waiting for
a receipt. After publication, cleanup failures are written only to the early
controller's own status: the dependency receipt and its hash stay immutable
for any consequence job that has already started. The targeted tests exercise
both the consumer's view at waiter retirement and an injected cleanup failure.

### Action/pathway result consolidation

`scripts/transfer_grouped_action_pathway_results.py` (SHA256
`3bed13122b5656ed5766be7ca42f173315133273bde7d659a02e1bfe37ea04dc`)
waits for completed H100 full-A1/B0 and pressure-off A1 action evaluations.
The H100 `grouped-action-pathway-transfer-export` session then sends their
checkpoints, curves, logs, row-level evaluations and statuses to A30 over
the existing restricted direct rsync route, followed by a SHA256 manifest.
The A30 `grouped-action-pathway-transfer-import` session verifies every
manifested file and writes
`.runtime/factor-consequence-20260928/grouped_action_pathway_transfer_v1/import_status.json`
with status `verified`. The imported seed-43/44 outputs merge into the
A30 runtime beside its local seed-42 output; the H100 top-level pressure-off
evaluation status is copied under the transfer directory so it does not
overwrite A30's own status file. Both transfer preflights passed.

`scripts/summarize_grouped_action_pathway_three_seeds.py` (SHA256
`5a670ebd8358d7f3e84ca2bc6aa0aa45bc0c33b2412c74b4c64ed144d1596e3d`)
waits for the verified import and completed A30 seed-42 pathway evaluation.
The detached `grouped-action-pathway-three-seed` session verifies all three
per-seed file receipts, then writes a JSON summary and a readable report at
`.runtime/factor-consequence-20260928/grouped_action_pathway_three_seed_v1/`.
It reports each model seed's product-score difference in differences and
paired subject interval, direct pathway contrast, minimum-score sensitivity,
safe-selection and unsupported-checkability diagnostics, and a descriptive
mean and sign count across seeds. The same event cohort is reused for all
three model seeds, so this output does not claim an independent dataset
replication or open the sealed confirmation split. Preflight passed; its
current waiting state is expected until the upstream experiments finish.

### 2 October pressure-comparison recovery and artifact completion

The primary grouped campaign finished on 1 October at 09:41 UTC. A30's
collection receipt verifies seeds 42/43/44 and the three-seed summary
`grouped_full_consequence_v1/three_seed_summary_v1.json` (SHA256
`5522a30d826252fe270663bb3f57d64c542658ec0399ffb9296aa8469b477879`).
The predefined development gate failed its no-worse-checkability criterion;
the positive repair/ranking directions did not override that failure.

All three pressure-off historical parents completed on H100 by 05:19 UTC
on 2 October. Seeds 42/43/44 completed 17/27/28 epochs and selected epochs
9/19/20 respectively. The early seed-42 dependency on A30 was verified on
1 October at 14:18 UTC, with selected-checkpoint SHA256
`302fead552b024c945568ee3311ab3621309986a453ae3e49fb996542ec75f62`.
A30 then completed both feature caches, the consequence head, all joint
epochs, and the full replay. Only its final `compare` command failed.

The comparison required identical `comparison_protocol` objects, but the
preparer deliberately gives the pressure-off arm a different `name`, `role`,
and `interpretation_limit`. Inspection of the actual trained configurations
found identical training settings and model settings differing only in
`pressure_enabled`. The corrected `compare_grouped_pressure_control_v2.py`
(SHA256 `4d10273cfdb65fc92872a1904598b6c0eccae4aadb755bfb8a3f97394a54d0c9`)
allows only those three descriptive fields to differ. All remaining protocol
metadata, identity contracts, model settings, training settings, joint
selections and optimization arguments remain strict. Its verification passed
against the actual seed-42 replay receipts before the recovery started.

`scripts/recover_grouped_pressure_comparison.py` was staged identically on
both VMs as `recover_grouped_pressure_comparison_v2.py` (SHA256
`837b1b67654c4d027de9a85a26fc4a35bd6c946be3074bad8eb16bfdecfdbd8b`).
It waits for the original queue to reach its terminal comparison failure,
acquires the queue and runner locks, authenticates all completed jobs, and
preserves the failed plan, ledger and comparison log under
`grouped_pressure_off_consequence_v1/comparison_recovery_v2/`. It changes
only the comparison executable and adds its source hash to the plan. The
unchanged runner verifies and skips all completed scientific jobs, retaining
the failed comparison as the prior attempt. Seed 42's revised plan SHA256 is
`168c88bb486641eaa2e1ff48ce91089701309bdb164132fc3b12a44665bfac8d`.

The A30 recovery started at 06:57 UTC in
`grouped-pressure-off-consequence-a30`. The H100 recovery watcher started in
`grouped-pressure-off-consequence-recovery-h100`; it leaves the live seed-43
training/replay unchanged and takes the canonical queue-session name only
after the original queue retires. Seed 44 then uses the same corrected
comparison with its original scientific schedule. The original v1 runtime
comparison and all tracked remote source/configuration files remain unchanged.

The A30 action-training, pathway-evaluation and two summary controllers had
stopped because of the failed upstream comparison. Each failed output held
only a status file, with no trained or evaluated results. Those statuses were
preserved under `comparison_recovery_v2/dependent_failures_a30/` before all
four unchanged controllers passed preflight and restarted in their original
session names. The H100 training and recovery watcher were independently
confirmed live. Seven pressure-control/transfer/summary tests, two recovery
plan tests, and three early-handoff tests passed locally.

The early-transfer cleanup errors came from tmux's prefix matching: a bare
target for the retired original waiter also matches the longer replacement
session name. A separate temporary H100 session reproduced this behavior;
exact `=session-name` targeting rejects the absent original. The local handoff
helper now uses exact targets, with a regression test. The deployed v3 source
and already verified dependency receipt were retained unchanged.

The early parent transfer intentionally supplied only four training artifacts.
Its missing last/recovery checkpoints, progress file and curve images were
subsequently copied through the restricted H100-to-A30 route. The manifest
`grouped_pressure_off_parent_extras_seed42_v1/manifest.json` (SHA256
`6ad219df9245f2ba428901bc1f0acb254f14e20915c09b6887531152c3ef89a6`)
binds all 25 parent files; 21 additional files totaling 535,432,986 bytes
were transferred. A30 rechecked every hash and size, including the four
original artifacts, and wrote an import receipt with status `verified` at
07:04 UTC on 2 October. It did not rewrite the dependency receipt consumed
by the scientific runner. The final H100 result transfer already includes
the entire parent directories for seeds 43/44.

### Completed seed-42 pressure comparison and remaining parent collection

The corrected A30 comparison finished at 07:12:37 UTC on 2 October. Its
queue and runner both report `complete`; feature extraction, head training,
joint training and replay retain attempt 1, while comparison completed on
attempt 2. The comparison artifact
`grouped_pressure_off_consequence_v1/seed42/paired_pressure_analysis_v1.json`
has SHA256 `c142206b987b30bfcb041d8fa2025824a2278ea36dd6f9cc89bed313ca408f52`.
It pairs all 15,659 selection rows and reports the 7,510 event rows in 6,402
canonical subject groups with 2,000 subject-paired bootstrap draws.

| Seed-42 event metric | Pressure on | Pressure off | On minus off |
| --- | ---: | ---: | ---: |
| Evidence-preserving primary fix | 39.920% | 61.065% | -21.145 points |
| Historical fidelity micro-F1 | 0.309182 | 0.431935 | -0.122753 |
| Known-outcome contrast accuracy | 71.933% | 75.438% | -3.504 points |
| Normalized regret | 0.314160 | 0.177915 | +0.136244 |
| Checkability losses / opportunities | 2.166% | 3.138% | -0.972 points |
| Secondary regression rate | 0.341% | 0.412% | -0.070 points |

The primary-fix difference has paired 95% interval [-22.347, -19.936]
percentage points; the checkability-loss difference has interval
[-1.066, -0.866] points. Pressure off leads repair and imitation, while
pressure on preserves more checkability and avoids more secondary regression.
This is a single-model-seed development tradeoff conditional on the frozen
pressure-on candidate pool. Both arms retain neural factors and factor losses;
it is not a comparison against removal of the whole factor architecture or
independent confirmation. The predeclared three-seed action-pathway readout
continues unchanged. At 07:12:58 UTC the dependent A30 queue automatically
started `seed42:graph_only:a1_off`; its real trainer PID and GPU allocation
were verified.

Direct inspection of all three actual H100 trained parent configurations
also verified matching effective model configurations except for
`pressure_enabled`, identical training configurations and identity contracts,
and the expected effective on/off configuration hashes in the frozen plan.
The completed seed-43/44 parent directories and their final logs/exit receipts
were collected ahead of the remaining consequence jobs. The collection
manifest is
`grouped_pressure_off_parent_collection_seed43_44_v1/manifest.json`, SHA256
`f6ced5f4e437ae0acd44bd729be4a6dc76fbba14185e6ae5f887aae28312e981`.
It binds 55 files totaling 1,333,196,096 bytes, including both selected,
last and recovery checkpoints. A30 verified every hash and size and wrote
its import receipt at 07:19 UTC. These destinations were absent before
collection; no running scientific input or dependency receipt was overwritten.

### Seed-42 action-supervision pressure-pathway evaluation completed

The A30 pressure-off action queue completed both graph-only and graph-plus-action
heads at 07:24:26 UTC on 2 October. The fixed-population evaluator completed
at 07:29:44 UTC. Its seed status SHA256 is
`68b2ead3033a7b3c80db8890629b750ca35e956b78a5f74d01f55af03bfa9e40`,
paired-contrast SHA256
`43ba906fde23bd421c7301792d925d5e06fb617eec24a23f07852a27db49bc98`,
summary SHA256
`be3c9bdeb0ae4ab0ead56445c2048db7b156b3d29941f7afa688974bf8ceac77`,
and provenance SHA256
`d879f467d4b782e7cf8fe73a762623d5d83ca60adeec5b9eaf505e6162ddf591`.
The unchanged three-seed summary helper independently verified the seed receipt,
all four row-output hashes, summary, paired contrast and provenance.

| Fixed primary product-score pair readout | Pressure on | Pressure off |
| --- | ---: | ---: |
| Graph-only safe-versus-harmful repair accuracy | 52.083% | 52.083% |
| Graph-plus-action safe-versus-harmful repair accuracy | 97.917% | 85.417% |
| Gain from action supervision | +45.833 points | +33.333 points |

The primary difference in differences is +12.5 points, with 2,000-draw
subject-paired 95% interval [-4.167, +29.167] points. The direct pressure-on
minus pressure-off action-head contrast is also +12.5 points, with interval
[0, +25] points. The fixed informative population remains only 24 event rows
in 24 subjects. This is an uncertain single-seed development signal, not an
established pressure-pathway contribution or independent confirmation.

The alternative minimum-score sensitivity has direct action-head contrast
+31.25 points, but its starting graph-only contrast was already +27.083
points. Action supervision changes pressure-on accuracy by zero and
pressure-off by -4.167 points. It does not replace the declared primary
product-score contrast or demonstrate a new pressure-on learning gain.

Under the product selector, action-supervised pressure-on selects safe actions
on 1,504 of 1,679 supported event rows, versus 1,426 for pressure-off.
On the 5,831 rows without a safe candidate, however, it selects a
checkability-losing action on 5,248 rows versus 3,337 for pressure-off.
Thus the conditional ranking lead does not establish an overall safe policy.
The completed seed-42 pathway artifacts remain on A30; its three-seed summary
now waits for the unchanged H100 seed-43/44 training, evaluations and verified
transfer. No confirmation rows were opened and no score, subset or gate was
changed after seeing this control.

### Recovery-aware result collection and seed-43 joint start

At 08:01 UTC on 2 October, H100 seed 43 had completed its independently
trained pressure-off consequence head (selected epoch 7) and automatically
started the unchanged eight-epoch joint command. The runner ledger records
completed feature extraction and head training, followed by live joint trainer
PID 2121504. No scientific job was restarted or its specification changed.

The collection audit identified an operational consequence of the comparison
recovery: seed 44 will first run under the recovery controller, so it will have
`queue_h100_seed44_recovery_v2.log` rather than an original coordinator log.
The old result-transfer inventory required that nonexistent original log.
`scripts/transfer_grouped_pressure_off_results.py` now includes the real
recovery coordinator log and that seed's archive. It retains an original log
when present and requires it when the archive binds a failed original ledger.
The recovered seed-43/44 archives occupy distinct subdirectories on A30 and
do not overwrite A30's own seed-42 recovery records. Exact tmux checks also
let export wait through the known comparison-recovery handoff.

The corrected transfer was deployed as a new runtime file
`transfer_grouped_pressure_off_results_v2.py`, SHA256
`4cbc51c41beefbededf63a2b8e104d5fc659f118805cd1f20661f0f141a94bcf`.
The frozen v1 file remains unchanged. Both real preflights passed. Only the
authenticated original transfer waiters were retired; their waiting receipts
and session logs were preserved under `result_transfer_h100_v1/`'s
`waiting_transfer_recovery_v2/`. Version 2 atomically replaced the waiting
status without removing the prerequisite file. The canonical import/export
tmux sessions were restored at 08:07 UTC, and their live Python processes and
new waiting receipts were checked. A30's unchanged three-seed summarizer
continues waiting for the verified import.

A separate `scripts/transfer_grouped_pressure_recovery_records.py` was staged
identically on both VMs as `transfer_grouped_pressure_recovery_records_v1.py`,
SHA256 `56efb10b8f2ae7ca1810bd92be3b1c10bc8f271a966cccbfe0a20e80ddab2201`.
Its export waits for the completed H100 queue and retired recovery session,
then copies original/revised plans, failed-ledger records, recovery logs and
the comparison/controller sources into a separate payload directory. It
verifies that only the comparison source binding changed, sends the manifest
last via the existing restricted rsync route, and checks every imported file
on A30. No payload file is installed over a live scientific output. Preflights
passed, and live sessions `grouped-pressure-recovery-records-export` and
`grouped-pressure-recovery-records-import` started at 08:01 UTC. This is a
queued collection step, not a completed transfer.

Four result-transfer tests and four recovery-record tests passed. These cover
authenticated waiter replacement, the missing-original-log distinction,
corrupt and unexpected payload files, and scientific plan changes with
otherwise internally consistent replacement hashes. Both remote tracked
checkouts remain unchanged at commit
`85d47d9cba30f148f25554fa17773f61305b456a`.

### Consolidated equally supervised A1/B0 action-ranking report

The existing action-pathway three-seed report covers pressure-on versus
pressure-off A1. The separately declared A1-versus-B0 action-supervision
contrast also needs a consolidated report, so
`scripts/summarize_grouped_action_model_three_seeds.py` was deployed on A30 as
`summarize_grouped_action_model_three_seeds_v1.py`, SHA256
`5561d50a1c67ba1fcac266a33049995d30eed64cedd959d851ca0ef27744798b`.
It uses the previously fixed product-score safe-versus-harmful repair pair
accuracy, with minimum-score sensitivity kept secondary. It authenticates
the original seed-42 mixed-pair artifact by its frozen SHA256, checks all
three original evaluation receipts and row outputs, and reconstructs
supported/unsupported policy counts from the verified score rows. Its real
preflight passed with the existing seed-42 A1-minus-B0 contrast of +0.375.
The label diagnostic supplies a provenance/row receipt but no summary file;
the report verifies that receipt without requiring a nonexistent summary.

Detached tmux `grouped-action-model-three-seed` started at 08:23 UTC on
2 October. Its Python PID 2809519 was confirmed live, and status at
`grouped_action_model_three_seed_v1/status.json` is
`waiting_for_verified_import`. After the unchanged H100 action/pathway
transfer verifies, it will authenticate the seed-43/44 evaluator receipts,
check the common selection-Parquet identity, and emit `summary.json`,
`report.md`, and a hash-binding completion status in that output directory.
It includes graph-only starting accuracy, descriptive action-supervision
gains, per-seed subject-paired intervals, ordinary/event calibration, and
checkability losses on supported and unsupported rows. Across-seed means
are descriptive; the report does not invent a new cohort interval, open
confirmation, or change the existing joint gate or pathway contrast.

Four focused tests passed, including retention of a negative A1/B0 contrast,
an unavailable metric for an empty informative population, inconsistent
contrast rejection, and corrupt evaluation-artifact rejection. At 08:23 UTC,
the unchanged H100 seed-43 joint trainer remained live and had reached epoch
2, with 5,360 of 10,000 training rows processed in that epoch.

### Completed three-seed pressure and action campaign, 3 October 2026

All scheduled grouped parent training, consequence head/joint training,
symbolic replay, pressure-off controls, action-supervision heads and final
reports have completed. A30 holds the verified H100 results. The main
three-seed collection completed on 1 October; the pressure summary completed
on 2 October; both action reports completed at 05:40 UTC on 3 October.
There are nine fresh parent models (A1, B0 and pressure-off A1 for seeds
42/43/44) and eighteen action heads (three parent types, two supervision
variants and three seeds). The action variants are graph-only safe-existence
supervision and graph-plus-action repair-preservation supervision.

The pressure-on versus independently trained pressure-off consequence
comparison varies by seed. On the event cohort, pressure on minus off mean
evidence-preserving primary fix is -5.912 percentage points, with the
pressure-on direction favorable in only one of three seeds. Mean checkability
loss is 0.126 points lower for pressure on, but seed 44 reverses that direction.
The complete three-seed pressure summary is
`grouped_pressure_off_consequence_v1/three_seed_pressure_summary_v1.json`,
SHA256 `c640afe3c337160b232c0b2c62c7f88de6f6844eb1ccea74d10ad0bc5d0d0686`.

The declared product-score safe-versus-harmful primary-repair ranking readout
for equally action-supervised A1 and B0 is:

| Seed | Informative subjects | A1 accuracy | B0 accuracy | A1 minus B0 | 95% subject-paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 24 | 97.917% | 60.417% | +37.500 points | [+20.833, +58.333] points |
| 43 | 24 | 83.333% | 77.083% | +6.250 points | [0, +16.667] points |
| 44 | 104 | 92.308% | 99.038% | -6.731 points | [-12.019, -2.404] points |

For the explicit message-pathway control, the action-supervision gain for
pressure-on A1 minus the same gain for pressure-off A1 is +12.500, +4.167 and
+2.885 points for seeds 42/43/44. All three directions are positive, but each
paired interval includes zero. The descriptive mean is +6.517 points.
Supported-candidate ranking and unsupported-candidate checkability loss remain
separate policy diagnostics in both JSON reports. These results do not establish
an overall safe-policy improvement or a consistent A1 advantage over B0.

All seeds use the same development source cohort, but their label-blind proposal
pools differ. The paired arms within each seed have identical candidate pools
and labels. Replication therefore includes proposal variation as well as
initialization variation. Seed 44 has 104 informative subjects; the first two
seeds have 24. These counts do not represent independent dataset confirmation.

#### Informative-population assertion recovery

The original H100 pressure-off action evaluator completed seed 43 and produced
all four seed-44 score files, then rejected seed 44 because it hardcoded the
seed-42 informative count of 24. Independent inspection verified identical
source identities, candidate labels and informative populations across all
four paired seed-44 conditions, with 104 informative rows and subjects.
The correction removes only the constant-count assertion, retains cross-arm
population equality, and rejects an empty informative cohort. It changes
neither training nor the declared metric, score or bootstrap procedure.

`scripts/recover_grouped_action_pathway_evaluation.py` was deployed as a new
runtime v2 controller. It archived the failed receipt and partial outputs,
retained seed 43, and replayed seed 44 using the unchanged trained heads.
All four regenerated score files exactly match the archived files by SHA256.
The revised pathway summarizer authenticates seed-specific counts against the
already completed A1/B0 paired artifact. The original v1 sources and receipts
remain preserved; no remote tracked source was changed.

| New runtime source | SHA256 |
| --- | --- |
| `evaluate_grouped_pressure_off_action_auxiliary_v2.py` | `3480682e1aba731e2993609570dd3649fd9c94ce45618da6c45e845b25364921` |
| `recover_grouped_action_pathway_evaluation_v2.py` | `0226db3e4dc06aace8d76378b1535f1d1f30bd0ec5908c2e3c332e8cd3cf8d9e` |
| `summarize_grouped_action_pathway_three_seeds_v2.py` | `3afea8ba71aa5d28348e64d2e409a047a441a0065f944935d009e7f324047d31` |
| `summarize_grouped_action_model_three_seeds_v2.py` | `f58777230d8102e972096bbffe1758a5333de4d80a285894b2be55f69fb84034` |

Three focused evaluator tests passed on H100, covering both 24- and
104-subject populations, cross-arm population mismatch and empty support.
Four A1/B0 summary tests passed locally; changed Python sources compile and
the diff whitespace check passes.

#### Final collection and completion receipts

The unchanged H100 action export and A30 import completed after evaluation
recovery. The action manifest binds 104 files and has SHA256
`dd92dc0b9e202a68db9a6f8f1bf6400c95e21fcf3ce40489de92080b24cae63a`.
A separate recovery-record payload binds fifteen files totaling 19,071,202
bytes, with manifest SHA256
`c3ebd433fd5062a715bad8d908e4e6bbe1cc310f32f8936dca2f507067eb8a19`.
It preserves the failed receipt, score files, original/revised evaluator,
controller, session logs and failed export status without overwriting live
scientific outputs. A30 verified its exact inventory, every hash and size,
retained seed-43 receipt and unchanged seed-44 scores.

| Final artifact | SHA256 |
| --- | --- |
| `grouped_action_model_three_seed_v1/summary.json` | `102baa1741e517722e8f88a646f48797086c8d3abc986b68a4a0177bf02eed24` |
| `grouped_action_model_three_seed_v1/report.md` | `5a97164109e9848304c3aca41def4b6d46642de2bc81675207c91aa2eb776e4b` |
| `grouped_action_pathway_three_seed_v1/summary.json` | `c5711d2facdb31a9415b623619ec1166d72b2ff5cb50a0101f20ce08eebff743` |
| `grouped_action_pathway_three_seed_v1/report.md` | `e3f69637bab41ead3b4bf8f3ba0527b0b5e47b74a5e3679fa608b81a4d363af1` |
| `grouped_campaign_completion_audit_20261003.json` | `301408ed8641833aa02c87f13ab82b9a746136b970bacadc2dfb784e680dc72e` |

The final audit independently rechecked the three-seed main collection and
job artifacts, all nine parent completion receipts and selected/last/recovery
checkpoint inventories, the pressure-control import, all eighteen action
head checkpoints/configurations/curves, the action import, both final reports,
and recovery payload. Final campaign sessions have retired. Both remote
tracked checkouts remain at
`85d47d9cba30f148f25554fa17773f61305b456a`.

Local report copies, import manifests and audit are under the task workspace's
`outputs/grouped-action-final-20261003/`; local hashes were checked against
the A30 receipts. Checkpoints remain centrally collected on A30.

The frozen main event gate fails its no-worse-checkability criterion.
Independent confirmation is therefore not triggered, and its rows remain
sealed. Proposal generation, a separately trained acceptance/abstention gate,
and further supervision/label-efficiency studies remain follow-up design
directions rather than queued jobs. The completed development replication
does not revise the original advancement rule.
