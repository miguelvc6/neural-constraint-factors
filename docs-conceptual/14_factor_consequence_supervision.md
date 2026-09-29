# Validator-supervised edit consequences

**Decision date: 28 September 2026.** The user authorized the staged research
program following the completed semantic-outcome pilots. The first executable
stage is a small, frozen-representation consequence-learning screen. Later
end-to-end and compositional experiments are conditional on its diagnostic
results. This document specifies research decisions; it does not assert that a
run has started or completed. Execution receipts remain authoritative.

Commands, artifact schema, and operational procedures belong in the
[execution guide](../docs-technical/19_factor_consequence_pilot.md).

The previous [semantic-outcome pilots](13_semantic_outcome_pilots.md) tested an
output-risk objective shared by B0 and A1. They did not establish an A1 advantage.
The next hypothesis is that typed, scoped factors can learn reusable consequences
of alternative edits from symbolic validators. A stronger claim requires an
advantage over a non-factor model receiving the same supervision and information.

## Why richer labels may help

On the corrected core, the historical edit fixes the primary violation by
construction. Primary supervision on only the observed before/after pair is
therefore nearly constant. The useful additional supervision is a tensor indexed
by graph, candidate edit, and fixed constraint instance: what happens to each
constraint under each alternative action?

A graph with eight candidates and several constraints can provide many local
targets from one historical example. These targets are correlated, not independent
new examples. Their value comes from meaningful contrasts, locality, and reuse;
the number of labels alone is not evidence of stronger learning. In particular,
large numbers of unchanged satisfied secondary constraints can drown out the
rare choices that distinguish useful and harmful edits.

The symbolic oracle is also available to B0. A1's potential advantage is a useful
inductive bias for consuming the supervision, rather than exclusive access to
labels. The original B0 remains a practical reference, but the architectural
comparison is against an equally supervised B0 consequence scorer.

## Stage 0: frozen-representation mechanistic screen

### Population and candidate contract

The initial training sample contains 1,000 original-training rows per primary
family, or 10,000 rows. The validation sample contains the existing 128 original-
validation rows per family, or 1,280 rows, with seed 91427. This familiar validation
sample is exploratory. No new test evaluation is authorized by this stage, and
these warm starts cannot establish an untouched generalization result.

A smoke cache uses two rows per family, followed by a profile cache of 100 rows
per family before the complete initial cache. These stages establish correctness,
label coverage, and cost before scaling. They are not separate model-search
grids. If a stage reveals missing evidence or insufficient contrasts, record that
finding and resolve it before the full cache is used for training.

Every scorer receives exactly the same ordered candidate identities for a row,
with a maximum of eight candidates. The pool is a deterministic, label-blind
mixture with an initial budget of two fixed proposals (no-op and deletion of the
observed focus statement), three A1 proposals, and three B0 proposals, followed by
deduplication and balanced filling. The precise
ordering, deduplication, and truncation policy must be frozen in the cache
manifest before model results are examined. Historical target edits
and validator outcomes must not determine validation candidate membership. The
training cache also uses this shared label-blind pool so that the initial screen
has a simple, matched interpretation.

Use the selected pre-fine-tuning B0 and A1 parent checkpoints; freeze the graph
encoders and cache their features. Freeze candidate generation and the
historical proposal prior as well. All learned-risk scorers use the **same B0
proposal prior** when combined with a prior, so an A1/B0 selection difference is
not a difference between two proposal scores. Report the prior-free consequence
metrics and risk selection separately from any prior-combined selection.

The cache records symbolic labels for the same pre-edit constraint identities
after applying every candidate. It must preserve row and constraint identity,
candidate identity, pre-state outcome, post-state outcome, primary/secondary
role, family, exact base preservation, and provenance. Do not silently drop
unrepresentable candidates or unsupported factor instances: report coverage and
apply an explicit common-support rule for the mechanistic readout if required.

### Inputs and leakage checks

Before fitting heads, trace the evidence needed by the validator to the available
neural inputs. Audit constraint parameters, role bindings, candidate ordering,
candidate token support, scope coverage, and completeness information. Type and
value-type checks may use external hierarchy evidence absent from the neural
graph. Missing evidence is a representation limitation, not an optimization
failure. Report such limitations by family; do not quietly replace the benchmark
with the easy families.

Candidate edits and pre-edit constraint metadata may be inputs. Post-candidate
validator results are targets only. They must not appear in features, candidate
membership, proposal scores, normalization, or validation-time hard-negative
selection. Exact candidate properties such as base preservation and edit size
may be used equally by every scorer. They are not learned semantic evidence.

Cached A1 factor states and B0 scope/global states are different learned
representations from different pretraining histories. Even with a matched head
budget and identical labels, this first comparison isolates neither the pressure
mechanism nor factorization from pretraining. It tests whether available frozen
representations can support a useful consequence task.

Both scorers receive the same candidate-edit and constraint-metadata embeddings
from the frozen A1 parent. The B0 consequence control therefore has equal access
to those representations; it is not a new B0 trained independently without any
A1-derived feature. This is another reason to reserve architectural claims for
fresh end-to-end controls.

### Targets and balancing

Each candidate/constraint target is one of **satisfied, violated, or unknown**.
Unknown is not a negative satisfaction label. In a three-class head it is a real
class with supervised cross-entropy. In a later factored checkability/satisfaction
head, train checkability on every valid target and mask conditional satisfaction
loss when the outcome is unknown. This extends consequence supervision without
changing the [bounded symbolic contract](08_corrected_evaluation_protocol.md).

Fit normalization, class priors, class weights, and any sampling weights using
training data only. Balance graphs first so graphs with many factors cannot
dominate merely through label count; normalize within a graph over its eligible
factors and candidates. Report family/class support and the exact loss weights.
The initial inverse-frequency weights are capped at 20. Weighted cross-entropy
changes the fitted class prior, so the initial readout corrects logits by the log
of the effective training class weight before reporting probabilities. Classes
absent from training receive no inferred probability mass through this
correction; report any resulting validation coverage limitation. Validation
includes the complete declared cache distribution, not a training-balanced
resample. Retain the correction convention with the saved head.

Distinguish these sources of information in the reports:

- primary repair versus an unresolved known violation;
- preservation versus regression of a previously satisfied secondary constraint;
- improvement of a previously violated secondary constraint;
- retained versus lost checkability; and
- candidates for which all constraint labels are unchanged.

The final category is useful for calibration but weak evidence for choosing edits.
Report results on all labels and on within-constraint informative contrasts.
Never count each candidate/factor pair as an independent evaluation observation.

### Comparison and fitting

Fit new consequence heads with seeds 42, 43, and 44 on the same frozen cache.
These are head-training replicates, not independent full-model training seeds.
The initial fit uses learning rate 3e-4, dropout 0.1, at most 12 epochs, and
early-stopping patience 3. The new heads target approximately one million
parameters apiece; the completed artifacts must report the actual counts.
The initial comparison includes:

| System | Interpretation |
|---|---|
| Original frozen B0 candidate prior | Practical reference without additional consequence training |
| Training-only family/role class priors | Detects gains beyond trivial label imbalance |
| Existing A1 post-edit head where supported | Measures whether the old supervision already discriminates alternatives |
| B0 frozen-feature consequence head | Rich-supervision non-factor control |
| A1 frozen-factor consequence head | Tests accessibility of local consequences in existing A1 states |
| Exact symbolic scoring of the shared pool | Measures remaining selection regret for the declared utility |

Match new trainable-head capacity approximately and report exact parameters and
training/inference cost. If A1's typed heads have appreciably more capacity, include
or schedule a comparably sized shared-head control before attributing a gain to
factor structure. The existing binary A1 head cannot predict unknown; report its
known-outcome discrimination and lack of unknown support rather than fabricating
a third class or dropping unknowns from the main evaluation.

Select checkpoints by macro-family validation negative log likelihood, not by the
most favorable repair score. Keep every seed and the selection rule visible.
Because this validation set is used for fitting decisions and has been inspected
before, all gains at this stage remain development evidence.

### Readouts and resource gates

The principal readouts are three-valued macro-family log loss, Brier score,
class-balanced accuracy, per-family calibration, and within-graph discrimination
between candidates with different known outcomes for the same constraint.
Compute known-outcome contrast accuracy from the predicted satisfaction score;
ties receive half credit. Unknown contrasts are reported separately through
checkability/three-class performance, not assigned an arbitrary Boolean order.

For downstream selection, the probe utility is the sum of primary failure
(weight 1), the mean loss of proven satisfaction over previously satisfied
secondary constraints (weight 0.5), and exact base disappearance (weight 1).
The secondary mean is zero when there are no such secondary constraints. For a
learned scorer, primary and secondary terms use predicted probabilities of a
post-edit outcome other than satisfied; the symbolic control uses the corresponding
indicator values. Thus unknown incurs failure to establish primary repair and
loss of proven secondary satisfaction. It is **not** relabeled as a known
violation.

The secondary eligibility mask uses the exact pre-edit outcomes and is shared by
all scorers. This is allowed pre-edit symbolic information for aggregation, not a
post-edit oracle feature for the head. Any later efficiency claim must include
the cost of obtaining it; a system that requires these prechecks is not a wholly
validator-free inference system.

This probe utility differs from the prior pilot's conditional secondary-regression
risk. Continue reporting the paper's secondary-regression and checkability-loss
metrics separately so that the meanings cannot be conflated. Compare risk-only
selection and two fixed common-prior settings: minimize predicted risk minus
beta times the frozen B0 candidate log score, with beta in {0, 0.05}. Tie breaking
and log-score conventions are fixed in the manifest. There is no validation sweep
over prior coefficients.

Report oracle-relative risk regret on identical pools, primary fixing,
evidence-preserving primary fixing, secondary regressions, checkability loss,
historical fidelity, and base deletion. Report unconditional outcomes as well as
selection success conditional on an acceptable candidate being present. Exact
symbolic risk minimization is a ceiling for that utility over the finite pool;
the learned scorer cannot beat that ceiling. Any prior-combined symbolic control
must use exactly the same prior and coefficient as the learned scorers.

The following are **exploratory resource-allocation gates**, fixed before the
screen's results. They are not significance thresholds or guarantees:

1. **Integrity and support.** All identity/leakage checks must pass. Report the
   number of graphs with informative candidate contrasts in every family. A
   family with fewer than 100 such validation graphs has limited support for a
   family-specific claim; it is not silently removed from aggregate results.
2. **Learnability.** The factor readout must improve known-outcome contrast accuracy
   by at least five percentage points over the training-only prior and show
   improved three-class log loss. Otherwise, first diagnose information and
   representation limits; do not launch larger joint runs solely hoping for scale.
3. **Architectural promise.** To justify a larger architecture comparison, seek an
   A1 advantage of at least two percentage points in paired informative-contrast
   accuracy **and** at least a 5% relative reduction in mean candidate risk regret
   against equally supervised B0, without worse checkability loss. If B0 regret is
   zero or negligible, relative reduction is uninformative; report absolute
   differences and treat the task as saturated. Apply the margins to the mean
   across the three paired head seeds and require the direction of both gains to
   agree in all three. These margins justify additional investigation, not a
   paper claim. If uncertainty spans substantial benefit and harm, the result is
   inconclusive and motivates more evaluation support rather than a larger
   training grid.

Use paired, family-stratified resampling of source graphs to describe uncertainty;
keep all candidates and factors of a sampled graph together. Where duplicate
repair/focal-statement groups can be identified, resample at that group level.
Show each head seed and the range across seeds separately: bootstrap intervals
conditional on a frozen parent do not capture full-training variation. Do not use
significance tests on the much larger number of candidate/factor labels as if
they were independent observations.

Run final head comparisons on one common evaluation device/precision policy.
Report inference cost with candidate construction and symbolic caching explicit.
A readout gain alone establishes neither faster operation nor fewer validator
calls.

## Stage 1: make the supervision shape the repair model

If the screen identifies a learnable and promising task, the next finite stage
trains the encoder and factor pathway with candidate-conditioned supervision.
The initial curriculum is consequence pretraining followed by joint learning,
not immediate high-weight risk fine-tuning:

1. **Consequence learning.** Teach satisfied/violated/unknown outcomes for every
   fixed constraint under training candidates, emphasizing real within-graph
   contrasts and protecting previously satisfied secondary constraints.
2. **Within-graph ranking.** Add pairwise or listwise losses between actions whose
   symbolic risk differs. A pairwise margin is meaningful only when the labels
   distinguish the actions; equal-risk candidates must not become arbitrary
   positives/negatives. Keep graph and constraint contributions normalized.
3. **Verified-action distillation.** Reward the set of actions that satisfy the
   declared repair requirements, instead of forcing every valid alternative to
   imitate one historical edit. Preserve an imitation/proposal anchor and report
   the fidelity cost. Symbolic validity and base preservation are not proof of
   factual correctness.
4. **Joint proposal and factor training.** Let consequence loss reach the shared
   representations and compare pressure enabled versus disabled during training
   from a common permitted initialization. Add a clean message-only intervention
   that holds factor inputs and pooling fixed.

Candidate mining may then use labels **on training rows only** to retain known
repairs, harmful collateral changes, unknown outcomes, and difficult disagreements.
Keep a fixed random component to avoid a self-reinforcing narrow pool. Refresh
mined candidates at declared intervals and record the generator version. The
validation generator and identities stay fixed and label-blind. Augmented edits
receive validator labels from actual execution; an unobserved historical edit is
not automatically a negative action.

At each step, give B0 the same per-constraint targets, candidate budget, training
rows, and hierarchy/completeness evidence. An additional benefit from greater
supervision over original B0 is useful, but architecture attribution requires the
equally supervised control. Historical, consequence, ranking, and distillation
terms should have separately monitored gradients and losses so dense auxiliary
labels cannot silently overwhelm repair learning. The initial scope is a small
predeclared ablation, not an unrestricted search over loss weights.

For the pressure-path mechanism control, pair A1 pressure-on and pressure-off
from the same seeded initialization for every training seed. Hold the factorized
graph, factor executors and auxiliary factor targets, action vocabulary,
capacity, training rows, candidate identities and symbolic outcomes, optimizer,
and checkpoint-selection rule fixed. Only the pressure residual pathway is
switched off. Recompute model-dependent factor states, action features and
normalizers for the off arm; copying pressure-on cached states would test a
feature mismatch instead of the intended training intervention. Evaluate both
arms on identical candidate pools and report proposal coverage separately.
The currently frozen A1/B0 pool includes pressure-on A1 proposals, so a
pressure-off comparison on that pool is conditional on its construction;
replicate a promising effect on a proposal-independent fixed pool before
claiming a general pressure-path benefit. A post-training pressure toggle is
only a distribution-shift diagnostic. Pressure-off retains neural factors, so
this control isolates their explicit messages rather than the entire factor
architecture; the factor-binding control addresses a different mechanism.

Semantic predictions can become an explicit interface for factor messages, but
current violation probability alone is an inadequate gate: a satisfied secondary
constraint must still resist a candidate that would violate it. Candidate
consequences and uncertainty, rather than only the pre-state status, are the
appropriate objects to test. Controlled interventions should replace or alter
those predictions and measure the sign, specificity, and utility of the resulting
repair change.

## Stage 2: confirm a capability that warrants an architecture contribution

Once a mechanism is selected, construct fresh grouped partitions that hold out
combinations of familiar constraint families with overlapping scopes. Define the
combinations from frequencies and semantics before comparing models. Exclude them
wherever they occur among local factors, and retain ordinary-distribution results.
The frozen full-data parents in Stage 0 are not valid initializations for an
unseen-combination or historical-label-efficiency claim; train fresh models and
fit vocabularies/proposals only on permitted data.

For this confirmation, choose the interaction from **training-only** structural
and candidate-support audits, then freeze its exact graph-wiring predicate before
building partitions or comparing models. Use the corrected original-training
population as the source of a new reserved cohort; the original validation
sample and the 10,000 training rows already used for development are not clean
confirmation rows. Keep every row with the same encoded focus triple together
as a minimum grouping rule, and audit stronger duplicate links before freezing
the split. A row with the selected scoped interaction must be absent from model
training wherever that interaction occurs among its local factors. Draw the
confirmation cohort only from previously uninspected source groups, fit
checkpoint-selection data separately, and defer its outcome evaluation until
the model, candidate generator, metrics and analysis are fixed. Rebuild the
training vocabulary and model inputs from the permitted cohort rather than
filtering graphs while reusing full-data-fitted parents or output classes.

The selected factor model and strongest equally supervised control require at
least three independent complete-training seeds, common-device evaluation, and
sample-size planning based on development event rates. Preserve test data for a
single declared confirmation, using a genuinely reserved partition where prior
test inspection prevents that interpretation. Smaller historical-label budgets,
verified factor interventions, or reduced validator-call budgets are secondary
claims to pursue only when their own controls and practical benefit are clear.

### Training-origin confirmation partition frozen on 29 September 2026

The selected interaction is a `conflictWith` and a `type`
factor sharing the **focus predicate**. A graph containing that interaction is
excluded from model training regardless of which family is primary. The event
readout specifically concerns graphs with primary `conflictWith`; opposite-
primary rows are not allowed to leak into training. This choice used only the
training-origin structural and candidate-support audits above. Its larger
eligible cohort and stronger hard-contrast support motivated the choice over
`conflictWith|itemRequiresStatement` before inspecting any newly reserved
outcomes.

Keep every row with the same canonical focus subject in one group. This is
stronger than the minimum identical-focus-triple rule and is feasible under
the completed resource audit. Reproduce the earlier 10,000-row development
sample exactly; any subject group containing one of those rows is barred from
checkpoint selection and confirmation. Event groups are never used for model
training. Among clean event groups, a fixed SHA256 subject-hash allocation
reserves 10% for checkpoint selection and 25% for confirmation; other event
groups are quarantined. Among clean non-event groups, it reserves 3% for
checkpoint selection and 5% for ordinary-distribution confirmation; other
ordinary groups train the models. Non-event groups containing a development
sample row may train, but cannot be evaluation groups. The exact salt,
thresholds, role arrays and source receipts are in the
[partition implementation](../docs-technical/19_factor_consequence_pilot.md).

Partition construction may inspect only original-training source identity,
primary family, subject and the verified structural interaction bitmap. It
must not read historical edit targets or validator/candidate outcomes in the
selection or confirmation cohorts. The confirmation outcome rows stay sealed
until the candidate generator, model/ablation roster, training schedule,
metrics and analysis are fixed. The original validation and test cohorts
remain outside this new confirmation. This partition does not by itself make
the old feature table, output classes, graphs or full-data checkpoints valid:
rebuild them from the permitted training cohort, with an explicit unknown-
term policy for held-out evaluation identities.

The 29 September metadata-only audit of the new expressible checkpoint-
selection split found 7,510 event and 8,149 ordinary rows. The fixed 128-per-
family development sampler would include only 117 event rows, before checking
whether any candidate contrast is informative. Its profile-sized subset is an
engineering and support check, not the grouped interaction readout. For the
final grouped development comparison, cache and evaluate the complete 15,659-
row expressible checkpoint-selection split for each paired parent seed. For
the joint trainer's smaller checkpoint-selection pass, request 128 rows per
primary family and take all available rows in families below that quota;
the selection is determined by source-key hashes, not validator outcomes.
Report
event and ordinary results separately under the frozen source-group roles, as
well as the aggregate, and retain the 1,215 excluded unexpressible historical-
target rows as an explicit coverage denominator. This decision uses role and
family metadata only; no new selection or confirmation validator outcomes were
inspected. The eventual confirmation remains separate and sealed.

For the grouped development comparison, pair A1 and equally supervised B0 on
each source row and its identical candidate pool. The primary uncertainty unit
is the canonical focus subject fixed by the partition, not a candidate, factor
or row. Resample whole subject groups with replacement in 2,000 paired draws
using seed 91427. Preserve the frozen event/ordinary role and use each group's
first source-order row to assign a primary-family bootstrap stratum; keep any
mixed-family subject intact. Report observed A1-minus-B0 differences and
subject-bootstrap intervals separately for event, ordinary and all selection
rows, with per-seed results and full-training seed spread alongside them.
Missing informative contrasts or zero denominators remain explicit. These are
development uncertainty summaries conditional on the trained seeds, not
candidate-level significance tests or confirmation evidence.
Apply the earlier architecture-promise margins specifically to the grouped
event development readout: at least a two-percentage-point mean known-contrast
gain and a 5% relative reduction in mean candidate regret, with no worse
checkability loss and the contrast/regret direction favorable in all three
independent full-training seeds. If B0 regret is negligible or any required
denominator is absent, call the gate inconclusive. Ordinary-selection results
remain a separate distributional check. Passing this exploratory resource gate
would justify the sealed confirmation analysis; it would not itself establish
a paper claim.

Before seeing the grouped event development outcomes, fix the full consequence
training schedule across all three seeds and both A1/B0 arms: 12 head epochs
with patience 4, then eight joint epochs with the first two consequence-only
and a 0.1 historical-imitation anchor thereafter. Use the A30 profile's
eight-row cache extraction batch, four validator workers and 16-row head
batch. The full runs start only if the independent engineering pilot verifies
the gradient paths, both arms' training stability, complete selection replay
and one-seed A30 disk fit with the declared margin and reserve. These resource
checks may stop the run, but the event readout will not be used to choose the
training schedule.

Possible outcomes remain informative. A1 may make consequence information easier
to learn; it may require joint training before that information is useful; or an
equally supervised shared model may match it. The program seeks evidence for a
capability, not a retrospective subset in which the preferred model happens to
win.
