# What the joint consequence pilot establishes

The [supervision protocol](14_factor_consequence_supervision.md) asks whether
typed factors make symbolic feedback more useful than it is for an equally
supervised B0. The first warm-start joint pilot provides a promising repair
signal, but does not yet establish that architectural claim. Its parents were
trained separately before this pilot, only one joint seed was run, and the
validation cache was previously inspected. The [execution record](../docs-technical/19_factor_consequence_pilot.md)
identifies the exact checkpoints, common-device replays and paired analyses.
The earlier three-seed frozen-head screen passed its learnability gate but
failed its predeclared architecture-promise gate: A1's mean contrast and risk
regret were better, while checkability loss was worse and the contrast margin
did not hold for every paired seed. The joint pilot below diagnoses whether
supervision reaching the encoders can change that pattern; it is not a
substitute for the failed gate.

Both models used the same 1,000 training graphs, eight candidate actions per
graph, candidate/constraint validator targets, and two-epoch schedule. On the
960 validation graphs excluded from this pilot's checkpoint selection, the
common-device A30 replay found:

| Measure | A1 factors | B0 | Direction |
| --- | ---: | ---: | --- |
| Primary repair | 82.81% | 76.35% | A1 +6.46 points |
| Known-outcome contrast accuracy | 92.73% | 91.64% | A1 +1.10 points |
| Combined utility regret | 0.0560 | 0.1203 | A1 lower |
| Checkability losses / opportunities | 219 / 40,285 | 169 / 40,285 | A1 higher; paired interval spans zero |
| Consequence macro-family NLL | 0.1004 | 0.0917 | B0 lower |
| Historical imitation micro-F1 | 0.5204 | 0.4592 | A1 higher |

The repair gap was largely present *before* the two new training epochs. On
these same 960 graphs, A1's unchanged parent repaired 82.29%, and B0's
unchanged parent repaired 77.40%. Joint training changed A1 repair by +0.52
points and B0 repair by -1.04 points. The paired difference between those
changes was +1.56 points, with an exploratory family-stratified 95% bootstrap
interval whose lower endpoint is approximately zero. Joint training improved
consequence NLL for both architectures; B0's reduction was larger. It also
preserved A1's exact semantic action rate much better than B0's, an observation
worth replicating rather than treating as proof of a factor mechanism.

The repair advantage has a candidate-support limit. Among 16 A1-only
repair-with-checkability-loss cases in the 320 checkpoint-selection graphs,
13 `conflictWith` cases offered no action among the original eight that both
repaired the primary constraint and preserved checkability. Adding up to 80
label-blind proposals to those *selected failures* exposed a safe repair in
only one case, and even that action regressed a secondary constraint. In the
960 complementary validation graphs, 36 A1-only bad-repair rows included just
three with any checkability-safe repair in the original eight-action pool.
The support problem is concentrated: none of the 96 `oneOf` graphs has a
*base-preserving* primary repair among eight candidates, and only 34 of 96
`conflictWith` graphs have a checkability-safe, base-preserving repair. A1
repaired 81/96 `conflictWith`
graphs versus B0's 35/96, while losing more checkability on that family.
Within the 34 `conflictWith` graphs where the original pool did contain a
checkability-safe repair, A1 selected one in 32 cases and B0 in 17. This is
an exploratory, oracle-support stratum identified after inspecting validation;
it motivates a predeclared feasible-conflict test rather than a paper claim
from this subset.
The `oneOf` limitation is partly a metric mismatch rather than just a narrow
pool. For 20 identity-hash-selected `oneOf` validation graphs, every pool had
a symbolic primary fix, but none preserved the original invalid base triple.
At budget 16, 13/20 had a paired edit that deleted the focus statement and
added a different object for the same encoded subject and predicate, with no
measured checkability loss or secondary regression. The present
base-preserving repair measure still counts all of them as failures. These
diagnostics cannot establish factual correctness of the new objects or
fresh-test support, but they show why
reweighting a ranking loss over the current pool cannot cure most of these
observed losses.
An audit of all 128 registered `oneOf` validation pools reinforces this
distinction: 128 contain some symbolic primary fix, none contains a
base-preserving primary fix, 42 contain an encoded focus replacement, and 20
contain one without checkability loss or secondary regression. These are
inspected validation rows. An encoded replacement is only a candidate action;
the audit does not establish that its new object is factually correct.
The analogous registered training pools contain an encoded replacement in
317/1,000 `oneOf` graphs, of which 162 have one without the measured collateral
effects. Thus replacement-aware supervision has nonzero training support,
but the current eight-action proposal pool still lacks that type of action on
most `oneOf` graphs. A shared label-blind candidate expansion is necessary
before judging whether either model can learn the behavior at scale.
On the 96 complementary `oneOf` validation graphs, both joint scorers selected
zero raw primary fixes under the current risk policy, even though each pool
contains one. Every such fix loses the original base triple and therefore
receives the policy's full base-loss penalty. This is a policy/metric conflict
that needs a separately named replacement-aware readout before attributing the
zero repair rate to either architecture.

Before another repair-learning comparison, define and register a
replacement-aware `oneOf` readout that distinguishes a paired correction from
deletion-only; retain the original base-preserving measure alongside it. For
the immediate exploratory diagnostic, a candidate is a structural paired
replacement only when its six encoded slots specify one addition and one
deletion, both subject and predicate IDs match, the object IDs differ, and
the exact base-preservation flag says the base disappears. These conditions
use only the proposed action and exact action geometry, not the candidate's
post-edit validator outcome. Waive the existing unit base-loss penalty for
such actions in a separately named selection utility; retain that penalty for
pure deletions and retain the original EPPF measure unchanged. Keep the
primary and secondary risk weights at 1 and 0.5, use no proposal prior, and
apply the rule identically to A1 and equally supervised B0. First report
symbolic-oracle support and the original choices on the complete 128-row
`oneOf` development set and the 96-row checkpoint-selection complement.
The validation data are already inspected, so this policy analysis can only
shape a later predeclared fresh evaluation, not serve as confirmatory evidence.
The symbolic ceiling makes the consequence of the policy concrete: on all 128
`oneOf` development graphs, the original utility's symbolic oracle selects
zero primary fixes, while the paired-replacement utility's oracle selects 42,
including 20 without measured checkability loss or secondary regression.
The corresponding counts on the 96 checkpoint-selection-complement graphs
are zero versus 32, including 17 without those collateral effects. This is
an attainable-pool ceiling, not evidence that either learned model can rank
those actions or that the new objects are true.
Replaying the fixed joint A1 and B0 checkpoints with this shared policy
selected all 42 available `oneOf` structural fixes on the complete 128-row
development set, including the 20 without measured collateral effects. On
the 96-row complement, each selected all 32 available fixes, including the
17 without those effects. Their primary-repair outcomes were identical on
every `oneOf` row, though they chose the same candidate action on only 83/128
rows. This readout shows that the old policy hid useful learned consequence
predictions from *both* models; it does not reveal a factor-architecture
advantage. The eight-action pool's limited replacement coverage is now the
main obstacle for this family, and its factual correctness remains unverified.
For `conflictWith`, the next Stage 1 intervention should measure and improve the
availability of useful actions with a shared, label-blind proposal generator
on a declared development population. Apply it identically to A1 and B0, record safe-repair
and harmful-action support before fitting, then test consequence learning,
within-graph ranking and verified-action distillation against the strongest
equally supervised B0. Training may use validator labels to mine examples;
evaluation proposals must not use those labels. A pressure-path ablation can
test adaptation from the existing A1 checkpoint. In the matched two-epoch
warm-start pilot, pressure-on and pressure-off A1 both repaired 83.75% of the
320 checkpoint-selection graphs; their paired repair interval spans either
direction. Pressure-off had slightly lower consequence NLL, while pressure-on
had slightly better known-outcome contrast accuracy. On the 960 complementary
validation graphs, pressure-on repaired 82.81% versus 82.40% pressure-off;
their paired repair interval again spans zero and checkability loss was nearly
identical. Pressure-on selected the exact semantic action 1.67 percentage
points more often, while pressure-off retained the lower consequence NLL.
This does not support a clear primary-repair benefit from the explicit pressure
messages under that adaptation schedule. A message-specific claim requires
training pressure-on and pressure-off arms from a common permitted
initialization with the other factor
inputs held fixed. Stage 2 still requires fresh grouped partitions and
independent full-training seeds.

## Expanded `oneOf` supervision pilot (exploratory)

The original eight-action pools hide a candidate-support problem. A shared,
label-blind expansion to 16 actions exposes an encoded focus replacement that
fixes the primary validator in 960/1,000 training graphs and 92/96
checkpoint-selection-complement validation graphs. Of these, 590 and 60,
respectively, have no measured checkability loss or secondary regression. The
original eight-action counts were 317/1,000 and 32/96 for fixes, and 162 and
17 for fixes without those measured collateral effects. No replacement
preserves the original invalid triple, so the original EPPF measure remains
zero by definition. A symbolic fix does not establish that the proposed new
object is factually true.

With the warm-started joint checkpoints held fixed, the replacement-aware
policy selects a primary fix on 42/96 validation graphs for A1 and 63/96 for
B0; the corresponding no-measured-collateral counts are 18 and 42. Both select
zero fixes under the original base-loss policy. Thus the expanded pool reveals
learnable signal but currently favors B0. It would be misleading to claim a
factor advantage from the pool or policy correction alone.

The matched *learning* pilot used exactly the same 16 action candidates,
symbolic three-class factor labels, loss weights and replacement-aware policy
for A1 and B0. It warm-started each from its existing two-epoch joint checkpoint
and trained for two further epochs on all 1,000 expanded `oneOf` training graphs.
The fixed objective was weighted factor-outcome cross-entropy plus 0.5 times
cross-entropy on factors whose labels vary within the action pool, plus 0.2
times a listwise loss that places mass on the minimum measured-risk action set.
The risk used primary weight 1, secondary-preservation weight 0.5, and the
structural paired-replacement base-loss waiver. Epoch 2 added the same 0.1
historical imitation anchor in both arms. The final epoch was the evaluation
checkpoint; the 96 already-inspected complementary validation graphs were
diagnostic only and did not select coefficients or checkpoints.

The common-device final replay agrees with both original-host action readouts
on all 96 graphs. A1 improved from 42 to **84** primary fixes, and B0 from 63
to **87**. Fixes without measured collateral effects rose from 18 to **56** for
A1 and from 42 to **57** for B0, against a pool ceiling of 60. Both models
selected 92 structural replacements, lost checkability on 34/3,862
opportunities, and made no secondary regression. A1 and B0 chose the same
candidate in 91/96 graphs; among the five disagreements, B0 fixed the primary
constraint in three cases where A1 did not, while two disagreements had the
same measured outcome. Final factor-outcome NLL was 0.086 for A1 versus 0.066
for B0. The selected edits had the same historical-fidelity micro-F1 of
0.708 in both arms; the desired pattern of worse imitation but better
validator outcomes for A1 has not emerged. The exploratory paired bootstrap
interval for A1 minus B0 primary
fixes is −7 to 0 graphs. The strongest supported conclusion is that richer
validator supervision and the corrected action policy help **both** models,
largely closing the original A1 gap but not demonstrating a factor-specific
advantage. The validation set was inspected during design, the encoders and
heads were warm-started, and factual truth of replacement objects remains
unverified. A positive mechanism claim still requires independent seeds, a
fresh grouped test, and an ablation that isolates the factor pathway.

The next resource gate is `conflictWith`. The earlier eight-action development
pool offered a checkability-safe, base-preserving repair in only 34/96
complementary graphs. Within those 34, A1 selected one in 32 cases and B0 in
17, but this feasible subset was identified after inspecting validation and
cannot be used as a confirmatory result. Before fitting another scorer, expand
the entire 96-graph complementary `conflictWith` pool with the same label-blind
deterministic/A1/B0 proposal streams and measure checkability-safe,
base-preserving repair availability at 8, 16 and 32 actions, reporting
secondary regressions separately. If at least half the graphs have such a
repair at 32, proceed to a matched A1/B0 validator-supervised learning pilot on the training
split; otherwise improve shared candidate generation first. This threshold is
an exploratory resource decision, not a statistical test. A future factor
claim should test harder interactions among simultaneous constraints on a
predeclared grouped holdout, with an equally supervised B0 and a factor-path
ablation, rather than report only the favorable feasible subset.

That gate failed for the generic pool: the checkability-safe,
base-preserving support is **34/96** at eight actions, **39/96** at 16, and
**39/96** at 32. Requiring no secondary regression gives 28, 29 and 29.
At 32 actions, 92/96 graphs do contain some base-preserving primary fix, but
in 53 of those graphs every such action loses checkability; four graphs have
no base-preserving fix at all. Expanding the same generic proposal streams
therefore does little to create the desired safe actions. No matched scorer
training should be launched on this pool under the declared gate. The next
mechanistic audit must examine the conflicting statement and the secondary
factors in those 53 graphs to distinguish missing neighborhood-preserving
edits from a true validator tradeoff. A factor-conditioned proposal pathway
could be worth testing only after its action grammar and factual-validity
limits are explicit, and its candidates would still need to be given to an
equally supervised B0 control.

Increasing the same generic pool again to 80 actions raised checkability-safe
support only to **40/96** and left no-secondary-regression support at **29/96**;
the first 32 actions and their validator outcomes exactly matched the prior
audit. In the 53 cases where the best available base-preserving fix lost
checkability, the lost factors spanned multiple families: `type` in 30 graphs,
`conflictWith` in 28, `itemRequiresStatement` in 22, `single` in 21, and
`distinct` in 17. Across those graphs, 166 previously satisfied and 57
previously violated factor instances became unknown under the best such fix.
The best base-preserving fix was delete-only in 84/92 graphs with a fix; paired
edits accounted for eight. This is evidence of a broad interaction with
secondary checks under the current action grammar, not proof that a safe edit
is impossible. A next candidate-generation study should test whether paired
edits can preserve the needed evidence while resolving the conflict, with the
same candidate pool and factual-validity checks for A1 and B0.

The validator's reason trace narrows the mechanism: all 53 best observed
base-preserving fixes were applicable, with no unresolved operation. In 46
graphs, at least one secondary factor became unknown because it no longer had
an applicable non-exempt anchor; seven graphs instead had incomplete local or
hierarchy evidence. This is a property of the current edits and bounded
validator, not proof that every possible edit must lose checkability. It also
means that treating those unknown outcomes as successes would erase a real
evaluation distinction.

A small action-grammar probe crosses the first 12 add-only and first 12
delete-only atoms already proposed without labels in each of 20
identity-hash-selected development graphs. It excludes existing actions and
uses validator outcomes only *after* constructing the pairs. If this reveals
at least two additional base-preserving primary fixes that both retain
checkability and avoid secondary regressions, expand the audit to all 96
graphs before any learning run. Otherwise, a wider Cartesian pool is not a
promising next training input. Even a symbolically safe new addition is not
known to be factually true; factual grounding must be audited before a paper
claim.

The probe generated 161 previously absent paired actions, yet
checkability-safe support remained **9/20** and support with no secondary
regression remained **8/20**. The new pairs yielded no fully safe fix on a
previously unsupported graph. Eleven of the 20 pools contained no add-only
atom to pair with a deletion. The declared resource gate was missed, so
expanding this same cross-product to all 96 graphs is not justified.

The corrected training split contains 106,965 verified `conflictWith` repairs:
88,123 delete-only and 18,842 paired. Every paired edit adds a statement about
the focus subject, and 9,449 preserve the original focus statement. Among
those base-preserving historical edits, 6,801/9,449 paired edits and
12,531/51,774 delete-only edits preserve checkability and avoid measured
secondary regressions. This is a descriptive association in the recorded
edits, not a causal paired-action advantage; the shapes occur in different
cases. It establishes that useful paired actions exist in the training
distribution despite the current generic pool's poor addition coverage.

The 53-case validator trace locates the conflict more precisely. All 216
secondary factors that lost an applicable anchor did so on the predicate
deleted from the focus subject. In 42 of the 46 affected graphs, the primary
rule is unqualified: any statement on that conflict predicate for the focus
subject violates the primary constraint. A same-subject replacement on that
predicate cannot satisfy both requirements under the current validator. Other
possible edits and the factual truth of new statements remain open. Candidate
generation should distinguish feasible repairs from real tradeoffs rather than
promise universal safe support.

Before fitting another scorer, make one *diagnostic-only* comparison on the
same 96 already-inspected validation graphs: evaluate the recorded historical
edit without injecting it into the label-blind pool, and count how many graphs
without a fully safe cap-80 proposal nonetheless have a fully safe historical
edit. If at least eight such graphs exist, pursue a shared addition generator
learned from training edits; otherwise prioritize calibrated tradeoff and
abstention decisions on the current action grammar. This is an exploratory
resource gate and does not turn historical edits into admissible validation
proposals or a confirmatory result.

That diagnostic gate failed. On the 96 inspected graphs, the historical edit
was fully safe in 24, while the label-blind cap-80 pool contained a fully safe
action in 29. **Every historically fully safe graph was already supported by
the pool**; historical actions added zero newly fully safe graphs. The same
zero-gain result holds if secondary regressions are ignored and only
checkability is required. A generator that simply learns to imitate these
historical additions has no demonstrated route to broadening symbolic safe
support on this sample. The next controlled learning question is whether typed
factors improve *recognition* of repairability and calibrated tradeoff decisions
over an equally supervised B0 on identical candidates, including cases where
no currently supported action meets all constraints.

The next finite screen uses the six completed frozen-encoder consequence heads
(A1 and B0, seeds 42–44) on the **same original eight candidates** for the
96 complementary `conflictWith` validation graphs. The score of a candidate
is the minimum predicted probability of its required factor events: primary
satisfaction; continued satisfaction of every previously satisfied secondary
factor; and continued checkability of every previously violated secondary
factor. A candidate that removes the focus statement scores zero. The graph
score is the maximum candidate score. This score uses no post-edit validator
label at inference. Report graph-level AUROC for whether any fully safe action
exists, within-graph safe-versus-unsafe pair ranking, and safe selection among
graphs with support, paired by source graph for A1 and B0. Do not interpret
the bottleneck score as a calibrated probability. Proceed toward a larger
selective-decision experiment only if A1 exceeds B0 in all three seeds on
both AUROC and pair ranking, with mean margins at least 0.03 and 0.05,
respectively. This familiar, checkpoint-inspected validation split remains
exploratory even if the screen passes.

The frozen-head screen passed that development gate. On the 96 common graphs,
28 contain a fully safe action among the original eight candidates. A1's
graph-level safe-option AUROC was **0.829, 0.750, 0.780** across seeds 42–44;
B0's was **0.716, 0.449, 0.639**. Within the 28 graphs with both safe and
unsafe candidates, A1's mean pair-ranking accuracy was **0.918, 0.884,
0.925** versus B0's **0.761, 0.774, 0.871**. A1 selected a fully safe action
on 24, 22 and 19 of those 28 graphs; B0 did so on 9, 12 and 19. Both
predeclared ranking margins have the A1 direction in all seeds, and the
average margins exceed the gate. This is a narrower capability than primary
repair alone: factor structure may help recognize collateral consequences
even when B0 wins on broad primary-fix or historical-imitation metrics. The
input representations, warm starts, checkpoint-selected inspected validation,
and score construction still prevent an architecture claim. A pressure-path
ablation with matched inputs and a fresh grouped test are required next.
Paired source-graph resampling across the fixed six heads gives an average
A1-minus-B0 AUROC margin of **0.185** (95% percentile interval **0.051 to
0.321**) and a within-graph pair-ranking margin of **0.107** (**0.053 to
0.161**). These intervals condition on the selected heads and do not include
independent parent-training or validation-selection uncertainty.

One inexpensive mechanism diagnostic precedes any new training: re-score the
same frozen A1 heads after cyclically shifting their cached factor-state
vectors *within each constraint family on each graph*, while retaining the
candidate edits, factor metadata, parent scores, head weights and all labels
unchanged. This breaks the local factor-to-state alignment without changing
which family owns each vector. Verify that the unmodified replay exactly
reproduces the completed A1 scores, then report how many factor positions were
actually moved and the change in the three repairability readouts for every
seed. A drop is evidence that local factor-state alignment contributes to
this readout, but this test-time perturbation is distribution shift and cannot
substitute for a retrained, matched pathway ablation. If there is no material
drop, do not attribute the developmental A1/B0 difference to local factor
states.

The fixed-head alignment diagnostic reproduced every original A1 candidate
score, then moved 7,057/7,192 factor-state positions among constraints of the
same family. The altered heads' graph-level safe-option AUROC fell to **0.492,
0.505, 0.457** across seeds 42–44, with within-graph safe-action ranking
**0.699, 0.633, 0.641** and safe selections **7, 7, 6** of 28 supported
graphs. The original aligned readouts were 0.829/0.750/0.780 AUROC,
0.918/0.884/0.925 ranking, and 24/22/19 safe selections. This is strong
evidence that the trained heads use factor-specific state alignment, but the
shifted vectors are unfamiliar at test time. A train-and-evaluate ablation is
needed to separate useful local structure from sensitivity to perturbation.

If local alignment matters in that diagnostic, train a matched A1 head
ablation from scratch on the same frozen cache for seeds 42–44. Replace each
factor-state vector by the *within-family mean on its graph* in both training
and validation, before fitting training-only normalizers; leave candidate
features, factor metadata, labels, optimizer, parameter budget and checkpoint
rule unchanged. This ablation retains graph-level family information but
removes local factor-state distinctions. Compare its safe-option AUROC,
within-graph safe-action ranking and supported-graph safe selection against
the original aligned A1 heads. The existing equally supervised B0 remains the
external control. This is still a frozen-parent representation test, not a
pressure-message or fresh end-to-end architecture ablation.

As a score-construction sensitivity check, replay the same six frozen heads
and 96 candidate pools with two additional, fixed ways to aggregate predicted
factor events: the geometric mean of all required-event probabilities and the
original primary-plus-secondary risk from the consequence probe. Also report
primary-satisfaction probability alone. Keep the exact same fully safe labels,
base-preservation rule, seeds and readouts. The bottleneck replay must match
the registered scores. These alternatives are diagnostics, not coefficients
to tune on inspected validation; report all directions, including any that
favor B0.

One further fixed-pool diagnostic isolates the harder decision within the
original eight actions. On each of the 96 inspected graphs, compare the
registered bottleneck scores of fully safe actions against (a) unsafe actions
that still preserve the focus statement and (b) unsafe actions that preserve
the focus statement **and** fix the primary constraint but lose checkability
or regress a secondary constraint. Average pair accuracy by graph, reporting
the number of informative graphs for each contrast. These categories use
validator outcomes only for analysis, never for scoring or candidate
membership. If support is small or the A1 advantage vanishes on (b), avoid
claiming that the factor pathway specifically recognizes collateral harm.

The sensitivity replay reproduced the bottleneck scores exactly. A1 exceeded
B0 on graph-level safe-option AUROC in all three seeds for **each** of the four
fixed scores. Within-graph safe-action ranking favored A1 in every seed under
the bottleneck, original-risk and primary-only scores. The geometric mean
favored B0 in seed 44 by 0.108, despite favoring A1 in seeds 42 and 43.
Thus the development signal is not created solely by the bottleneck rule, but
it is also not exclusive to an explicit collateral-factor aggregation. The
mechanistic attribution must rest on matched feature/pathway interventions,
not on choosing the most favorable score.

The hard-pair audit leaves the collateral-specific claim unproven. Against
unsafe base-preserving actions, A1's mean safe-action pair accuracy was
**0.887, 0.845, 0.900** across seeds versus B0's **0.695, 0.706, 0.831**,
on all 28 informative graphs. Yet only **three** graphs in the eight-action
pool contain both a fully safe action and an unsafe *primary-fixing*
base-preserving action; their A1-minus-B0 directions were −0.125, 0 and
+0.208. The existing cap-80 expansion raises that hard contrast count only
to **four** graphs. Thus the observed factor advantage concerns safe-option
recognition and ranking within the bounded pool; there is insufficient
evidence that it specifically distinguishes collateral damage among
alternative primary fixes. A future mechanism test needs a label-blind
challenge pool rich in both safe and collateral-harming primary repairs,
with the same candidates for A1 and B0 and a factual-validity audit for
proposed additions.

A deployment-oriented, threshold-free screen will rank the same 96 graphs by
each frozen head's registered bottleneck graph score and attempt the top
**10, 20 and 30** repairs, selecting that head's top candidate on each.
Report fully safe selected actions, unsafe selected actions and precision at
each fixed budget for every A1/B0 seed. This joins feasibility recognition
with action choice while avoiding a validation-tuned probability threshold.
It remains a development diagnostic: the score is not calibrated and the
heads were selected using this familiar validation split.

The fixed-budget readout gives a practical view of the ranking signal. In the
top 10 attempted graphs, A1 selected **8/8/5** fully safe repairs across seeds
42–44, versus B0's **3/0/3**. At 20 attempts, A1 selected **12/14/9** versus
B0's **6/0/8**. At 30, the counts were **16/15/11** versus **8/1/12**; B0
edged A1 by one in seed 44. No threshold was fitted to these graphs. The
direction is favorable to A1 at the smaller budgets but variable across
seeds, and the inspected validation split remains unsuitable for a paper
claim about deployment safety.

The **retrained** within-family-mean ablation gives a more direct test of
whether local factor states contribute to this developmental capability. It
replaces each A1 factor-state vector by the mean for its factor family on the
same graph during both head training and evaluation, while retaining family
identity, factor metadata, candidate features, labels, head size, training
schedule and checkpoint rule. On the 96 common `conflictWith` graphs, the
common-device replay found (seeds 42/43/44):

| Readout | Aligned A1 | Retrained mean-state A1 | Equally supervised B0 |
| --- | --- | --- | --- |
| Graph-level safe-option AUROC | .829/.750/.780 | .672/.706/.758 | .716/.449/.639 |
| Within-graph safe/unsafe action ranking | .918/.884/.925 | .700/.754/.663 | .761/.774/.871 |
| Fully safe selections among 28 supported graphs | 24/22/19 | 11/13/5 | 9/12/19 |

On all 1,280 validation graphs, aligned A1's macro-family consequence NLL
was .115/.106/.108 versus .148/.143/.146 for retrained mean-state A1. The
transformation changed 7,055 of 7,192 factor vectors in the 96-graph
repairability subset. Paired resampling of source graphs gives an average
aligned-minus-ablated within-graph ranking gain of **.203** (95% percentile
interval **.143 to .265**) and a supported-graph safe-selection-rate gain of
**.429** (**.276 to .583**). The graph-level AUROC gain is **.074** with an
interval of **−.001 to .154**. This supports a narrower mechanism statement:
the frozen A1 consequence head uses *local factor-state distinctions* to rank
safe options, beyond family identity and shared action metadata. It does not
show that pressure messages caused those states, nor that the full A1
architecture will beat B0 on a fresh grouped test. The heads and graph sample
are development selections, and the bootstrap conditions on their fixed
checkpoints. The hard primary-fix contrast remains too sparse to claim that
the pathway specifically recognizes collateral harm between alternative
primary fixes.

The next matched development control asks whether this loss is specifically
about the *binding* between a factor and its state, rather than simply removing
within-family state variation. Before viewing its result, fix a deterministic
source-key-and-family rotation of factor states within each graph. Every family
with at least two factors receives a nonzero cyclic shift, so no state remains
in its original factor position; singleton families remain unchanged. Apply
the same label-blind transformation in head training and validation. Unlike
family means, this
retains the exact multiset of states in every graph and should preserve the
training normalizer apart from floating-point summation order. Retain the
same three seeds, parent representations, candidate pools, head size, loss,
optimizer, epochs and checkpoint rule. Replay on the same device and compare
to aligned A1, mean-state A1 and equally supervised B0. The primary diagnostic
is within-graph safe-action ranking; supported-graph safe selection is the
decision-level co-primary readout, with graph AUROC and full validation
consequence NLL reported as context. A mean aligned-minus-rotated ranking
gain of at least .10 and a safe-selection-rate gain of at least .20, both
positive in all three seeds, would justify advancing this binding hypothesis
to fresh-data testing. These are exploratory resource gates on the already
inspected development set, not confirmatory significance thresholds.

The retrained binding control has now completed and **passes that development
gate**. On the same 96 `conflictWith` graphs, with 28 supporting at least one
fully safe candidate, the three seeds give:

| Readout | Aligned A1 | Retrained deranged-state A1 | Equally supervised B0 |
| --- | --- | --- | --- |
| Graph-level safe-option AUROC | .829/.750/.780 | .671/.684/.654 | .716/.449/.639 |
| Within-graph safe/unsafe action ranking | .918/.884/.925 | .767/.785/.569 | .761/.774/.871 |
| Fully safe selections among 28 supported graphs | 24/22/19 | 12/17/4 | 9/12/19 |

Aligned A1 exceeds the deranged control on all three readouts in every seed.
The mean aligned-minus-deranged gain is **.202** for within-graph ranking and
**.381** for supported-graph safe-selection rate; the respective paired
5,000-draw, source-graph bootstrap 95% percentile intervals are **.137 to
.266** and **.232 to .530**. Graph AUROC gains by .117 on average (interval
.035 to .199). Full-validation macro-family consequence NLL is
.115/.106/.108 for aligned A1 versus .173/.164/.171 for the deranged heads
(lower is better). The control preserved each graph's exact within-family
state multiset, factor-family identity, all action data, and the aligned
heads' training statistics; it changed the state-to-factor assignment during
both head training and evaluation. This is stronger evidence that the frozen
A1 head uses the *binding* of local factor states to their constraints, not
only the presence of a collection of state vectors.

This remains a mechanism result on selected heads, frozen parent encoders and
an inspected development split. The bootstrap treats those heads as fixed;
it does not estimate new full-model training variability. The control also
does not establish that learned pressure messages created the useful states,
or that A1 beats equally supervised B0 on a fresh grouped test. The hard
alternative-primary-fix contrast is too sparse in this pool to attribute the
gain specifically to collateral-harm avoidance. The next confirmatory step
is independent full-model seeds with a predeclared grouped holdout, matched
supervision and candidate pools, and an intact-versus-deranged factor-path
comparison. The [execution record](../docs-technical/19_factor_consequence_pilot.md)
contains the checkpoint and checksum receipts.

A training-only support audit cautions against defining the eventual grouped
holdout by family names alone. In the verified 10,000-graph training sample,
`conflictWith` and `type` occur together in 9,053 graphs, and 689 graphs contain
all ten factor families. Excluding every graph with a common pair would remove
much of the training data and muddle the comparison. The holdout needs a
specified local scope interaction and an exact overlap audit; shared
constrained-property IDs are only a preliminary proxy. The execution record
contains the audit counts and provenance.

A second training-only resource audit will count, within the fixed eight-action
pool, graphs that contain a base-preserving primary fix with no observed
secondary regression or checkability loss, graphs with a harmful primary fix,
and graphs with **both**. This establishes whether the existing training
sample can even teach the hard safe-versus-harmful primary-fix distinction.
Its labels are used only for this training-support audit, never to alter
evaluation candidate membership. Unknown outcomes and factual validity remain
outside that narrower proxy.

The completed training-only audit confirms the contrast bottleneck. Among
1,000 sampled primary-`conflictWith` training graphs, 917 have a
base-preserving primary fix in the original eight actions, 316 have one with
no observed secondary regression or checkability loss, and 646 have a harmful
one. Only **45** contain *both* kinds of primary fix. Across all ten primary
families, the both-kind count is **155/10,000**; primary-`oneOf` contributes
zero because its repairs cannot preserve the original invalid base triple.
The most frequent primary-fix secondary regressions in this sample are
`conflictWith`→`type` (160 graphs) and
`conflictWith`→`itemRequiresStatement` (85). These counts support targeted
training-pool construction, but do not by themselves define a clean grouped
holdout or prove a model has learned the hard distinction. The proxy does not
certify factual truth or all unknown-outcome behavior.

An exact training-only graph-wiring audit sharpens the grouped-holdout and
candidate-support problem. Of the same 10,000 sampled training graphs, 9,818
contain some pair of different factor families sharing a local predicate
occurrence; 9,247 have a pair sharing the focus predicate. The
`conflictWith|type` pair shares a local predicate in 8,587 graphs and the
focus predicate in 4,727. In 1,142 graphs one of these two families is primary
and both touch the focus predicate. Yet only **36** of those graphs have two
base-preserving primary-fixing actions in the fixed eight-action pool such
that one preserves and another worsens the *same* previously satisfied
secondary factor. The analogous count for
`conflictWith|itemRequiresStatement` is **11** among 987 primary-focus-overlap
graphs. These are training-sample resource counts, not validation effects or
exact full-safety labels. They show that simply holding out a frequent family
pair would discard much of training, while the most relevant consequence
contrast remains too thin in the current pool. The planned grouped test should
fix a precise scoped interaction using the completed full training-population
structural index and the candidate-support audit. Safe-option *feasibility
recognition* and abstention remain
testable when the candidate pool contains graphs both with and without a safe
action; a specific collateral-ranking claim additionally needs enough
safe-versus-harmful alternatives within the same graph. Do not conflate those
two estimands or manufacture supposedly safe edits when the bounded validator
imposes a real tradeoff. The [execution record](../docs-technical/19_factor_consequence_pilot.md)
binds this audit to source and graph checksums.

The full corrected original-training census verifies that this split is
feasible at useful scale without consulting validation or test outcomes. A
primary-focus `conflictWith|type` overlap occurs in 117,807 of 854,576
training graphs; `conflictWith|itemRequiresStatement` occurs in 85,965. If
focus triples are kept intact, 111,795 and 81,250 respective event groups
have no row in the already-inspected 10,000-graph training sample, covering
116,537 and 84,900 event rows. The corresponding structural exclusions leave
736,276 and 768,207 ordinary training rows. This makes either scoped event a
plausible reserved-cohort definition, while stronger duplicate grouping and
the safe-option outcome mix still need to be checked before choosing one.
Frequency alone cannot select the scientific target: the first question is
whether the existing action pool supplies both feasible and infeasible graphs
and, for the stricter claim, enough safe/harmful alternatives within graphs.

The training-only feasibility audit answers the first question for the
original eight-action pool, but exposes an asymmetry that must govern the
test definition. Among 1,142 sampled graphs where a `conflictWith` factor and
a `type` factor share the focus predicate and one is primary, 526 offer a
fully safe action and 616 do not. When **`conflictWith` is primary**, however,
only 144 of 744 offer one; when `type` is primary, 382 of 398 do. For
`conflictWith|itemRequiresStatement`, the primary-`conflictWith` stratum has
103 safe-supported and 328 unsupported graphs out of 431, while the opposite
direction has 531 supported and 25 unsupported out of 556. Every supported
graph also offers an unsafe alternative, so action ranking can be measured
conditional on feasibility. These are bounded-validator labels from the
already-used training sample, not new generalization evidence. A pooled
interaction result would largely test the easier non-conflict primary task;
the planned comparison should specify primary direction and report both
feasibility recognition and supported-graph action selection separately.

The full training-only direction audit finds 80,902 primary-`conflictWith`
graphs with a focus-scoped `conflictWith|type` interaction, of which 80,041
belong to focus-triple groups untouched by the development sample. The
corresponding `conflictWith|itemRequiresStatement` counts are 48,684 and
48,177. This favors `conflictWith|type` as the provisional confirmation
target because it supplies a larger conflict-primary cohort and more of the
rare same-secondary collateral contrasts in the existing training pool.
The interaction has not been frozen: stronger duplicate grouping and the
candidate generator still need a final protocol. Crucially, a model trained
for a focus-overlap holdout must exclude **all** graphs with that focus
interaction, including opposite-primary cases. Excluding only the planned
primary-`conflictWith` evaluation rows would leak the interaction into
training. For `conflictWith|type`, the broader focus exclusion leaves 331,142
ordinary original-training graphs before removing inspected development
groups; 305,883 lie in focus-triple groups with no inspected example.

A stronger subject-level closure still leaves 317,495 ordinary training
graphs and 79,720 previously uninspected primary-`conflictWith` event graphs
eligible for a reserved cohort. This supports subject grouping as a feasible
defense against exact focus-triple and same-subject leakage. It also changes
the distribution: only 1,783 primary-`oneOf` training graphs remain after
the broad exclusion. The confirmatory interpretation should therefore center
on the specified interaction and report ordinary-family support honestly;
it should not promise a broad ten-family result from this partition. This is
still a resource audit, not an assigned test set or proof that different
subjects lack semantic near-duplicates.

## Exploratory grouped-pilot predicate coverage

The new grouped partition also changes neural feature coverage. Under the
frozen threshold-100 input table, the focus predicate maps to the unknown
feature in 167/18,743 primary-`conflictWith` training rows, versus
1,293/7,510 grouped-event selection rows and 4/612 ordinary selection rows
with the same primary family. This is a material distribution shift for the
declared interaction. It is a possible source of difficulty for both models,
and future grouped results should report feature coverage rather than
attributing every error to factor-message learning.

It does **not** by itself explain A1's unfavorable action choices in the
already-inspected 95-row joint-profile event sample. Of the 74 event rows
whose predicate feature is known, A1 selected an evidence-preserving primary
fix in 4 and B0 in 11; mean candidate regret was 0.881 versus 0.786. On the
21 rows with an unknown predicate feature, both selected such a fix in 2 and
mean regret was 0.833 versus 0.831. This post-result stratification is small
and exploratory. It narrows a diagnostic hypothesis, not the predeclared
three-seed grouped comparison or the sealed confirmation protocol. The
receipt and method are recorded in the [execution guide](../docs-technical/19_factor_consequence_pilot.md).

## Full grouped head readout: benefit with a checkability tradeoff

The first complete full-training paired **head** seed changes the earlier
profile picture, but does not settle the architecture claim. On the grouped
event selection rows, the factor-supervised A1 representation with the same
candidate-outcome head supervision as B0 makes substantially more
evidence-preserving primary fixes and has lower candidate regret. The gain is
spread over many canonical subjects, not one large cluster. A1 also loses
checkability more often than B0 on those same rows, so this head-stage result
would fail the no-worse-checkability part of the declared resource gate if it
persisted in the joint replay. The event/ordinary split is essential: both
heads perform much better on ordinary rows, making an aggregate score a poor
measure of the intended interaction.

Repeating the completed-head diagnostic at the joint replay's zero B0
proposal-prior coefficient strengthens A1's event primary-fix advantage but
widens its event checkability cost. This sensitivity does not change the
frozen joint protocol or turn a single head seed into a passed gate.

At the `0.05` B0 proposal-prior coefficient, the fixed pool itself does not
explain most A1 event misses. The exact-symbolic selector chooses an
evidence-preserving primary fix on 6,186 event rows, while
the learned A1 head chooses one on only 2,609; it misses 3,577 rows where the
symbolic choice demonstrates that such an option exists. This motivates
diagnosing critical-factor prediction, calibration, and action-level risk
aggregation before changing the candidate generator. The current readout
cannot separate those mechanisms, nor factor-message pathways from A1's
additional factor supervision. The frozen joint comparison, independent seeds,
and matched pressure-off control remain decisive. Artifact receipts and exact
per-role numbers are in the [execution guide](../docs-technical/19_factor_consequence_pilot.md).

A separate, explicitly exploratory hypothesis follows from the frozen risk
contract. Selection risk charges primary non-satisfaction, half the mean
non-satisfaction of **previously satisfied** secondary factors, and base
disappearance. The reported checkability loss instead counts known-to-unknown
transitions for **all** previously known factors. In particular, losing
checkability on a previously violated nonprimary factor has no direct term in
the selection risk. A new candidate-level audit finds that 2,190 of A1's
9,409 lost-checkability factor events on the grouped event rows were
previously violated; 7,219 were previously satisfied. The unpenalized category
is therefore a minority by count. This decomposition does not establish its
causal effect on action selection, but it warns against treating a new scalar
penalty as a sufficient fix.

The more restrictive bottleneck is the **available action pool**. In the
eight-candidate pool, only four of the 1,868 event rows where A1 alone loses
checkability offer an evidence-preserving primary fix without that loss. A1
often chooses a repair that B0 declines; for nearly all of these rows, a
checkability-safe repair was never proposed. This does not contradict the
separate observation that A1 misses many *primary fixes* already present in
the pool. The two failures require different interventions: improve consequence
prediction and selection where a good action exists, and generate different
actions where it does not.

A follow-up development study should first test whether factor-conditioned,
validator-guided proposal generation can raise the checkability-safe repair
ceiling at a fixed candidate and validator-call budget. The factor pathways
could identify the threatened pre-edit factors and propose edits that preserve
their evidence while fixing the primary constraint. Freeze those expanded
candidate pools before evaluating selectors, give A1 and B0 the same pool and
candidate-outcome supervision for the ranking comparison, and use a matched
pressure-off pathway control to test the factor mechanism. Candidate support,
safe-action selection, and checkability must be reported separately. This is a
new exploratory study; it does not revise the running three-seed joint gate or
turn this inspected development cohort into independent confirmation. Artifact
receipts and exact counts are in the [execution guide](../docs-technical/19_factor_consequence_pilot.md).

## Full joint seed-42 readout: stronger repair, costly evidence loss

The first complete full-size **joint** seed confirms a substantial A1 benefit
on grouped event repairs, but also the checkability cost anticipated by the
head diagnostic. On 7,510 event rows, A1 increases evidence-preserving
primary fixes from B0's 14.1% to 39.9%, raises known-contrast accuracy by
6.27 percentage points, and reduces candidate regret by 31.45% relative to
B0. Subject-paired intervals on these differences exclude zero. Yet A1's
event checkability-loss rate is 2.17% versus B0's 0.24%, a 1.93-point
increase whose subject-paired interval also excludes zero. The declared
no-worse-checkability gate therefore goes in the wrong direction on seed 42.

This is a useful scientific signal, but not yet a clean architectural win.
A1 also has *better* historical-fidelity micro-F1 on the event rows, so the
result is not the sought worse-imitation/better-symbolic dissociation. The
current joint comparison entangles factor supervision with factor pathways;
the matched pressure-off controls are needed to attribute the repair gain.
The full joint fixed-pool audit confirms the head-stage bottleneck on the
actual selected actions. Among 1,890 event rows where A1 alone loses
checkability, only eight offer a checkability-safe primary repair in the
existing pool. Reranking can avoid loss by declining a repair, but on the
other 1,882 rows it cannot retain the repair and preserve checkability
without proposing another action. This motivates a factor-conditioned
candidate generator that uses validator feedback to protect evidence for
threatened factors, under a matched proposal and validator-call budget.

There is also a narrower positive result: A1 chooses a repair *without*
checkability loss on 11.29% of event rows versus B0's 8.16%, a paired
advantage of 3.13 points with a subject-bootstrap interval of [+2.39,
+3.84] points. Yet A1 chooses far more repairs **with** checkability loss
(28.63% versus 5.91% of rows). The safe-repair metric was formulated after
inspecting seed 42; it is an exploratory way to describe the repair/safety
frontier, not a new success criterion for the frozen gate. More direct
supervision of checkability-aware action value could improve selection
where a safe action exists, while validator-guided proposal generation is
needed where it does not. Seeds 43 and 44, the three-seed gate, and the
pressure-off control remain outstanding; confirmation is sealed. Verified
counts and receipts are in the
[execution guide](../docs-technical/19_factor_consequence_pilot.md).

A separate fixed-checkpoint selector sweep tested an explicit penalty on each
candidate's *predicted* probability of making a previously known factor
unknown. It reproduced the original A1 and B0 choices exactly at zero
penalty. Larger penalties cut A1's measured checkability loss, but they also
cut its checkability-safe repairs: from 11.29% of event rows at zero to
7.84% at coefficient 2 and 3.04% at coefficient 16. B0's corresponding
safe-repair rates are 8.16%, 6.47%, and 5.91%. A1's checkability-loss rate
remains above B0's baseline at every tested coefficient. Thus simply charging
the existing unknown-class predictions does not solve the observed tradeoff.
The result strengthens the case for a targeted action-level supervision
study *and* better candidate support, while leaving open which mechanism
limits this particular policy. It is exploratory policy sensitivity on an
inspected development seed, not a new gate or architecture claim.

One diagnostic sharpens the supervision question. A1's predicted unknown
score distinguishes losses reasonably across *all selected actions*, but
within its selected **repairs** the ordering is reversed: repairs without
checkability loss have a higher mean predicted unknown score than repairs
with loss (selected-repair AUC 0.390 for predicting loss). B0's analogous
AUC is 0.633. Conditioning on selection can produce this pattern even when
unselected candidate scores behave differently, so this is not proof of a
model defect or factor-pathway effect. The next action-level supervision
experiment should train on every candidate in the training cache, with
explicit targets for primary repair, retained checkability, and their
conjunction. It should compare A1 and equally supervised B0 on the same
candidate pools, including a readout restricted to rows where a safe repair
is actually available. The pressure-off control is still needed to attribute
any A1 advantage to explicit factor messages.

The candidate-level support audit changes the order of that follow-up. In
the current eight-candidate cache, only **9 of 1,000 training conflictWith
rows** contain both a safe and harmful primary repair. By design, these
training rows do not contain the held-out `conflictWith|type` interaction. The inspected event
selection cohort has only 24 such rows out of 7,510. There are many safe
and harmful repairs *across different rows*, so action-outcome prediction is
still feasible, but the specific within-input comparison needed to learn
which repair preserves checkability is nearly absent. We should first test a
factor-conditioned, validator-guided proposal mechanism that increases
safe-versus-harmful repair support at a fixed budget without putting the
held-out interaction into training. After freezing those
new pools, train A1 and equally supervised B0 on the same action labels and
compare selection, candidate support, and checkability separately. These
are development diagnostics, not evidence that the factor architecture has
passed the existing gate.

A training-only action-shape audit adds a concrete proposal failure: 1,170
of the 8,000 fixed candidate slots on those 1,000 `conflictWith` rows are
incomplete six-slot edits. Of the 767 safe primary repairs, 608 are complete
deletions and 159 are paired edits. A grammar-aware generator could recover
some wasted candidate budget, but the previously tested generic expansion
found few new safe repairs. Proposal validity and safe-action availability
must therefore be measured separately; removing incomplete actions alone is
not evidence of a factor-pathway benefit.

A full 7,510-row event readout with the completed **pre-joint** consequence
heads reveals a more specific strength and weakness. Among the 1,679 rows
whose fixed pool offers a safe primary repair, A1 ranks safe candidates
against other candidates more accurately than equally supervised B0
(0.742 versus 0.669 mean within-row pair accuracy; paired-subject difference
+0.073, interval [+0.061, +0.085]). A1 selects a safe action on 732 of those
rows versus B0's 315. Yet both raw maximum head scores rank *graph-level*
safe-repair availability below chance, and A1's graph AUROC (0.414) is below
B0's (0.450). A1 also selects more checkability-losing actions under this
diagnostic score. The narrower contrast between a safe and a harmful **repair**
has only 24 informative graphs, and its paired interval includes zero.

This suggests an exploratory contribution around **compositional candidate
ranking when a safe action is available**, rather than a claim that the
current A1 is a calibrated safe-repair gate. It is conditional on one
inspected development seed, a shared exact base-preservation mask, and
validation-selected heads. The ongoing pressure-off control must show whether
explicit factor messages cause the ranking advantage; a separate training-
only calibration or repairability objective would be needed before a selective
policy claim. The frozen three-seed joint gate remains unchanged.

An ordinary-row check shows the graph-score weakness is not confined to the
held-out interaction: among 612 ordinary `conflictWith` selection rows, graph
safe-availability AUROC is 0.499 for A1 and 0.485 for B0. The ordinary pool
contains a safe repair in 59.6% of rows, whereas the event pool does so in
22.4%. A1's within-row safe-versus-other ranking remains stronger on ordinary
rows (0.903 versus B0's 0.766). The gap between within-row ranking and
graph-level decision quality therefore merits a matched **train-only**
repairability auxiliary objective. Its evaluation should keep ordinary and
held-out event rows separate; better ordinary calibration would not by itself
establish generalization to the withheld interaction.

The first matched train-only auxiliary pilot now offers a sharper lead.
It added the same safe-repair-existence label and two-epoch schedule to A1
and B0, using only ordinary `conflictWith` training rows. On the unseen
`conflictWith|type` event cohort, A1's graph repairability AUROC rose from
0.500 to 0.564 while B0's fell from 0.567 to 0.501. The final A1 advantage
is +0.063, with a canonical-subject paired 95% interval of [+0.047,
+0.079] on this single development seed. A1's within-row safe-candidate
ranking also improved, but on the ordinary validation cohort B0 has the
better final graph AUROC (0.905 versus 0.860). This pattern is consistent
with A1 transferring the added supervision better to the withheld
interaction, and is worth reproducing across seeds.

The same pilot does **not** produce the desired safe repair policy. Under
the original minimum-score selector, fine-tuned A1 picks a safe action on
867 of 1,679 supported event rows, but picks a checkability-losing action
on 1,199 of all 7,510 event rows. B0's corresponding counts are 147 and
75. A product-based selector reduces A1's losses to 268, at the cost of
reducing safe selections to 296; B0's counts are 165 and 127. Moreover,
A1's graph probability remains miscalibrated on the event cohort. We should
separate the contribution hypotheses: graph-level repairability transfer,
candidate ranking, and safe action selection require distinct readouts and
potentially distinct supervision or policies. This result is exploratory:
the pilot was designed after viewing seed-42 event outcomes, the warm-start
heads were validation-selected, and factor-pathway causality is still
untested until the pressure-off control finishes. The frozen gate and sealed
confirmation are not changed by this pilot.

Adding repair-conditioned **candidate-level** preservation supervision to
both models clarifies the limitation. On the same held-out event pool, A1's
safe-action selection improves from 867 to 1,465 of 1,679 rows where a safe
action exists. Checkability-losing choices on those supported rows fall
from 43 to 17. But where the pool has **no** safe action, A1's
checkability-losing choices soar from 1,156 to 5,167 of 5,831 rows.
B0 shows the same direction of tradeoff, although less sharply. The
candidate-level loss improves choosing *among available actions* and at
the same time exposes the missing proposal and abstention mechanisms. It
does not yield a better overall safe policy or a stronger A1 graph-level
repairability gate; the earlier graph-only A1 event AUROC advantage nearly
disappears.

There is a specific, small-sample hint of factor value: among the 24 event
rows with both a safe and harmful primary repair, the product-based action
score ranks the safe repair above the harmful one with mean accuracy 0.979
for A1 versus 0.604 for equally supervised B0. The paired interval for
the difference is [+0.208, +0.583] on 24 distinct subjects. This score
form and subset were examined after viewing seed-42 results, and the
minimum-score comparison is far weaker. We should predeclare this
conditional contrast for replication across the remaining seeds, and test
the pressure-off pathway control before treating it as architectural
evidence. A separate factor-conditioned proposal study should increase
safe-action availability, while an independently trained acceptance gate
should learn when to abstain; neither improvement can be inferred from
the present fixed-pool ranking alone.

A first two-head check confirms that the existing graph repairability
readout is not yet that acceptance gate. A threshold chosen on ordinary
`conflictWith` validation rows to allow at most 5% checkability loss lets
A1 choose 619 safe event actions but still 2,059 checkability-losing event
actions (27.4% of event rows); B0 chooses 568 and 1,815. The held-out
interaction shifts the safe-action support rate sharply, and the graph
score does not separate supported from unsupported event graphs well
enough to preserve the ordinary safety budget. A future gate needs
training-only, interaction-robust calibration and evaluation separate
from both the candidate ranker and proposal generator.

## Fixed model-seed replication readout for the action-supervision lead

Seed 42 suggested a conditional A1 ranking advantage after train-only
repair-preservation supervision, but it was inspected while the score form
and diagnostic were chosen. Before examining the corresponding seed-43
and seed-44 event outcomes, fix the following **development replication**
readout. It tests consistency across model initializations on the same
grouped development population; it is not independent dataset confirmation.

For each remaining seed, start A1 and equally supervised B0 from that
seed's verified pre-joint consequence head. Use the same 10,000 frozen
training rows, factor cross-entropy on every row, graph safe-existence BCE
weighted 0.5 on ordinary training `conflictWith` rows, and repair-conditioned
preservation BCE weighted 0.5 on their base-preserving primary repairs.
Use the same two fixed epochs, batch size 16, learning rate `1e-4`, weight
decay `1e-4`, and final checkpoint for both arms. The target interaction
and selection outcomes must not choose the checkpoint or alter training.

The primary exploratory contrast is **A1 minus B0 mean within-row
safe-versus-harmful-primary-repair pair accuracy** on held-out event rows
where the identical fixed candidate pool has both repair types. Use the
product of required factor probabilities and the shared exact
base-preservation mask, with tied candidate scores worth half a win.
Report the informative row and canonical-subject counts for each seed,
the per-seed contrast and a subject-paired interval; do not replace a
small or unfavorable cohort with another score form. Secondary readouts
are safe-action selection conditional on a safe candidate, checkability
loss on rows without one, graph safe-availability AUROC/Brier, and the
ordinary-versus-event split. Report all seeds, including failures.

Once the queued pressure-off pathway runs complete, apply the **same
graph-only and graph-plus-action schedules** to the pressure-off A1 heads
and compare them with full A1 on identical candidate pools and labels.
The primary exploratory pathway contrast is the change in product-score
mixed-repair pair accuracy from graph-only to graph-plus-action training
for full A1, minus that same change for pressure-off A1. Report the direct
full-minus-pressure-off action-head contrast too, with paired subject
intervals, all seeds, and the supported/unsupported checkability tradeoff.
This difference-in-differences avoids crediting the factor pathway for a
pre-existing difference between the two starting consequence heads. A
positive, stable result is needed before attributing a ranking advantage
to explicit factor messages. The original frozen three-seed
joint gate and sealed confirmation remain separate; none of these
post-seed-42 development results may redefine them.
