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
