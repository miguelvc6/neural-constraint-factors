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
