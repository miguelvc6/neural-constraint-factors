# What the joint consequence pilot establishes

The [supervision protocol](14_factor_consequence_supervision.md) asks whether
typed factors make symbolic feedback more useful than it is for an equally
supervised B0. The first warm-start joint pilot provides a promising repair
signal, but does not yet establish that architectural claim. Its parents were
trained separately before this pilot, only one joint seed was run, and the
validation cache was previously inspected. The [execution record](../docs-technical/19_factor_consequence_pilot.md)
identifies the exact checkpoints, common-device replays and paired analyses.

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

Before another repair-learning comparison, define and register a
replacement-aware `oneOf` readout that distinguishes a paired correction from
deletion-only; retain the original base-preserving measure alongside it. For
`conflictWith`, the next Stage 1 intervention should measure and improve the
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
had slightly better known-outcome contrast accuracy. This does not support a
repair benefit from the explicit pressure messages under that adaptation
schedule. A message-specific claim requires training pressure-on and
pressure-off arms from a common permitted initialization with the other factor
inputs held fixed. Stage 2 still requires fresh grouped partitions and
independent full-training seeds.
