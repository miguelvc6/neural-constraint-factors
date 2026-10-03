# Verification efficiency of learned repair consequence scores

This is a new exploratory analysis of the completed grouped development models.
It does not change the failed main advancement gate, retrain models, choose a
new candidate pool or open the sealed confirmation partition. The question is
whether factor-based consequence scores find acceptable repairs with fewer
candidate validations than equally supervised B0 on the existing common pools.

Freeze these choices before calculating the new budget outcomes:

- Primary population: all 7,510 `conflictWith|type` event selection rows, with
  canonical focus subjects as the uncertainty unit. Report the 612 ordinary
  primary-`conflictWith` selection rows separately.
- Full training seeds: 42, 43 and 44. All share the development source cohort;
  proposal pools differ by seed and are identical across paired methods within
  a seed. Across-seed means are descriptive, not independent-data intervals.
- Primary methods: the completed graph-plus-action A1, equally supervised B0,
  and independently trained pressure-off A1 heads. Use their existing product
  score, without selecting a score form or fitting another threshold.
- Baselines: frozen B0 historical proposal scores, exact expected uniform
  random ordering without replacement, original pool order and exhaustive
  verification. No baseline uses outcome labels to rank actions.
- Give every method the same exact base-preservation precheck already available
  to the learned scorers. Retain candidate identities and exclude only actions
  known to remove the base before spending symbolic validation budget. Random
  ordering receives this same precheck. Its cost is not a validator call.
- Acceptance requires a satisfied primary constraint, retained base statement,
  and no transition of an originally checkable local constraint to unknown.
  These are the existing candidate-safe labels. This criterion does not require
  every secondary constraint to be satisfied or forbid all known secondary
  regressions, and does not establish factual correctness or global KG validity.
- Validate in ranked order and stop at the first acceptable repair; otherwise
  abstain when the budget or eligible pool is exhausted. An abstention has no
  selected repair and makes no edit. Count work on unsupported graphs too.
- Candidate-validation budgets are 1, 2, 4 and 8, clipped to the eligible pool
  size. Primary contrast: A1 minus B0 acceptable-repair yield on all event rows
  at budget 2. A1 minus pressure-off is the secondary pathway contrast.
- Break exact score ties uniformly without label access. Compute expected
  yields and stopped validation counts analytically over tie permutations.
  The uniform-random baseline uses the same exact expectation, avoiding an
  arbitrary random seed or additional Monte Carlo noise.
- Report accepted repairs per all rows, recall conditional on an acceptable
  candidate existing, mean stopped candidate validations on all/supported/
  unsupported rows, abstentions and candidates spent per accepted repair.
  Exhaustive verification checks every eligible candidate; its yield is the
  finite-pool ceiling, not evidence that a repair exists outside the pool.
- Use 2,000 paired canonical-subject bootstrap draws, seed 20261003 plus model
  seed and a fixed role offset, for yield and cost differences. Keep subject
  duplicates intact; do not pool candidates or model seeds as independent data.
- A label-independent timing sample contains the first 16 source-key SHA256
  ranks per role, identical source graphs across seeds, with three repetitions.
  Replay actual fixed-scope validators and check their outcomes against cached
  labels. Benchmark budget 2 and exhaustive search. Rotate method order and
  use a fixed hash tie permutation shared across tied methods. These timings
  describe the verification stage after scores exist; exclude initialization,
  feature extraction, neural inference and shared candidate generation. No
  end-to-end speedup follows from cached score lookup or fewer requests alone.

Interpret all budgets, seeds, baselines and unsupported cases together. A
positive A1/B0 budget result may establish useful candidate ordering; attributing
it to explicit factor messages additionally needs the pressure-off comparison.
New confirmation would require a separately frozen protocol if the development
effect warrants it; this analysis cannot retroactively pass the original gate.

Execution and receipts: [verification efficiency](../docs-technical/20_verification_efficiency.md).
