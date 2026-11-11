# Verification efficiency execution

Research choices are frozen in
[the conceptual protocol](../docs-conceptual/16_verification_efficiency.md).
The analysis reuses completed candidate score files and validator labels for
seeds 42/43/44. A30 is the central execution and collection host. H100 exports
small candidate-identity/label records from its existing seed-43/44 caches;
A30 exports seed 42. No model training or new candidate generation is required.

`scripts/export_grouped_verification_inputs.py` verifies the completed cache,
chunk hashes, identities and source Parquet before writing candidate records.
It includes ordered six-slot edits, fixed factor IDs, pre/post outcomes,
base-preservation masks and historical B0 scores. Only the two declared
development roles with primary `conflictWith` are exported; the confirmation
partition is not read.

Execution uses new versioned runtime files under the frozen isolated checkout
at tracked commit `85d47d9cba30f148f25554fa17773f61305b456a`. Output root is
`.runtime/factor-consequence-20260928/verification_efficiency_v1/`.
The plan binds the evaluator and benchmark source hashes, input export receipts,
score-file receipts, source-cohort identity and scientific protocol before
budget metrics are computed. Completed historical outputs remain immutable.

The run produces summary JSON, a Markdown report, row-level expectations,
paired uncertainty, live-validator timing records and hash-binding statuses.
Candidate request counts are distinct from individual constraint-validator
invocations. Runtime reporting covers only the explicitly measured verification
stage, with no claim about neural inference or complete system speed.

## Frozen launch on 3 October 2026

The candidate exporter was deployed as `export_grouped_verification_inputs_v1.py`
on both VMs, SHA256
`83708ae8b6f6b7910fa4a120d3de5b5ecd53199fdddce9652ed5aae00eff680a`.
Detached input sessions completed for seed 42 on A30 and seeds 43/44 on H100.
Each seed exports 8,122 rows, with 7,510 event and 612 ordinary rows. The exports
are approximately 28.5 MB per seed, avoiding transfer of the large feature caches.

The existing restricted H100-to-A30 rsync route transferred the two complete
export directories and sent a manifest last. A30 verified all six files, their
sizes/hashes and the exact directory inventories. The import manifest has SHA256
`af2137bf92bc30399dd0b2deaa27d21b59a7bbf4a56efd3f02af2891561936fa`;
its verified receipt is `verification_efficiency_inputs_transfer_v1/import_status.json`.

The prepared plan is `verification_efficiency_v1/plan.json`, SHA256
`3a2b031e931a08084e42368c195ba3ff74aa4e1032dbeefe97660947eff2b420`.
It was written before computing budget outcomes and binds all score/export
receipts and the source cohort. New runtime files are:

| Runtime source | SHA256 |
| --- | --- |
| `evaluate_grouped_verification_efficiency_v1.py` | `0bd063b963ba95869653f1a22aa9f07e45846397f8046f4cb44e6121473b1058` |
| `benchmark_grouped_verification_efficiency_v1.py` | `a9d134200584dbee5cd7d78a2431c9b5c654f3169a8f4259e4b0d624660cdf0e` |
| `verification_efficiency_protocol_v1.md` | `de760c4d373c5ff396c14cb544500f81c10f2d07ace4e3349339ced15df4dddb` |

All nine tests passed with the VM's NumPy environment. They compare the analytic
random/tie law with exhaustive small-pool permutations, verify early stopping,
unsupported/empty-pool abstention and capped work, preserve a common full-budget
ceiling, ensure ranking does not read outcome labels, reject corrupted receipts,
check live acceptance semantics and distinguish subject resampling from treating
duplicate rows as independent. Locally, eight passed and the NumPy-dependent
bootstrap test was skipped; all changed scripts compiled and the diff check passed.

The run used detached tmux `verification-efficiency-a30`. Its controller records
`session.log` and `session.exit`; the evaluator records scientific status in
`status.json`. After cached analysis, it automatically starts the live-validator
timing replay and writes the final report only after that replay completes.
No laptop process is required for either stage. Initialization and the shared
base-preservation precheck are excluded from the verification-stage timing, as
are generation, feature extraction and neural inference.

## Completed run and independent audit

Both stages completed on 3 October 2026 at 08:57:41 UTC (10:57 Vienna).
`session.exit` is zero and the completed tmux session has retired. All results,
including the H100 seed exports, are collected on A30. The archived copy is
`.runtime/consolidation-20261009/laptop/workspace/outputs/verification-efficiency-20261003/`.
The [supplementary release guide](11_zenodo_release.md) identifies the bundle
that includes this evidence.

The completed report's primary all-event result is:

| Seed | A1 yield at budget 2 | B0 yield at budget 2 | Pressure-off A1 | A1 minus B0, percentage points [paired subject 95% CI] |
| --- | ---: | ---: | ---: | --- |
| 42 | 21.52% | 13.02% | 20.77% | +8.50 [+7.83, +9.16] |
| 43 | 15.65% | 12.85% | 18.80% | +2.80 [+2.20, +3.40] |
| 44 | 17.48% | 17.16% | 19.24% | +0.32 [-0.25, +0.85] |

The descriptive three-seed mean is 18.22% for A1, 14.35% for B0 and 19.60%
for pressure-off A1. The A1-minus-B0 mean is +3.87 percentage points, positive
in all three seeds; seed 44's uncertainty includes zero. These are three model
seeds on one source cohort, not three independent data replications. The
pressure-off comparisons favor A1 only in seed 42, preventing attribution of
this result to outgoing factor messages.

At full budget every method reaches the same per-seed finite-pool ceiling:
22.36%, 22.24% and 22.73%. A1's mean stopped validations at full budget are
4.129, 4.347 and 4.258 versus B0's 4.376, 4.435 and 4.278. Thus the recorded
benefit concerns candidate ordering and work under the fixed validator
criterion. Accepted repairs retain checkability through symbolic rejection;
known secondary regressions remain allowed by the original acceptance rule.

The live replay produced 3,744 timing records on 32 distinct source graphs
(96 seed/role cases), each policy repeated three times. All 12,045 candidate
replays including warmup matched the cached pre/post outcomes, fixed scope and
preservation flags. This small warm timing sample excludes generation and
neural inference and cannot establish an end-to-end speedup.

The independent `completion_audit.json` receipt rechecks all 66 frozen input
file hashes and three frozen source hashes, independently reaggregates all
24,366 row records and timing measurements, checks subject role separation,
common full-budget ceilings, paired point estimates and repeat consistency.
It verifies tracked HEAD remains `85d47d9cba30f148f25554fa17773f61305b456a`,
with no tracked changes. No confirmation rows were read. Audit source is
`audit_verification_efficiency_v1.py` alongside the runtime analysis sources.

| Completed artifact | SHA256 |
| --- | --- |
| `summary.json` | `47664a1c1675b42018c471eb94252a79dd9d27827f16d7e27ed420993fec1920` |
| `report.md` | `0af6ad87e77fe73a76d1126f02928f30433b02152631358992e2cef9ca3fe0ea` |
| `row_expectations.jsonl` | `90cdc61754f373a79cb2333badf8506fb82a15d041b9139b5719ce2f7992d943` |
| `timing/summary.json` | `0c021a02671dec9baffe33b9bddca4b7bb5007f667d048f7f6a38abc2e5794d1` |
| `timing/measurements.jsonl` | `d7b6ca81ad4d0ab88cd81ca093ad5d53c7800ac4eb1012df9480a053ecdd4fb5` |

`scripts/plot_verification_efficiency.py --analysis-directory PATH` plots all
six methods and the four frozen budgets for every event seed, after verifying
the completed summary hash. Its separate `figures/receipt.json` binds the plot
source, summary and PNG/PDF hashes. Figures are post-analysis displays and do
not alter the frozen analysis plan.

## CLI and output immutability

The exporter takes `--repository-root`, `--output-directory` and `--seed`.
The analysis takes `--repository-root`, `--output-directory`,
`--benchmark-source`, `--protocol-document` and `--mode prepare|run`.
Prepare creates the plan before budget calculations; run additionally requires
`--expected-plan-sha256` and rejects changed sources, receipts or protocol.
Completed analysis and export directories refuse reuse. To repeat an analysis,
use a new output directory and freeze its new plan; the original artifacts
remain unchanged. The benchmark is invoked automatically by the analysis and
receives `--repository-root`, `--analysis-source`, `--analysis-directory` and
`--expected-plan-sha256`.
