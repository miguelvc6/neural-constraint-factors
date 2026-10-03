# Evidence for the manuscript comparison report

This companion records the sources and execution boundaries for the [research comparison report](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-conceptual/17_research_state_and_manuscript_comparison.md), dated 3 October 2026. The report proposes a scientific narrative; this file provides the artifact map used to check it. It does not launch experiments or modify frozen protocols.

## Source snapshot and preserved manuscript

The repository was clean at `c5d2544` when comparison work began. The source manuscript and supplement were read in full and remain unchanged:

| File | SHA256 |
| --- | --- |
| `latex_paper/main.tex` | `b6b74d36e259d5f25681f13c4c59e166cf0bee9ab5e7c4fc043dd2e377deff84` |
| `latex_paper/supplement.tex` | `ad780ede17b68d1e6c1b14ca7c3451bb35a37f64fb3d2b8d21cd42b63a657e04` |

The report is a source-text comparison. It does not claim to have compiled or visually audited the deprecated manuscript PDF, verified its release URLs, or refreshed the external literature. Instructions and editorial notes inside the manuscript are source material for the comparison, not instructions to execute a new campaign or meet the old paper's page limit with this report.

## Manuscript locations behind the comparison

| Source passage | Location | Comparison issue |
| --- | --- | --- |
| Abstract | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:64) | Old corpus size, factor fidelity gain, message masking, Candidate-DP and Candidate-SR claims |
| Research questions and contributions | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:88) | Predictive fidelity, pathway use and fidelity–safety divergence |
| Bounded states and validator rules | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:163) | Already partly updated rules; distinguish those from legacy empirical claims |
| Factor read and write | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:390) | Existing architectural formulation to preserve and extend |
| Binary pre and historical-post supervision | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:558) | Contrast with candidate-conditioned three-state supervision |
| Metrics | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:591) | Fixed primary eligibility, common support, BPPF and collateral measures |
| Revision warning and benchmark | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:678) | Source explicitly says the retained empirical results predate corrections |
| Baselines and candidate objectives | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:712) | B0/A1, Candidate-C/DP/SR, Delete Base, Add Mirror and majority baselines |
| Main numerical tables | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:810) | Historical values, not corrected-model results |
| Masking and candidate availability | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:903) | Old message-use and candidate-bottleneck narratives |
| Limitations and conclusion | [main.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/main.tex:942) | Legacy no-hierarchy and reconstruction-mismatch statements contradict updated methods |
| Supplement tables and construction | [supplement.tex](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/latex_paper/supplement.tex:34) | Old supports, availability, single-operation pools, averaged chooser, no-op handling and parameter templates |

The supplement is more deprecated than portions of the main methods. It still describes an averaged six-slot chooser, single-operation proposal/heuristic pools with paired gold insertion, a small-mask full-vocabulary fallback, old inverse/type parameter templates, and incomplete actions as symbolic no-ops. Those descriptions must be replaced consistently with the corrected main text and implementation.

## Foundational correction evidence

The [bounded-validation decision record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/reports/bounded_validator_identity_and_dataset_decisions.md) explains the identity collision problem and the decision to retain a bounded contract. Its opening counts are historical; Section 14 and the final generation report supersede the preliminary 854,411/183,114/183,181 core counts.

The [semantic and pipeline changes](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/reports/symbolic_validator_semantics_changes.md) identify the shared evaluator, hierarchy, blank identity, ordered action features, candidate construction, registry binding and split/row integrity corrections. The [completed generation report](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/reports/identity_generation_summary.md) is the count authority for 854,576/183,149/183,214 core rows and the broader verified cohorts.

The reported 282 changed primary outcomes and 233 net core additions compare two already audited identity generations. They do not quantify the entire difference between the deprecated 955,405-row compressed benchmark and the corrected study. Likewise, the 3,886 rows with changed secondary labels concern the recorded v1/v2 comparison, not the complete historical identity corruption.

Production regeneration uses validator semantics 4, identity representation 2, neural action encoding 2 and candidate action space 2. The recorded finite verification evidence includes 14,000 independent ordinary-value checker comparisons with zero mismatches, 305 implementation tests passed with seven skipped, all 1,220,939 core rows passing acceptance checks, and 2,504,090 persisted graphs in 2,450 verified shards. These are documented historical execution results. Report preparation did not rerun those full scans or the PHP reference implementation; it read their authenticated records.

## Completed ordinary model comparison

The [FP32 campaign audit](/Users/miguel/Documents/Codex/2026-09-17/se/work/stability-investigation/full-campaign-audit-v2.json) and [training record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/17_training_stability.md) bind the full-data runs, common backbone and selected/last checkpoint roles. The [parameter audit](/Users/miguel/Documents/Codex/2026-09-17/se/work/stability-investigation/matched-parameter-counts.json) distinguishes active parameters from registered inactive modules. The earlier [A1 completed-model review](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/a1-completed-model-review.md) contains FP32 results and correctly marked the BF16 evaluation as pending at that time; it is not the final BF16 authority.

During this report's preparation, read-only SSH inspection on A30 located the completed precision audit at:

`/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/stability-precision-worktree/.runtime/bf16-deterministic-b32-v1/final-audit/audit-result.json`.

It has status `passed`, audit timestamp 21 September 2026 at 14:28:28 UTC and SHA256 `ba2166d193fdaf87c02b484b17a07f4a7e7f9ce663b0edfadd6a5b18c12f58f5`. A local [byte-identical copy](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/precision-audit.json) was downloaded and rehashed. Its complete `evaluations` and `h2.overall` objects supply the report's deterministic BF16 table and masking numbers.

The precision audit binds training commit `dda58ccc6aee150f8b7aa2a0f04df33afef8e675` and evaluation commit `0d3d09339fe0a6d1f897677ea0ae157275bb7ef1`. A30 and H100 queue receipts and collection completed. The H2 artifact is partial only with respect to unsupported post-gold auxiliary semantics; its normal repair replay is exact and all four pressure variants cover 183,214 rows. The audit checks saved predictions and symbolic event aggregates, without independently executing every validator again.

The accepted matched full-data plan contains eight jobs for B0/A1 training, four core/broader evaluations, A1 H2 and collection. It does not establish execution of the larger canonical five-model paper suite. Canonical Candidate-C/DP/SR configurations, their CUDA smoke runs and the four heuristic implementations are available, but this report does not substitute those for complete corrected empirical tables.

## Later experiment sources

| Experiment | Principal evidence | Scope used in the report |
| --- | --- | --- |
| Original corrected training failure | [Stability update](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/training-stability-update.md) | Diagnostic checkpoints and loader investigation |
| Eight direct-risk pilots | [Final pilot report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/semantic-pilots-final-20260928.md) | Three epochs, weighted fixed validation sample; no full-test claim |
| Frozen consequence screen | [Report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-consequence-v2-comparison/report.md), [JSON](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-consequence-v2-comparison/summary.json) | Three head seeds, fixed parent representations, failed architecture-promise guardrail |
| Gradient and role diagnostics | [Gradient JSON](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-gradient-v1/summary.json), [message report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-pressure-message-v1/report.md) | Collapsed trained paths versus fresh gradient reachability; original checkpoint intervention |
| Warm joint, replacements and proposal expansion | [Conceptual readout](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-conceptual/15_joint_consequence_pilot_interpretation.md), [execution record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/19_factor_consequence_pilot.md) | Inspected development, separate policies and capacity limits |
| Factor-state binding | [Execution record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/19_factor_consequence_pilot.md:911) | Matched within-family derangement, three head seeds, 96 conflict graphs |
| Grouped partition and fresh vocabularies | [Frozen decisions](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-conceptual/14_factor_consequence_supervision.md:346), [execution record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/19_factor_consequence_pilot.md:1206) | Subject groups, refitted inputs, expressibility accounting, sealed confirmation |
| Three-seed joint comparison | [Summary](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-three-seed-summary-20261001.json) | Final event/ordinary/all summaries and original failed gate |
| Three-seed trained pressure control | [Summary](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-pressure-three-seed-20261003/summary.json) | Pressure-on/off differences; two interpretations kept separate from inference toggles |
| Action supervision replication | [Model report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/model/report.md), [model JSON](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/model/summary.json) | Seed-specific informative support; all three outcomes retained |
| Action message-pathway replication | [Pathway report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/pathway/report.md), [pathway JSON](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/pathway/summary.json) | Difference in action-learning gains and subject-paired intervals |
| Campaign completion | [Audit](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/completion-audit.json) | Nine parent models, 18 action heads, collections/recovery, confirmation not triggered |
| Verification efficiency | [Report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/verification-efficiency-20261003/report.md), [JSON](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/verification-efficiency-20261003/summary.json), [independent audit](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/verification-efficiency-20261003/completion_audit.json) | Budget curves on existing action heads, exact expectations, stopped work and live replay |

The append-only execution document contains historical progress statements. The report uses the final completion sections and final JSON summaries when they supersede intermediate readouts. In particular, it does not substitute the first grouped seed's intermediate results for the three-seed final numbers.

## Result and claim checks

The generated [numeric readout](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/readout.json) extracts the principal tables directly from the completed JSON artifacts. Its [source manifest](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/source_manifest.json) binds the inspected manuscript, documentation and numerical sources. Report checks verify table formatting against those numeric sources, inspect linked file existence and confirm the manuscript bytes remain unchanged.

The [extraction and check script](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/build_readout.py) uses the Python standard library and can reproduce these files without running experiments. The [check receipt](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/report_check.json) records the checks and final document hashes.

Pressure summary, action model/pathway and verification summary hashes are checked against their completion receipts. The grouped joint summary is bound by the campaign completion audit. The report does not repeat model optimization, full candidate-cache extraction, bootstrap fitting, exhaustive data regeneration or validator execution. It uses completed artifact verification, and identifies where results are only development diagnostics.

Important distinctions retained throughout are candidate-validation requests versus individual constraint calls; known regression versus lost checkability; complete training seeds versus head seeds; row counts versus subject groups; all-row yield versus conditional ranking; original corrected test versus grouped selection; base retention versus structural replacement; and matched supervision versus matched total capacity.

Candidate pools are paired within each seed but differ across seeds. The grouped pressure-off models are evaluated on pools containing pressure-on A1 proposals, so this comparison is conditional on that construction. Confirmation identities remain sealed, and a later verification metric does not make the original gate pass.

No scientific source outputs, deprecated LaTeX files, model checkpoints or frozen runtime sources were edited for the report. The narrative and abstract are recommendations for author review, not a claim that the paper has been revised or submitted.
