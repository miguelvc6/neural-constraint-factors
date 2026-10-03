# Research state and comparison with the deprecated manuscript

Research snapshot dated 3 October 2026. This report compares `latex_paper/main.tex` with the corrected benchmark and the experiments completed through the verification-efficiency study. It is a research synthesis and a proposed narrative for the next manuscript; it does not modify the manuscript or redefine any frozen experimental gate.

The project now supports a different story from the deprecated draft. The corrected ordinary imitation comparison favors the passive B0 baseline. Richer supervision of edit consequences produces useful A1 results on a withheld constraint interaction, but unverified selection loses more checkability and fails the declared advancement gate. The latest experiment supplies a more defensible practical role for learned consequence scores: ordering candidates so that symbolic verification finds acceptable repairs within a limited budget. Explicit factor messages influence a trained model, but their consistent advantage over a separately trained pressure-off model remains unestablished.

The recommended narrative is therefore **learning edit consequences with neural constraint factors, measuring the limits of learned selection, and using symbolic verification to accept repairs under a stated budget and criterion**. The factor architecture remains a substantive method in that story. Its empirical contribution must be stated at the level supported by the controls, without claiming general superiority or a proven message-pathway benefit.

## How to read the evidence

There are three different experimental settings. Their percentages must not be placed in one leaderboard.

B0 is the passive neural baseline; A1 adds neural constraint factors and their message pathways. A primary fix means the targeted violated constraint becomes satisfied. Base-preserving primary fix (called BPPF in the manuscript and `eppf` in the result files) additionally retains the original statement. Checkability loss means a previously known constraint outcome becomes unknown; secondary regression means a previously satisfied constraint becomes violated. Those are different failure modes.

| Setting | Population and purpose | Evidence status |
| --- | --- | --- |
| Deprecated manuscript | 955,405 sampled historical records; 143,316 old test rows | Historical claims affected by identity, validator and action-representation problems |
| Corrected ordinary imitation | 854,576 training rows; 183,214 core test rows; 198,757 broader verified test rows | Completed B0/A1 runs, one full-training seed; FP32 and deterministic BF16 protocols retained |
| Grouped consequence and verification studies | Fresh permitted training groups; a withheld `conflictWith` and `type` interaction; 7,510 event selection rows | Three full-model seeds on one development cohort; confirmation remains sealed |

The grouped consequence study also evaluates 8,149 ordinary selection rows, giving 15,659 rows in total. The later action-supervision and verification readouts restrict ordinary rows to primary `conflictWith`: 612 rows, giving 8,122 rows with the event cohort. The conditional mixed-repair ranking study uses only 24, 24 and 104 informative subjects in seeds 42, 43 and 44. These are different denominators with different questions.

The inspected manuscript already contains a revision warning in Experimental Setup. Its validator table and some candidate-method descriptions were updated, while its empirical tables and several limitations still describe the earlier pipeline. This mixed state is why a coordinated rewrite is needed. The foundational correction records are dated 16 September; the subsequent training and research program extends through 3 October. This report includes both, without attributing every foundational audit to work performed during this conversation.

Source paths, hashes, manuscript line references and execution records are collected in the [evidence companion](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/21_manuscript_comparison_evidence.md). The supplement also retains obsolete action construction and scoring details, so updating only the main manuscript would leave contradictory reproducibility instructions.

## The old narrative and its current replacement

| Deprecated narrative | Current evidence | Consequence for the new paper |
| --- | --- | --- |
| Factors improve historical fidelity: F1 0.6788 versus 0.5471 | Corrected deterministic BF16 core-test F1 is 84.99% for A1 and 87.37% for B0 | Retire the old superiority claim. Use ordinary imitation as a strong baseline and motivation for testing another capability |
| Removing factor messages devastates imitation and secondary messages almost reproduce normal inference | The corrected A1 still depends on messages, but its ablation magnitudes differ; separately trained pressure-off controls do not consistently lose | Separate functional use of a pathway from an architectural performance advantage |
| Decision penalties trade historical fidelity for better validator outcomes | Semantic pilots improve preservation for both models; grouped A1 improves both fidelity and repairs relative to B0, while worsening checkability | Study several dimensions of repair quality without requiring the desired worse-imitation/better-validation pattern |
| Satisfaction-only Candidate-SR learns 97.41% base removal | That figure belongs to the deprecated experiment; no accepted replacement of the complete Candidate-SR result is established by the completed two-model program | Retain deletion as a failure mode to test and explain. Remove the old number from a new empirical claim |
| Preservation-aware candidates are the central bottleneck | Candidate availability, checkability retention, selection and the definition of preservation all matter; replacement can necessarily remove an invalid original triple | Separate proposal support from ranking and distinguish base retention from useful replacement |
| The architecture and evaluation together explain the fidelity–safety gap | A coherent newer chain is consequence supervision → learned ranking → symbolic acceptance under a finite budget | Make this chain the main empirical narrative; place unsuccessful branches in supporting analyses |

The draft's central contrast was already that A1 imitated better while B0 fixed more primaries: their old PFR values were 62.78% and 81.09%, respectively. Candidate-DP raised A1's primary fixing to 77.07% but reduced historical F1 to 43.70% and base-preserving fixes to 3.50%. Candidate-SR and Delete Base then illustrated how satisfaction could reward evidence removal. The corrected ordinary comparison changes the first contrast decisively: B0 now leads both historical fidelity and primary fixing. The later grouped studies introduce a different contrast—better learned repair scores alongside worse checkability—and the verification study tests how to use those scores without delegating acceptance to them. These are distinct narratives, not successive improvements on one unchanged benchmark.

The old general observation that historical agreement and symbolic consequences measure different properties remains valuable. The old numerical evidence cannot be used to establish it under the corrected task. In particular, a clean dissociation in which A1 imitates worse but validates better has not emerged consistently. We should describe the observed tradeoffs rather than make that pattern a condition for an interesting paper.

## Changes to the foundations of the study

### Identity and graph construction

The most serious representation issue was that rare terms shared a neural `UNK` ID that was also used as a semantic identity and structural node key. This could turn different entities into one entity, different values into one set member, or different owners into one owner. Those changes alter the violation itself. A symbolic sidecar alone would not repair a neural graph whose topology had already merged the terms.

The corrected pipeline separates lossless semantic identity, graph-local structural indices and neural feature IDs. Rare entities may share an embedding while remaining different semantic entities and graph nodes. Blank-node identity is scoped consistently across all fields within a source record. Facts, roles, edits and constraint parameters preserve that identity. Labels, passive graphs and factorized graphs were regenerated; old checkpoints were not converted into corrected models by changing metadata.

### Symbolic semantics and common evidence

The evaluator now uses the same bounded evidence and edit semantics across labeling, candidate supervision and evaluation. Relevant corrections include exact primary-definition binding, correct parameter interpretation, exceptions and scope handling, all-current-value checks, and uncertainty from partial or unresolved operations. Deletion precedes addition, including uncertain replay.

Typing uses the fixed 1 July 2018 hierarchy together with local `P279` additions and deletion tombstones. Subclass membership requires a real positive-length path. An incomplete negative search yields unknown. Known non-entity targets are distinguished from entities whose outgoing maps are unavailable. These changes replace claims in the old limitations that no hierarchy closure is used or that every out-of-scope request is simply a no-op.

The scientific boundary remains explicit: this is validation on a bounded statement-triple projection with declared completeness assumptions. It does not establish global Wikidata validity, factual truth of added values, or exact historical state at every edit timestamp. Qualifiers, references, ranks and statement multiplicity remain outside the action language. The shared contract resolves the earlier supervision/evaluation reconstruction mismatch within that declared projection.

### Population and output language

The corrected generation processes all 1,910,794 parent records rather than retaining the old 50% sample. Historical verification first requires a reproduced primary violation before the edit and primary satisfaction afterward. The core additionally requires the entire edit to be applicable and expressible by the frozen six-slot decoder. The output vocabulary is fitted once from verified training records; held-out targets cannot enlarge it.

| Corrected original split | Verified historical fixes | Expressible core | Verified but unexpressible |
| --- | ---: | ---: | ---: |
| Train | 925,892 | 854,576 | 71,316 |
| Validation | 198,712 | 183,149 | 15,563 |
| Test | 198,757 | 183,214 | 15,543 |

The complete core has 1,220,939 rows. Every core row passed the recorded historical replay, legality, applicability and grounding checks. All ten primary families are represented, including symmetric. The original corrected output language has 3,045 entity classes and 483 predicate classes and retains the no-copy six-slot design. Broader verified evaluation exposes the expressibility limit rather than hiding those rows.

This is a changed task population, not merely cleaner labels on the old sample. All core primaries are violated before editing by construction, and historical edits fix them by construction. Consequently, the old 37.84% primary eligibility rate and its repair denominator do not apply. Uniform primary pre/post labels also do not demonstrate learned semantic discrimination. Old and new aggregate improvements cannot be attributed solely to a better model or validator. [Generation evidence](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/reports/identity_generation_summary.md).

### Actions and evaluation

Candidate representations now preserve slot order; exchanging subject/object or addition/deletion cannot silently produce the same averaged action feature. The post-historical-edit auxiliary representation also preserves order. The canonical Candidate-C, Candidate-DP and Candidate-SR infrastructure includes paired addition/deletion search under its cap of 80; historical-target insertion is restricted to supervised loss construction, with label-blind inference construction and separate coverage diagnostics.

Historical fidelity now compares grounded semantic actions, so genuine role/constant aliases receive the same credit. Malformed or ungrounded requests remain visible as prediction errors and uncertain symbolic operations. Primary denominators stay fixed, and post-edit unknown outcomes do not disappear as convenient exclusions. Checkability loss is reported separately from known satisfied-to-violated regression.

The later research caches use **eight candidates**, with some explicit 16/32/80-candidate diagnostics. Their pool budgets are not the canonical manuscript generator's cap of 80. Likewise, the old candidate oracle's no-secondary-regression criterion differs from the latest verification criterion. A new manuscript must define each experiment's action pool and acceptance rule separately. [Implementation changes](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/reports/symbolic_validator_semantics_changes.md).

## Changes to training and experimental control

The first corrected full runs were unhealthy: selected core-test fidelity was 7.42% for B0 and 2.97% for A1. Training fed long contiguous family blocks, and fixed-checkpoint probes showed weakness even on training examples. The evidence was compatible with family forgetting; changing BatchNorm statistics alone did not rescue the model. Those runs are preserved as diagnostics, not accepted architectural comparisons.

The replacement runs mix shard order with an epoch-seeded cross-shard buffer while retaining all rows. Both models use hidden/head width 400, embedding dimension 128, configured `num_layers=4`, dropout 0.17 and BatchNorm. In this implementation four configured layers produce three message-passing blocks. B0 selected epoch 14 of 22 completed epochs; A1 selected epoch 24 of 30.

These are models with matched backbone settings, not matched total capacity. An audit of the matched configurations counted about 20.1 million structurally active B0 parameters and 48.1 million A1 parameters; registered but unused modules make a naive total count misleading. B0 also retains its passive input representation and edit-only loss, whereas A1 has factorized inputs, messages and auxiliary targets. Equal width and depth do not isolate each of those differences.

Inference precision proved material. A1 training validation used BF16 while the initial evaluator used FP32. The completed deterministic BF16 protocol is therefore the primary arithmetic-consistent ordinary comparison in this report; FP32 is retained as sensitivity evidence. It improves A1's core F1 from 80.98% to 84.99%, but does not reverse the B0 ranking. Both use the same arithmetic policy, although their original evaluations ran on different GPUs; this is not a cross-GPU bitwise-equivalence claim.

Execution moved to frozen isolated worktrees, VM-resident detached sessions, resumable queues and verified result transfers. Both GPUs contributed, including A1 work on A30. A30 holds the collected checkpoints, logs and evaluation artifacts; the laptop is not required to keep a VM-resident campaign alive. The engineering changes make results traceable, but passing an artifact audit is distinct from passing a scientific hypothesis test. [Training investigation](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/training-stability-update.md), [matched training protocol](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/17_training_stability.md).

## Relevant experiments and what they establish

### Corrected ordinary imitation and message masking

The final deterministic BF16 comparison was audited successfully on 21 September. Older progress notes that say this evaluation is pending are superseded by its completion receipt.

| Metric | Core B0 | Core A1 | Broader verified B0 | Broader verified A1 |
| --- | ---: | ---: | ---: | ---: |
| Historical semantic micro-F1 | 87.37% | 84.99% | 80.89% | 78.81% |
| Primary fix rate | 98.45% | 94.67% | 95.33% | 90.06% |
| Base-preserving primary fix | 66.86% | 63.24% | 63.25% | 59.55% |
| Base removal | 31.68% | 31.47% | 32.19% | 30.55% |
| Secondary improvement | 33.84% | 32.33% | 32.26% | 33.18% |
| Secondary regression | 0.0565% | 0.0439% | 0.0592% | 0.0450% |

B0 leads fidelity, primary fixes and base-preserving primary fixes. A1 has lower measured secondary regression and slightly less base removal; secondary rates use constraint-instance opportunities, not graph counts. This is a nuanced profile, not an A1 win. It is one training seed on the original corrected random split, which is now inspected.

Within the same frozen A1, normal core-test F1 is 84.99%, all-pressure-off F1 is 73.49%, primary-only is 77.40%, and secondary-only is 80.95%. Messages therefore affect the learned solution. Secondary-only no longer nearly reproduces normal inference as in the deprecated draft. The H2 artifact remains marked partial because the compact evaluation omits post-gold auxiliary semantics; the repair predictions and pressure variants themselves completed. [Completed audit](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/paper-research-comparison-20261003/evidence/precision-audit.json).

### Direct semantic-risk supervision

Eight three-epoch pilots compare B0/A1 at weights 0, 0.1, 0.3 and 1.0. On the fixed 1,280-row weighted validation screen, increasing A1's weight from zero to one raises candidate-decoded base-preserving fixes from 66.55% to 70.22% and lowers historical F1 from 85.16% to 84.33%. B0 at weight one reaches 72.40% and 86.12%, respectively.

These pilots demonstrate that direct symbolic supervision can move the preservation/fidelity tradeoff. They do not demonstrate an A1-specific advantage; B0 leads the main repair metrics at every matched weight. Rare regressions and device sensitivity require caution. These are sample-based screening results, not replacement full-test tables. [Completed pilots](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/semantic-pilots-final-20260928.md).

### Frozen consequence learning and factor diagnostics

The next change is conceptual: train on the outcomes of several possible edits for each fixed constraint, including satisfied, violated and unknown, rather than relying mainly on the observed historical action and binary auxiliary labels. B0 receives the same action features and outcome targets. The initial action feature was found to collapse to zero because its parent projection had collapsed; that queue was stopped and replaced by a corrected common noncollapsed representation. Its invalid results are excluded.

The corrected frozen-encoder screen fits three head seeds per model on 1,280 balanced development graphs. A1 has lower mean three-class NLL (0.1094 versus 0.1299), better known-outcome contrast accuracy (92.90% versus 90.00%), and lower raw risk regret (0.0452 versus 0.1196). However, it loses checkability more often: 0.587% versus 0.398%. The learnability gate passes and the architecture-promise gate fails. These are head-seed replications with fixed parent encoders, not independent full-training seeds. [Screen and gate](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-consequence-v2-comparison/report.md).

Mechanistic controls add useful but narrower evidence. On the original parent, disabling object-directed messages changes 282 of 1,280 candidate choices and reduces primary repair from 91.64% to 78.67%; subject/predicate message removals change only three/two choices. Some trained paths and the historical-edit projection had nearly collapsed, while fresh initialization showed nonzero gradients. This establishes uneven pathway use in that checkpoint, not a universal factor mechanism.

A matched binding control rotates factor states within graph and family, preserving their multiset and normalization while changing which definition receives each state. On 96 inspected `conflictWith` graphs, aligned states improve mean within-graph ranking by 20.2 points and supported safe selection by 38.1 points over deranged states across three head seeds. This is evidence that definition-to-state binding carries useful information. Its small, inspected population and frozen parents limit architectural attribution. [Message intervention](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/factor-pressure-message-v1/report.md), [binding control record](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-technical/19_factor_consequence_pilot.md:911).

### Joint learning and candidate support diagnostics

A matched warm-start joint pilot used 1,000 training graphs and two epochs. On 960 complementary development graphs, A1 repairs 82.81% versus B0's 76.35%, but much of that gap existed before adaptation; B0 has the lower consequence NLL. This motivated fresh training rather than treating the pilot as an architecture result.

The `oneOf` branch exposed a preservation-definition problem. Correcting an invalid value can require replacing the original triple, which EPPF necessarily rejects. A separately named replacement-aware utility and expansion from eight to 16 candidates made such actions available. After matched learning, A1 fixed 84 of 96 graphs and B0 87; repairs without measured collateral effects were 56 versus 57, near a pool ceiling of 60. This improves both systems, without showing a factor advantage or factual truth of replacement values.

For `conflictWith`, generic expansion raises checkability-retaining, base-preserving support only from 34/96 at eight actions to 39/96 at 32 and 40/96 at 80. The declared 50%-at-32 training gate failed. The program did not proceed as if more candidates had solved the problem. Later diagnostics separate rows where ranking misses an available acceptable action from rows where no such action exists in the pool. [Joint and proposal interpretation](/Users/miguel/Documents/Codex/2026-09-17/se/work/prep-repo/docs-conceptual/15_joint_consequence_pilot_interpretation.md).

### Fresh grouped full-training replication

To test a capability beyond ordinary imitation, the new split withholds graphs where `conflictWith` and `type` factors share the focus predicate. Every canonical focus-subject group containing that interaction is excluded from training, including rows with another primary family. Previously inspected development groups cannot enter selection or confirmation. Feature and output vocabularies are refitted from permitted training groups; the full-data parents are not reused as initializations.

The partition permits 294,208 training rows; 273,885 have expressible historical targets under the fresh vocabulary. The rebuilt feature table has 12,338 IDs, with 754 entity and 218 predicate output classes. The complete expressible selection set has 7,510 event and 8,149 ordinary rows. Another 1,215 selection targets remain explicitly unexpressible. Confirmation reserves 20,000 event and 14,511 ordinary source rows before decoder filtering. This grouping is stronger than a row split, but does not establish generalization to all unseen entities, all constraint combinations or future timestamps.

Nine fresh parent models completed: B0, full A1 and pressure-off A1 at seeds 42/43/44. The paired consequence-head and joint-training stages completed. On the **event development cohort**, the full joint comparison gives these descriptive means:

| Readout | A1 | Equally consequence-supervised B0 |
| --- | ---: | ---: |
| Historical semantic F1 | 31.96% | 12.10% |
| Base-preserving primary fix | 45.53% | 17.63% |
| Known-outcome contrast accuracy | 72.01% | 59.77% |
| Normalized candidate regret | 0.2779 | 0.4220 |
| Checkability loss | 2.757% | 0.949% |
| Known secondary regression | 0.362% | 0.145% |

A1 improves repair and consequence ranking across all three seeds, but also increases checkability loss. The frozen event gate fails. Higher historical F1 here also means this is not the desired worse-imitation/better-validator dissociation. The original random-split B0 result and this lower grouped B0 result measure different training distributions, vocabularies, objectives and decoding; they are not contradictory measurements of one model.

Separately trained pressure-off controls do not show stable repair benefit from outgoing messages: pressure-on minus off event EPPF is −21.15, −8.07 and +11.48 points across the three seeds. Keeping factor inputs while removing messages can perform well. Thus an A1/B0 difference cannot be assigned automatically to the residual message pathway. These pools contain pressure-on A1 proposals; the off comparison is conditional on that construction and is not a proposal-independent mechanism test. [Three-seed results](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-three-seed-summary-20261001.json), [pressure controls](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-pressure-three-seed-20261003/summary.json).

### Additional graph and action supervision

The program then tests more direct use of validator information. Graph-level supervision asks whether any candidate satisfies the acceptance criterion. Action-level supervision asks whether a primary repair retains the checkability of other previously known factors. Both models receive these train-only labels, with the withheld interaction absent from training.

All 18 auxiliary heads completed: three parent types, two supervision variants and three seeds. The declared conditional safe-versus-harmful repair ranking comparison yields:

| Seed | Informative subjects | A1 action-head accuracy | B0 action-head accuracy | A1 minus B0 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 24 | 97.92% | 60.42% | +37.50 points |
| 43 | 24 | 83.33% | 77.08% | +6.25 points |
| 44 | 104 | 92.31% | 99.04% | −6.73 points |

The sign reversal in seed 44 prevents a consistent A1 ranking claim. The pressure-on action-learning gain minus the corresponding off gain is positive in all seeds (+12.50, +4.17, +2.88 points), but every paired interval includes zero. Those small conditional populations do not establish an overall safe policy. Seed 42 was inspected while selecting this readout; seeds 43/44 are development replications on the same source cohort with different proposal pools. [Model comparison](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/model/report.md), [pathway comparison](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/grouped-action-final-20261003/pathway/report.md).

### Verification efficiency with the existing models

The newest study reuses those completed action heads and candidate pools. It orders candidates without validator-label access, applies the same exact base-preservation precheck to every method, validates in order, stops at the first acceptable repair, and abstains at budget exhaustion. Exact expectations handle score ties and random ordering. Primary comparison: acceptable repairs per **all** event rows at budget two.

Here, acceptable means primary satisfaction, retained base statement and no originally checkable fixed factor becoming unknown. It **does not forbid known secondary regressions**, prove factual correctness or establish global KG validity. Symbolic rejection supplies the acceptance guarantee within that criterion; the learned scorer does not supply it.

| Seed | A1 yield | B0 yield | Pressure-off A1 | A1 minus B0 [paired subject 95% CI] |
| --- | ---: | ---: | ---: | --- |
| 42 | 21.52% | 13.02% | 20.77% | +8.50 [+7.83, +9.16] points |
| 43 | 15.65% | 12.85% | 18.80% | +2.80 [+2.20, +3.40] points |
| 44 | 17.48% | 17.16% | 19.24% | +0.32 [−0.25, +0.85] points |

The mean A1/B0 gain is +3.87 points, with positive estimates in all seeds; seed 44's interval includes zero. Pressure-off A1 has a higher mean yield (19.60%) than full A1 (18.22%). This supports a practical benefit of the full A1 scores over B0 under this budget, while leaving a message-specific explanation unsupported.

At full budget, every ranking reaches the same finite-pool ceiling: 22.36%, 22.24% and 22.73% in seeds 42/43/44. The benefit is earlier discovery and fewer stopped checks, not a higher achievable ceiling. Unsupported rows incur work and remain in the denominator. Uniform random, historical B0 scores, original pool order and exhaustive verification are retained alongside all budgets. The 612 ordinary primary-`conflictWith` rows are reported separately.

All nine tests passed on A30. Live replay verified 12,045 candidate evaluations on a fixed sample of 32 unique source graphs, producing 3,744 timing records. The benchmark excludes initialization, generation, feature extraction and neural inference. It therefore establishes the measured verification-stage behavior, not complete-system acceleration. The study is exploratory on an inspected cohort and cannot replace the failed original gate. [Full report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/verification-efficiency-20261003/report.md).

![All seeds and budgets for the verification study](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/verification-efficiency-20261003/figures/verification_budget_yield.png)

## A coherent narrative for the next paper

### Central argument

Historical imitation, prediction of edit consequences, and acceptance of an edit are separate tasks. A model can imitate well without exposing reliable consequences; a model can predict consequences better yet make unacceptable unverified choices; and a useful candidate ranking can improve the yield of a symbolic verifier even when the learned model cannot be trusted to accept actions itself.

Neural constraint factors offer a structured interface for learning consequences at the definition/action level. The project now gives that interface more suitable supervision: multiple candidate actions, three-valued outcomes and explicit preservation targets. The evidence shows useful learning signals and some advantages over equally supervised B0, but also limits in checkability, candidate availability and message attribution. The paper's practical endpoint should be a verified repair procedure with abstention and a stated budget, rather than an unrestricted claim of safer direct neural edits.

This is a proposed organizing argument. Verification efficiency is the most direct current operational result, but its development status prevents presenting it as an independently confirmed architecture contribution.

### Proposed research questions

1. **Evaluation validity:** What changes when identity, grounding and bounded symbolic consequences are kept consistent across learning and evaluation?
2. **Consequence learning:** Do neural constraint factors improve prediction and ranking of edit consequences relative to a strong equally supervised passive model on a withheld interaction?
3. **Mechanism:** Which factor information is used, and do separately trained message-path controls demonstrate a stable additional benefit?
4. **Verified repair:** Can learned consequence rankings increase acceptable-repair yield at a fixed symbolic verification budget, with unsupported pools and abstention included?

These questions connect the experiments through one method-to-decision chain. They do not require every branch of the development history to become a main-text experiment.

### Proposed contributions and claim boundaries

| Contribution for a revised paper | Evidence currently available | Wording to avoid |
| --- | --- | --- |
| A reproducible bounded benchmark and grounded evaluation that preserve semantic identity and distinguish fidelity, fixing, preservation, regression and checkability | Complete corrected generation and artifact acceptance | Global Wikidata safety or universal checker equivalence |
| A neural factor interface for candidate-conditioned three-state consequence learning | Architecture, equal-target B0 comparison, frozen and fresh grouped learning studies | Factors uniformly outperform B0 or outgoing messages explain every gain |
| A controlled analysis separating state alignment, pathway use and pathway benefit | Binding intervention, inference masking and separately trained pressure-off arms | A message ablation alone proves architectural superiority |
| A finite-budget verification procedure with explicit acceptance and abstention | Three-seed development budget curves, baselines, paired uncertainty and live replay | Independent confirmation, zero collateral damage or end-to-end speedup |

The factor architecture can remain a major methodological contribution with these honest boundaries. To make its **performance advantage** a central empirical contribution, the paper still needs a clean confirmation of a selected claim. If future confirmation favors pressure-off A1, a useful result may concern definition-local factor representations rather than the write-back messages. That is a hypothesis to test, not a result to assume.

### Proposed title and abstract direction

Proposed title: **Learning Repair Consequences with Neural Constraint Factors and Symbolic Verification**.

The fidelity–safety gap can remain a framing concept or subtitle, provided safety is defined narrowly. A title centered only on superior imitation or a proven factor-message advantage would conflict with the current evidence.

The following is a draft narrative abstract for the current evidence, not a replacement manuscript abstract:

> Historical edits provide useful supervision for knowledge-graph repair, but agreement with a recorded edit does not determine its symbolic consequences. We study neural constraint factors as an interface for predicting the satisfied, violated and unknown outcomes of candidate edits under a bounded Wikidata validator contract. An identity-preserving benchmark and grounded evaluation separate historical fidelity, primary repair, evidence preservation, secondary regression and checkability. A strong passive baseline leads the corrected ordinary imitation comparison. On a grouped development split withholding an overlapping constraint interaction, factor-based consequence learning improves repair and ranking measures but increases checkability loss, showing that learned scores alone do not justify acceptance. We therefore evaluate ranked symbolic verification with abstention. Across three model seeds, the full factor model improves acceptable-repair yield over equally supervised B0 at a budget of two candidate validations by a descriptive mean of 3.87 percentage points. Pressure-off controls prevent attributing this gain consistently to outgoing factor messages. These development results motivate a repair workflow that combines learned candidate ordering with explicit symbolic acceptance and a declared verification budget.

### What belongs in the main paper

The main empirical sequence should be compact: corrected ordinary B0/A1 context; fresh grouped consequence learning with its failed checkability guardrail; a focused mechanism/control comparison; and verified-yield curves with matched baselines. Explain the common pool, acceptance criterion and developmental status before presenting the curves.

Place the optimization investigation, invalid action-feature cache, eight risk-weight pilots, warm-start pilots, `oneOf` policy corrections, generic expansion failures and detailed recovery records in an appendix or reproducibility companion. They explain why the final design exists, but a chronological collection of those trials would obscure the main argument. Retain their negative findings and identities in the evidence record.

## Changes required section by section

| Manuscript area | Required treatment |
| --- | --- |
| Abstract and Introduction | Replace every old empirical number. Reframe factors around consequence learning and verified ordering; retain the distinction between historical agreement and local validation |
| Research questions and contributions | Replace the assumed imitation gain with the questions above. Separate model use, mechanism benefit and verified decision quality |
| Background and task | Keep the core bounded repair formulation. State three-valued outcomes, lossless identity, edit applicability and the limits of triple projection |
| Validator table and methods | Reconcile the partly updated table with the current shared implementation. Remove contradictory legacy limitations and retain precise evidence boundaries |
| Factor architecture | Preserve the read/compute/write design, but document the actual grouped executors, candidate-conditioned heads, three-state targets, score aggregation and pressure-off control |
| Training and benchmark | Replace the old sample and supports. Distinguish original corrected imitation from the fresh grouped partition and train-only vocabulary fitting |
| Baselines and objectives | Describe B0 as the matched-backbone baseline in the ordinary study and equally consequence-supervised control in later studies. Keep Candidate-C/DP/SR only where accepted new results exist |
| Evaluation | Define each denominator and criterion. Distinguish EPPF, known regression, known-to-unknown loss, acceptable-repair yield, supported recall and stopped work |
| Results | Rebuild tables from authenticated new outputs. Label development versus ordinary test results and model-seed versus head-seed replication |
| Deletion and candidate-oracle claims | Remove 97.41% and old availability estimates as current evidence. Recompute any retained experiment; distinguish replacement from simple base deletion |
| Discussion and Conclusion | State benefits and failures together. Do not turn a failed gate into success through a later metric. Explain the verifier's role and abstention |
| Supplement and reproducibility metadata | Update configurations, counts, model lineage, seeds, precision, outputs and release pointers. Verify publication metadata against the eventual corrected release |
| Generative AI statement | Review against the actual assistance used for the new research and text; retain author responsibility without claiming completed author review |

## Readiness and the smallest useful next step

There is enough completed evidence to write the benchmark, architecture, evaluation, ordinary comparison and development findings now. There is not yet independently confirmed evidence for the headline that factor messages produce a generally stronger or safer model. The original grouped gate failed and confirmation was not triggered. The completed two-model campaign also does not establish a fully regenerated Candidate-C/DP/SR and four-heuristic manuscript table; configurations and smoke tests are not those experiments.

For a paper centered on verified repair efficiency, the next useful research step is a **separately frozen confirmation of that precise operational claim**, rather than more unrelated A1 tuning. That would need an explicit decision about the previously failed gate, without retrospectively changing it; a fixed acceptance criterion, budget, model roster, score and checkpoint rules; common proposal pools or a proposal-independent control; adequate paired power for the observed seed variability; and disclosure of development-driven selection. The pressure-off arm belongs in the comparison because it is stronger than full A1 on mean development yield. Measure neural inference and generation too if the paper claims practical runtime savings.

If acceptance is intended to exclude known secondary regressions, that stricter rule must be frozen and evaluated as a new criterion. The current verification experiment cannot silently be renamed zero-collateral repair. Likewise, the 20,000 reserved event rows are source identities before fresh decoder filtering, not an already measured final confirmation sample.

The remaining factor-conditioned proposal generation, a separately learned acceptance/abstention model, label-efficiency studies and stronger intervention claims are follow-up designs, not completed experiments or automatically queued work. Select one only if it resolves a specific limitation in the proposed narrative. The report recommends beginning the coherent rewrite now and reserving any new computation for that focused confirmation decision.
