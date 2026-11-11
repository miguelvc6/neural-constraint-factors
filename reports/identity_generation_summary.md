# Completed corrected bounded identity generation

**Status:** Full `bounded_identity_v2_minocc100` generation, row reconciliation, core acceptance, and persisted graph verification passed. This report was rendered on 2026-09-16 from the final manifests and verification records. No model training or corrected learned-model results are reported.

This generation uses validator semantics **4**, identity representation **2**, ordered neural action encoding **2**, and paired candidate action space **2**. The [semantic changes](symbolic_validator_semantics_changes.md) describe the checker, source identity, candidate, provenance, and manuscript corrections. The original v1 report and statistics are preserved in the [baseline archive](semantic_fixes_2026-09-16/v1_baseline/identity_generation_summary.md). The [decision record](bounded_validator_identity_and_dataset_decisions.md), [execution log](implementation_and_validation_log.md), and [technical reproduction guide](../docs-technical/14_identity_generation.md) provide the research and implementation context.

## Full population and differences from v1

All **1,910,794** parent rows were processed without additional sampling. Historical verification was recomputed under the corrected semantics before V1 was fitted once on the verified training population. The selected physical population contains **1,252,045 unique source records**: core training plus all verified validation and test records. Broader verified graph views reuse core and unexpressible shards.

| Split | Parent | Verified fixes | Core | Verified but unexpressible | Core change from v1 |
|---|---|---|---|---|---|
| train | 1,337,555 | 925,892 | 854,576 | 71,316 | +165 |
| val | 286,619 | 198,712 | 183,149 | 15,563 | +35 |
| test | 286,620 | 198,757 | 183,214 | 15,543 | +33 |

| Historical comparison | Rows |
|---|---|
| Primary pre/post outcomes changed from the authenticated v1 audit | 282 |
| Verified-fix membership changed from the authenticated v1 audit | 240 |
| Complete-edit V1 expressibility changed after the corrected fit | 3 |
| Net verified-fix count change from v1 | +232 |
| Net core count change from v1 | +233 |

Changed-membership counts are symmetric differences; net count changes are additions minus removals. Counts from the original counterfactual audits are historical diagnostics and are not substituted for this final generation. Excluded records are not classified as incorrect historical curation.

| Constraint family | Parent | Verified | Core: all splits | Core: train | Core change from v1 |
|---|---|---|---|---|---|
| conflictWith | 201,225 | 153,675 | 152,970 | 106,965 | +0 |
| distinct | 456,409 | 454,400 | 441,214 | 308,880 | +0 |
| inverse | 140,349 | 124,787 | 124,782 | 87,319 | +0 |
| itemRequiresStatement | 200,000 | 166,379 | 98,502 | 69,177 | +0 |
| oneOf | 13,709 | 3,029 | 2,993 | 2,130 | +14 |
| single | 239,446 | 105,653 | 105,629 | 73,857 | +219 |
| symmetric | 59,652 | 20,527 | 20,525 | 14,428 | +0 |
| type | 200,002 | 128,443 | 128,153 | 89,740 | +0 |
| valueRequiresStatement | 200,001 | 91,155 | 70,949 | 49,599 | +0 |
| valueType | 200,001 | 75,313 | 75,222 | 52,481 | +0 |

## Primary transitions and fixed eligibility

| Primary pre-state | Post satisfied | Post violated | Post unknown |
|---|---|---|---|
| violated | 1,323,361 | 114,957 | 93,413 |
| satisfied | 257,616 | 6 | 207 |
| unknown | 8,346 | 1 | 112,887 |

The fixed pre-violated parent denominator is **1,531,731**. Historical edits yield **1,323,361 verified fixes**. Of all parents, **587,433** are outside the verified-fix set; **102,422 verified fixes** are outside complete-edit V1 expressibility. Unknown post-states do not count as fixes. These are historical replay counts, not model predictions.

## Historical action and preservation

| Action | Parent | Verified | Core | Verified base-preserving | Core base-preserving |
|---|---|---|---|---|---|
| addition_only | 951,751 | 587,650 | 499,197 | 587,650 | 499,197 |
| deletion_only | 833,145 | 677,484 | 677,484 | 311,772 | 311,772 |
| paired | 125,898 | 58,227 | 44,258 | 25,631 | 15,251 |

| Core split | Addition only | Deletion only | Paired | Same-subject/property replacements |
|---|---|---|---|---|
| train | 349,492 | 474,067 | 31,017 | 16,303 |
| val | 74,860 | 101,724 | 6,565 | 3,416 |
| test | 74,845 | 101,693 | 6,676 | 3,466 |

Same-subject/property replacements are a subset of paired edits: **37,097 verified**, **23,185 core**. They must not be added to the three action rows. Deletion of a conflicting witness can preserve the base; replacement of the base value does not count as base retention.

## All-row core acceptance

Every core row was independently re-evaluated from evidence and raw historical slots. Stored labels and eligibility flags were checked against recomputed outcomes. The acceptance scan also checked full edit applicability, complete operations, every legal V1 slot, and exact grounding to the recorded historical action.

| Core split | Rows checked | All checks passed | Failures | Exact V1 historical grounding | Coverage |
|---|---|---|---|---|---|
| train | 854,576 | 854,576 | 0 | 854,576 | 100% |
| val | 183,149 | 183,149 | 0 | 183,149 | 100% |
| test | 183,214 | 183,214 | 0 | 183,214 | 100% |

| Acceptance check | Passing rows / all core rows |
|---|---|
| primary_recomputed | 1,220,939 / 1,220,939 (100%) |
| primary_pre_checkable | 1,220,939 / 1,220,939 (100%) |
| primary_pre_violated | 1,220,939 / 1,220,939 (100%) |
| primary_post_checkable | 1,220,939 / 1,220,939 (100%) |
| primary_post_satisfied | 1,220,939 / 1,220,939 (100%) |
| edit_fully_applicable | 1,220,939 / 1,220,939 (100%) |
| complete_operations | 1,220,939 / 1,220,939 (100%) |
| v1_all_slots_legal | 1,220,939 / 1,220,939 (100%) |
| v1_exact_historical_grounding | 1,220,939 / 1,220,939 (100%) |
| stored_labels_consistent | 1,220,939 / 1,220,939 (100%) |
| stored_core_membership_consistent | 1,220,939 / 1,220,939 (100%) |

This proves complete historical-action expressibility for the checked core cohorts. It does not imply that a learned proposal includes each target. Candidate-C/DP/SR now share bounded paired search, and their inference diagnostics separately measure actual candidate recall. Broader verified held-out cohorts intentionally retain unexpressible targets and are outside this 100% core acceptance requirement.

## Frozen representations and vocabulary support

The lossless semantic interner contains **8,161,872 terms**. The fixed input feature domain remains **98,873 entries**, with trainable UNK **98,872**. V1 was fitted once on **925,892 corrected verified training rows**. Held-out targets do not enlarge either output group. Input UNK is not an executable output reference; role aliases are grounded using true semantic identities.

| Output group | Concrete constants | Allowed role indices | Complete classes including NONE |
|---|---|---|---|
| entity | 3,040 | 4 | 3,045 |
| predicate | 479 | 3 | 483 |

| Positive core-training support per concrete class | Classes |
|---|---|
| 0 | 50 |
| 1-9 | 2,585 |
| 10-99 | 610 |
| >=100 | 274 |

The **50 zero-support constants** are retained. They are eligible from the verified-training fit but receive no positive targets after whole-edit core filtering; they are not described as positively supervised. The output vocabulary fingerprint is `f7d0e779af8015b06ce890fd43ff6259c8444433db80401cb568cbe5cd804374`.

## Primary and secondary label balance

Training counts cover core training. Validation/test counts cover all verified held-out records, including their unexpressible strata. These are definition-level historical supervision counts; secondary unknowns remain explicit.

| Population | Role | State | Satisfied | Violated | Unknown |
|---|---|---|---|---|---|
| train | primary | pre | 0 | 854,576 | 0 |
| train | primary | post | 854,576 | 0 | 0 |
| train | secondary | pre | 34,741,791 | 1,565,424 | 7,254,860 |
| train | secondary | post | 34,943,149 | 989,050 | 7,629,876 |
| val | primary | pre | 0 | 198,712 | 0 |
| val | primary | post | 198,712 | 0 | 0 |
| val | secondary | pre | 7,920,324 | 362,546 | 1,640,312 |
| val | secondary | post | 7,967,807 | 232,989 | 1,722,386 |
| test | primary | pre | 0 | 198,757 | 0 |
| test | primary | post | 198,757 | 0 | 0 |
| test | secondary | pre | 7,911,619 | 359,388 | 1,641,068 |
| test | secondary | post | 7,958,276 | 231,511 | 1,722,288 |

Checkable secondary coverage can change after editing. Satisfaction and regression summaries require their stated supports. Uniform core primary labels are guaranteed by selection and do not demonstrate learned constraint discrimination.

## Physical graph storage and persisted verification

| Stored split | Representation | Graphs | Nodes | Edges | Compressed GiB |
|---|---|---|---|---|---|
| train | eswc_passive | 854,576 | 137,211,000 | 138,568,254 | 1.291 |
| train | factorized | 854,576 | 872,460,076 | 1,347,110,066 | 7.981 |
| val | eswc_passive | 183,149 | 29,273,713 | 29,564,484 | 0.277 |
| val | factorized | 183,149 | 187,301,163 | 288,892,708 | 1.713 |
| test | eswc_passive | 183,214 | 29,419,077 | 29,712,490 | 0.278 |
| test | factorized | 183,214 | 187,626,364 | 289,338,080 | 1.715 |
| val_unexpressible | eswc_passive | 15,563 | 671,514 | 668,914 | 0.015 |
| val_unexpressible | factorized | 15,563 | 18,327,444 | 24,554,858 | 0.144 |
| test_unexpressible | eswc_passive | 15,543 | 740,789 | 738,382 | 0.015 |
| test_unexpressible | factorized | 15,543 | 18,691,807 | 25,004,766 | 0.147 |

Physical totals: **2,504,090 graphs**, **1,481,722,947 nodes**, **2,174,153,002 edges**, and **14,576,440,358 compressed bytes** (13.575 GiB), in **2,450 verified shards**. All **14 graph views** reconcile with their row cohorts. Broader verified views reuse stored shards and are excluded from the physical totals.

Construction audits check semantic endpoints, predicate-occurrence separation, neural features, parameter branches, reverse wiring and both graph edge views. The independent persisted verifier hashes and reloads every shard, checks source identity, targets, labels, features and index bounds, and reconciles exact ordered row-group coverage and reused views. These are complete artifact consistency checks, not learned-model results.

| Completed stage | Runtime seconds |
|---|---|
| Source correction | 217.91 |
| Primary verification before fitting V1 | 456.47 |
| Final labeling | 1226.67 |
| Full row reconciliation | 578.19 |
| Core acceptance: summed split runtimes | 208.91 |
| Graph generation | 2054.49 |
| Persisted graph verification | 222.53 |

Timings describe local generation and verification. Summed per-split acceptance runtimes are not claimed to be a single end-to-end wall-clock measurement.

## Contract versions and provenance

| Contract | Version |
|---|---|
| validator_semantics_version | 4 |
| candidate_action_space_version | 2 |
| candidate_objective_version | 2 |
| effective_hierarchy_policy_version | 1 |
| hierarchy_cache_schema_version | 2 |
| hierarchy_parser_version | 2 |
| hierarchy_schema_version | 2 |
| identity_representation_version | 2 |
| neural_action_encoding_version | 2 |
| output_grounding_version | 1 |
| prediction_evaluation_schema_version | 3 |

Old v1 labels, graph topology, secondary labels, vocabularies, predictions and checkpoints were not reused as corrected truth. The fixed input vocabulary and immutable historical hierarchy remain authenticated shared inputs. Runtime registry identity, semantic interner identity, split identity and row order are enforced at training/evaluation boundaries.

These artifact paths are relative to the canonical A30 repository described in
the [consolidation record](../docs-technical/23_a30_consolidation.md).

| Artifact | SHA-256 |
|---|---|
| Full row verification (`data/interim/bounded_identity_v2_minocc100/row_verification.json`) | `5c581b4912c1eeaeb51e6659e4c8366901e115fd7aac3436b310b56033b662a7` |
| Persisted graph verification (`data/processed/bounded_identity_v2_minocc100/verification.json`) | `3326154fa6ff6ef72cc10170e0a3f38a8d3778a0d149f66e6609ef58b31e3792` |
| All-core acceptance (`data/interim/bounded_identity_v2_minocc100/identity_acceptance_tests.json`) | `6e00d747a8351450ef8d32d255ded17bb9c90ba372719c366e07f2dfc2d9504d` |
| Cohort manifest (`data/interim/bounded_identity_v2_minocc100/dataset_manifest.json`) | `da49687fa12c0f33dec88fd2d477ba6f2985439981f679270ef38daef964f1a4` |
| Label manifest (`data/interim/bounded_identity_v2_minocc100/label_manifest.json`) | `c8328bd1cde101e74b403438a49094d20a1197d1472a7471121c8667e889fab1` |
| Corrected source manifest (`data/interim/bounded_identity_v2_minocc100/semantic_sources/manifest.json`) | `c5b0c9400252e5252c2ffda249a3fb342861a87ef589b7f5e0ce38500bcae563` |
| Primary verification manifest (`data/interim/bounded_identity_v2_minocc100/primary_manifest.json`) | `b53608370d627bbb49a8925291df3687c0021888c351bc530c8de573114bd90d` |
| Graph generation manifest (`data/processed/bounded_identity_v2_minocc100/generation_manifest.json`) | `153e7e009f17a25de1cd29d789cfefdd60d0b7a8cb48db9f9915efb264a1031d` |
| Identity contract (`data/interim/bounded_identity_v2_minocc100/identity_contract.json`) | `bb28ee19ee4f2b103dd63629208788cb361e214962409a3ceff1227302bdb445` |
| Frozen output vocabulary (`data/interim/bounded_identity_v2_minocc100/target_vocabs.json`) | `bd524a0bc7162f85c384dda4219c8d29feb449dc5d8a190a5abd86cb94757bd2` |

| Bound input | SHA-256 |
|---|---|
| input_vocabulary_sha256 | `1bbc8cd77ba01a215e68594ffabc0e20e700d53cc27d55414d6c9fb28e8e242b` |
| semantic_interner_sha256 | `196132af709ceb119a4e43e621e79b6c1fe131abbec26871abc1bfdf8199baca` |
| registry_sha256 | `f263b5a33d9d49af971692e2d180bfd7b89d678625f0547682cee035af81ae4b` |
| hierarchy_sha256 | `2c331f662799715d5a2fda042061fa88c0922801c5dfa29601c029244ce1b1f4` |

The hashes above bind the final reports and manifests. Large row/shard bytes were checked by the referenced completed verifiers; this Markdown renderer reconciles their attestations and does not substitute for those scans.

## Configuration and secondary-label integration

All five corrected configurations were generated against these final artifacts. The [actual configured-model smoke](semantic_fixes_2026-09-16/model_config_smoke.md) passed legal output masks, batch parity, ordered action scoring, and target-independent inference on an actual unexpressible validation graph using fresh weights. It records instantiated parameter counts without claiming parameter matching or learned model quality.

The [secondary-label comparison](semantic_fixes_2026-09-16/secondary_label_impact.json) matches common source rows and decoded constraint identities across generations. Secondary labels change on 3,886 common selected rows, including 2,716 training rows; all changes are type/value-type checks. Primary transition changes alone therefore understate the changed supervision. Detailed interpretation appears in the [semantic changes](symbolic_validator_semantics_changes.md).

## Reproduction and interpretation

The [technical generation guide](../docs-technical/14_identity_generation.md) gives the complete ordered build sequence. Production checks are implemented by [row/graph verification](../scripts/verify_identity_dataset.py) and [all-core acceptance](../src/modules/identity_acceptance.py). The final checks can be reproduced from the repository root:

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --dataset data/interim/bounded_identity_v2_minocc100 --stage rows --workers 8
IDENTITY_ACCEPTANCE_DATASET=$PWD/data/interim/bounded_identity_v2_minocc100 IDENTITY_ACCEPTANCE_WORKERS=8 TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/pytest -q tests/test_identity_dataset_acceptance.py
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --dataset data/interim/bounded_identity_v2_minocc100 --stage graphs --workers 8
```

The [implementation verification log](semantic_fixes_2026-09-16/pytest_final.log) and [independent checker verification](semantic_audit_2026-09-16/constraint_fix_verification.md) provide additional finite regression evidence. These checks establish the stated bounded behavior and artifact consistency; they do not establish global Wikidata safety or effects on future model predictions. Ranks, statement qualifiers, statement multiplicity and special snak kinds remain outside the paper’s chosen projection. Generation itself performed no model training. Subsequent isolated CUDA training and evaluation checks are documented in the [readiness follow-up](training_readiness_2026-09-17.md); they do not establish full-population candidate recall or the corrected empirical trade-off. Full training and evaluation are required to replace the manuscript’s explicitly marked historical results.
