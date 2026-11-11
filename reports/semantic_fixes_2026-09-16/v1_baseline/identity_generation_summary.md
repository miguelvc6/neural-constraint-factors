# Completed bounded identity generation

**Archived v1 baseline.** These results predate the subsequent validator-v4 and identity-v2 corrections. See the [current generation summary](../../identity_generation_summary.md).

**Status:** Implementation, complete dataset generation, and full artifact verification completed on 2026-09-16. No model training run or push was performed. The original repository was used read-only.

The [decision record](../../bounded_validator_identity_and_dataset_decisions.md) remains the research specification. The [implementation log](../../implementation_and_validation_log.md) records fixes, commands, failed checks and their resolutions. The [technical guide](../../../docs-technical/14_identity_generation.md) describes the interfaces and reproduction procedure.

## Completed implementation

- Retained audited-v3 bounded semantics and its closed-world policy for represented outgoing maps. Raw term identity alone does not establish an outgoing fact map.
- Separated lossless semantic identities, graph-local nodes, and frozen neural features. Rebuilt both passive and factorized topology, including the edge views required by the configured models and correct predicate-node offsets during batching.
- Froze V1 and the six-slot no-copy decoder. Shared role/constant grounding across historical labels, candidate evaluation, semantic fidelity, final metrics, and persisted prediction replay. Partial and illegal requests remain visible to uncertainty and fidelity accounting.
- Added core, broader verified, and historically unexpressible held-out evaluation paths, per-type/action/preservation summaries, fixed denominators, primary/secondary probe separation, and checkpoint/provenance compatibility gates.
- Prepared all five comparison configurations with frozen output masks and the entire core validation split. Architectures, candidate budgets, and inference gold exclusion retain their existing definitions.

## Recomputed population

All **1,910,794** parent rows were relabeled. Primary outcomes and verified membership have **zero differences** from the authenticated identity-safe audit. Family, action, split, and concrete-output-support counts below reproduce the decision record without any additional sampling.

| Split | Parent rows | Verified historical fixes | Core | Verified but unexpressible |
|---|---:|---:|---:|---:|
| train | 1,337,555 | 925,727 | 854,411 | 71,316 |
| val | 286,619 | 198,677 | 183,114 | 15,563 |
| test | 286,620 | 198,725 | 183,181 | 15,544 |

The seven row files and fourteen graph views contain **854,411 core training rows** plus all verified held-out rows: **1,251,813 unique source records**. Unexpressible training rows are excluded by the agreed action-space condition. Broader held-out graph views reuse their core and unexpressible shards.

| Constraint family | Parent | Verified | Core, all splits | Core training |
|---|---:|---:|---:|---:|
| conflictWith | 201,225 | 153,675 | 152,970 | 106,965 |
| distinct | 456,409 | 454,400 | 441,214 | 308,880 |
| inverse | 140,349 | 124,787 | 124,782 | 87,319 |
| itemRequiresStatement | 200,000 | 166,379 | 98,502 | 69,177 |
| oneOf | 13,709 | 3,016 | 2,979 | 2,123 |
| single | 239,446 | 105,434 | 105,410 | 73,699 |
| symmetric | 59,652 | 20,527 | 20,525 | 14,428 |
| type | 200,002 | 128,443 | 128,153 | 89,740 |
| valueRequiresStatement | 200,001 | 91,155 | 70,949 | 49,599 |
| valueType | 200,001 | 75,313 | 75,222 | 52,481 |

Distinct-values remains bounded-local uniqueness. Excluded rows are not classified as incorrect historical curation.

| Primary pre-state | Post satisfied | Post violated | Post unknown |
|---|---:|---:|---:|
| violated | 1,323,129 | 115,233 | 93,412 |
| satisfied | 257,572 | 6 | 207 |
| unknown | 8,347 | 0 | 112,888 |

The fixed pre-violated population is **1,531,774**: **1,323,129** become satisfied, **115,233** remain violated, and **93,412** become unknown under the historical edit. Of all parent records, **587,665** are outside the verified-fix set; another **102,423 verified fixes** are outside complete-edit V1 expressibility.

## Historical action and preservation

| Historical action | Verified | Core | Verified base-preserving | Core base-preserving |
|---|---:|---:|---:|---:|
| addition_only | 587,650 | 499,197 | 587,650 | 499,197 |
| deletion_only | 677,259 | 677,259 | 311,627 | 311,627 |
| paired | 58,220 | 44,250 | 25,630 | 15,250 |

Same-subject/property replacements are a subset of paired edits: **37,092 verified**, **23,179 core**. The three action rows partition the population; replacements must not be added to them. Deleting a conflicting witness can preserve the base. Replacing an erroneous base value is distinct from definite base retention.

## Frozen representations and vocabulary

The semantic interner contains **8,162,752 terms**, while the input embedding domain remains **98,873** entries. Trainable UNK is **98,872**, distinct from zero/NONE and from an ungroundable output. Representation and grounding contracts are version **1**, alongside validator semantics **3**.

V1 retains **3,039 entity/value constants** and **479 predicate constants**. Its complete output domains include permitted role references and NONE: 3,044 entity classes and 483 predicate classes. No held-out target expands these sets.

| Positive core-training support per concrete class | Classes |
|---|---:|
| 0 | 50 |
| 1-9 | 2,584 |
| 10-99 | 610 |
| >=100 | 274 |

The 50 zero-support constants are retained and are not described as positively supervised.

## Recomputed label balance

Primary labels are violated before and satisfied after the historical edit on every selected row. Training contains the core; validation/test counts below contain all verified held-out rows. These are historical supervision counts, not model predictions or accuracy results.

| Population | Role | State | Satisfied | Violated | Unknown |
|---|---|---|---:|---:|---:|
| train | primary | pre | 0 | 854,411 | 0 |
| train | primary | post | 854,411 | 0 | 0 |
| train | secondary | pre | 34,736,862 | 1,562,563 | 7,253,005 |
| train | secondary | post | 34,938,215 | 986,195 | 7,628,020 |
| val | primary | pre | 0 | 198,677 | 0 |
| val | primary | post | 198,677 | 0 | 0 |
| val | secondary | pre | 7,919,226 | 361,939 | 1,639,864 |
| val | secondary | post | 7,966,705 | 232,383 | 1,721,941 |
| test | primary | pre | 0 | 198,725 | 0 |
| test | primary | post | 198,725 | 0 | 0 |
| test | secondary | pre | 7,910,380 | 358,789 | 1,640,616 |
| test | secondary | post | 7,957,037 | 230,913 | 1,721,835 |

Secondary totals count the existing selected definition-level checks, including unknowns. Their checkable coverage changes after editing. Conditional satisfaction/regression summaries require their stated denominators; they do not certify global safety. Trivial primary class balance cannot demonstrate learned constraint discrimination.

## Stored graphs and full verification

| Stored split | Representation | Graphs | Nodes | Edges | Compressed GiB |
|---|---|---:|---:|---:|---:|
| train | eswc_passive | 854,411 | 137,204,656 | 138,561,838 | 1.291 |
| train | factorized | 854,411 | 872,319,487 | 1,346,871,838 | 7.979 |
| val | eswc_passive | 183,114 | 29,272,197 | 29,562,938 | 0.277 |
| val | factorized | 183,114 | 187,270,584 | 288,841,206 | 1.713 |
| test | eswc_passive | 183,181 | 29,417,321 | 29,710,716 | 0.278 |
| test | factorized | 183,181 | 187,591,108 | 289,279,724 | 1.714 |
| val_unexpressible | eswc_passive | 15,563 | 671,602 | 669,002 | 0.015 |
| val_unexpressible | factorized | 15,563 | 18,327,478 | 24,554,688 | 0.144 |
| test_unexpressible | eswc_passive | 15,544 | 740,978 | 738,570 | 0.015 |
| test_unexpressible | factorized | 15,544 | 18,692,023 | 25,005,028 | 0.147 |

Stored totals: **2,503,626 graphs**, **1,481,507,434 nodes**, **2,173,795,548 edges**, **14,574,061,425 compressed bytes** (13.57 GiB), in **2,450 shards**. Broader views do not duplicate storage.

Every graph passed an independent construction audit of semantic endpoint identity, occurrence separation, feature mapping, parameter branches, reverse wiring, and both edge views. The separate persisted audit hashed and reloaded every shard; checked targets, source identity, labels, features and index bounds; and reconciled exact ordered row-group coverage and all fourteen views.

The complete source audit reconciled every parent ledger entry, authenticated source identity, split assignment, selected semantic field, historical target grounding, and primary/secondary label vector. Its first run completed data checks but failed final JSON serialization; the corrected full rerun passed. See the execution log for this and earlier defects, including the non-flattened edge-view correction made before full graph generation.

Full graph generation took **1925.77 s**; the corrected full row audit took **654.38 s**; persisted graph verification took **253.18 s**. The final 1,024-row resource pilot took 55.23 s, peaked at 4,282,712 KiB RSS, and predicted approximately 14 GiB of compressed graph storage. These timings describe local generation/verification, not training performance.

Validation: **206 tests passed, 3 CUDA-only tests skipped**, with three dependency deprecation warnings; the suite took 11.72 s. Tests include independent semantic counterexamples, raw-to-replay pilots, partial grounding, ordered uncertainty, batching, vocabulary masks, inference gold exclusion, and ordinary/grouped-factor neural forward passes. No optimizer was used in the explicit neural smoke tests.

## Artifacts and provenance

- [Full row statistics](identity_dataset_statistics.json) and [full graph verification](identity_graph_verification.json).
- Imported provenance (`data/provenance/identity_v1/import_manifest.json`), identity contract (`data/interim/bounded_identity_v1_minocc100/identity_contract.json`), and cohort manifest (`data/interim/bounded_identity_v1_minocc100/dataset_manifest.json`).
- Label manifest (`data/interim/bounded_identity_v1_minocc100/label_manifest.json`) and graph generation manifest (`data/processed/bounded_identity_v1_minocc100/generation_manifest.json`).
- [Technical implementation guide](../../../docs-technical/14_identity_generation.md) and [execution log](../../implementation_and_validation_log.md).

The data paths above are relative to the [canonical A30 repository](../../../docs-technical/23_a30_consolidation.md). Import provenance pins the corrected validator reference, authenticated coverage and V1 audits, registry, fixed 1 July 2018 hierarchy, raw sources, and parent splits. The historical non-core aggregate-manifest mismatch remains documented; that file was not consumed. Older topology, secondary labels, predictions, and checkpoints were not reused as corrected truth.

## Remaining work and limits

No implementation or dataset-generation blocker remains. Corrected model training, trained-model predictions, uncertainty estimates, and empirical manuscript replacement remain downstream work requiring separate authorization. The current configurations preserve existing experiment templates; seed and uncertainty-reporting choices must be finalized before corrected experiments. Old manuscript results remain stale.

The result implements bounded validation, not complete historical Wikibase equivalence or global safety. Fixed-cutoff hierarchy evidence, bounded-local uniqueness, unavailable qualifiers/ranks/multiplicity, unsupported special snaks and separator-dependent definitions, and source-definition discrepancies remain declared limitations. The finite tests and full data reconciliation establish the checked behavior and artifact consistency; they are not a theorem about every possible future input. GPU-only behavior was not exercised.
