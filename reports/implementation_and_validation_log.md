# Implementation and validation log

This dated log records the validator and dataset corrections. The
[supplementary release guide](../docs-technical/11_zenodo_release.md) indexes the
completed experiments that followed this work.

## Scope and authority (2026-09-16)

The specification is [the agreed decision record](bounded_validator_identity_and_dataset_decisions.md). The worktree started at `de39acd` (source-only initialization from corrected validator revision `018e2845de43bdb9480a1aa9a7791befb8b317ee`), with only `data/raw/` populated and the decision record untracked. The manuscript contains stale dataset counts, collapsed-identity assumptions, and model results; it is context, not semantic authority.

All changes and generated artifacts belong in this repository. `/home/mvazquez/fidelity-safety-gap` is a read-only provenance source. No model training, push, or publication is authorized. Retraining and empirical result replacement in specification §10.6 remain downstream work requiring separate authorization; this implementation must make their corrected inputs and evaluation paths ready.

## Required completion evidence

- Verify raw shard hashes and audited source-key/parent-split lineage; import only compatible pinned registry, hierarchy, feature encoder, semantic records, V1, and cohort flags. Preserve original artifacts and the documented non-core aggregate-manifest mismatch.
- Version semantic identity, graph structure, feature IDs, grounding, and persistence separately from validator semantics. Keep threshold-100 features and V1's reference sets, including zero-support constants.
- Share lossless state construction, role/constant grounding, historical labels, candidate evaluation, and final/replayed metrics. Preserve all six prediction slots and uncertainty.
- Rebuild passive and factorized graphs without false UNK aliases; preserve predicate occurrences, factor selection, and the existing bounded completeness policy.
- Test the explicit regression properties and independently reasoned counterexamples before full generation. Verify real raw-to-graph-to-metric traces and a small end-to-end cohort.
- Measure a resource pilot, then materialize the entire corrected eligible training population and core/broader held-out strata; reconcile all rows, transitions, per-family/action counts, and exclusions. Audit counts are reference observations, not acceptance thresholds for semantics.
- Update technical documentation, provenance, statistics, and limitations. Do not silently change research design or claim corrected model results without training.

## Initial inspection

Commands: read the attached task, `AGENTS.md`, and all sections of the decision record; `git status --short`; `git log -5 --oneline`; `rg --files`; inspect validator-v3 documentation and manuscript semantic/data/result passages; read-only inventory of the original repository and audit manifests; `df -h .`; `free -h`.

Findings: original repository HEAD is follow-up audit `3f256b68`; full coverage audit `8582c541` and corrected validator `018e284` are available in its history. The original current validators were restored to an older version, so they must not replace this worktree's corrected validators. Full semantic sidecars and source mappings are available locally. The pinned hierarchy-v2 artifact is in the original repository's archived generation, not its current `data/static/`. Approximately 207 GiB disk space is available; capacity must be reassessed after the graph pilot. No artifacts have yet been certified for reuse.

## Validation status

**Complete for the authorized implementation and dataset scope.** All 1,910,794 parent rows were relabeled and reconciled, with zero primary-outcome or membership differences from the authenticated audit. All 1,251,813 selected rows passed raw-field and grounding verification. All 2,503,626 passive/factorized graphs passed construction audits and full persisted verification across 2,450 shards. The full repository suite passed 206 tests, with 3 CUDA-only skips. See the [completion report](identity_generation_summary.md) for counts, artifact links, and remaining limitations.

No model training run or push was performed. Corrected model experiments and replacement of manuscript results remain downstream work requiring separate authorization.

## Provenance import and first regression pass

Added `scripts/import_identity_provenance.py`. Executed `.venv/bin/python scripts/import_identity_provenance.py`: imported 85 authenticated files under `data/provenance/identity_v1`, checked the working copies of all 27 raw shards, and reconciled every source index/key, parent row, split, and old-sample flag for **1,910,794 rows**. Parent membership is bijective within train **1,337,555**, validation **286,619**, test **286,620**. Reference manifests were matched against pinned Git objects before using their file hashes. NPY lineage arrays had no independent historical checksum, so every entry was checked against the authenticated semantic records before reuse. The non-core aggregate-manifest mismatch is retained in the import manifest and that historical file is not used.

All four core validator source hashes matched the audited reference before modification. Preserved independent reference copies under `data/provenance/identity_v1/validator_reference/`.

Executed `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_validator_semantics_v3_regressions.py tests/test_class_hierarchy_v2.py tests/test_constraint_identity_v3.py tests/test_partial_edit_metric_parity.py tests/test_candidate_loss_masks.py`: **65 passed**, three dependency deprecation warnings, 20.10 s. This initial test invocation used the existing tests' default temporary-file locations; subsequent invocations explicitly set `TMPDIR=$PWD/data/tmp` to keep scratch artifacts in the repository.

## Identity bridge and evidence boundary

Engineering format: a versioned compact semantic interner, preserving V1's original class numbers for retained constants and role references; an independent frozen 98,873-entry feature mapping; graph-local structural indices from semantic IDs. Semantic IDs are never additional embedding rows. V1 validation confirmed all **3,518 constants** retain their exact reference identities. The production decoder has no copy extension.

The full description-boundary scan is recorded in `reports/evidence_boundary_scan.json`. No item-valued focus object lacked outgoing evidence. Some literal/non-item objects had no supplied descriptions, but the old row adapter unconditionally fabricated empty outgoing fact maps for every object role. The new identity rows carry `described_owners`; supplied maps and explicit witness subjects alone establish represented subjects. This implements the decision record's explicit identity-versus-evidence distinction; it does not adopt an open-world policy for represented maps. Recomputed cohort accounting will quantify any corpus effect rather than assume unchanged counts.

Shared candidate evaluation now resolves frozen V1 references before symbolic operations and retains both raw slots and per-slot grounding statuses. Even an operation with three invalid output classes remains an unresolved request instead of becoming an intentional no-op. Historical evaluation uses separate raw semantic target fields, independently of decoder expressibility. The graph builder accepts distinct semantic nodes with a shared UNK feature. Unexpressible held-out target components use `-1` metadata, never executable UNK/NONE substitutes.

Executed `TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_identity_pipeline.py`: **6 passed**, three dependency warnings, 7.19 s. Fixtures independently cover symmetric reversal between unseen endpoints, constant/role equivalence, graph batching, renaming and feature-threshold invariance, illegal classes and absent roles, identity without evidence, distinct cardinality values, and candidate isolation.

## External semantic cross-checks

Retrieved Wikidata's property-constraint portal (page revision `2492345978`) and inverse help (revision `944878160`, last edited 2019-05-19) on 2026-09-16. Checked the documented P2306 inverse-property parameter and its singularity, and the explicitly global scope of Wikidata distinct-values versus this benchmark's bounded-local scope. Search retrieval also confirmed P2306/P2305 roles for item/value-requires-statement and the three P2309 selectors. See the technical identity-generation document for source links and limitations. Attempts to fetch the already documented WikibaseQualityConstraints commit `e58668f5d76db19681c1f38e6a2f6d818da35faa` returned cache misses; no new claim of independently inspecting that reference implementation is made.

## Small end-to-end pilot

Added `scripts/build_identity_dataset.py` with separate pilot, semantic-table preparation, labeling, and materialization stages. The first pilot invocation failed with `KeyError: nodes`: hierarchy v2 uses `records`. Fixed that schema lookup and removed redundant scanning after each family quota. The failed invocation was observed terminal before rerunning.

Executed `TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py --stage pilot --output data/interim/identity_pilot_minocc100 --rows-per-family 4`: **40 raw traces checked**, four rows from each of all ten families, **40 passive and 40 factorized graphs**. The pilot covers satisfied, violated, and unknown outcomes rather than selecting only easy fixes. Predicate-occurrence topology, PyG batching/unbatching, tensor persistence, label/candidate parity, final metrics, prediction manifests, and prediction replay passed. Final replay uses synthetic historical/no-op actions, explicitly **not model predictions**. Report: `data/interim/identity_pilot_minocc100/pilot_report.json`; elapsed 10.51 s including imports, peak RSS 1,065,760 KiB. Graph files: passive 237,161 bytes / 3,227 nodes / 3,262 edges; factorized 2,962,949 bytes / 51,907 nodes / 76,228 edges. This first-row-per-family pilot is not a population resource estimate.

A broader regression run initially found three fixture failures because fixtures deliberately construct evaluators without calling `__init__`. Added an explicit legacy default for the new optional vocabulary attribute without weakening the identity constructor's frozen-vocabulary requirement. Reran the affected paths together with validators, hierarchy, primary identity, candidate masks, graph batching, and provenance: **80 passed**, three dependency warnings, 8.97 s.

Executed a separately named **1,024-row uniform resource pilot**, sampled with seed 20260916 from the audited core training plus all verified held-out population: `--stage pilot --output data/interim/identity_resource_pilot_minocc100 --sample-size 1024`. All sampled historical primaries reproduced violated → satisfied; secondary labels, graph batches, final metrics, and persisted replay passed. Elapsed **37.48 s**, peak RSS **4,347,056 KiB**. The sample includes all ten families; it does not change any final population, split, vocabulary, or training budget. Full regeneration remains pending.

Tested gzip level-1 graph storage on both complete resource-pilot graph files, including actual decompression and torch loading of all 1,024 graphs. Passive: 9,826,073 → **1,264,519 bytes**; factorized: 64,135,677 → **8,218,158 bytes**. Compression plus loading took 0.77 s and 1.61 s respectively. Uniform-sample extrapolation suggests approximately 11 GiB of compressed graph storage for 1,251,813 selected rows across both representations; this is an estimate, not a full-corpus measurement or runtime promise. Broader held-out graph views will reuse core/unexpressible shards instead of duplicating them. The source scope remains the full selected population.

The persistence regression run found an old test's assumption that temporary files always live outside the repository. Corrected the assertion to resolve both portable relative paths and absolute external paths; the production manifest's relative-path behavior was already correct. A new compression fixture initially serialized the same mutable graph object twice; corrected it to use two independent graph objects, matching production row construction. Neither change alters semantic acceptance criteria.

## Structural and preservation review

Review found that a forced predicate occurrence was still registered as the canonical node for its semantic property. A later property-valued endpoint could therefore reuse an occurrence node. Corrected `GlobalToLocalNodeMap` to keep forced occurrences outside the endpoint lookup. Added a property-as-endpoint counterexample and a true-role-alias fixture. Repeated projections of the same raw owner are now checked for equality and represented once. Missing fact or parameter identities fail generation instead of becoming semantic UNK.

Added an independent graph audit, invoked for **every** production graph: it derives raw row triples independently, checks injective endpoint identity, unique predicate/factor occurrences, frozen feature values, parameter branches, reverse wiring, complete node accounting, output targets, and source identity. Existing factor-scope tests cover the selected wiring semantics. This audit exposed no further mismatch in the repeated 40-row raw-to-replay pilot. Revised graph node counts are 3,237 passive and 52,055 factorized; edge counts are unchanged in this pilot. Runtime 11.13 s; peak RSS 1,072,772 KiB.

Base-preservation review found that a potentially successful unresolved deletion could be reported as definite retention because the definite-state graph still contained the base. Preservation now replays possible base presence in delete-before-add order: ambiguous presence is `unknown`, neither definite retention nor removal. A later certain reinsert restores definite presence. Added regressions and retained fixed metric denominators. These are implementation corrections within the agreed ordered-uncertainty and identity contracts, not research-design changes.

The semantic preparation stage completed for all **1,910,794** records: **8,162,752** distinct semantic keys, independently of the frozen **98,873** input features. Artifact contract: `data/interim/bounded_identity_v1_minocc100/identity_contract.json`. Interner SHA-256 `38d3c80503bda4319f627499991f50bf6e9d67c1fc1f1718e81ea75ffd287373`. No model training occurred.

Two test commands initially named nonexistent scope/non-vacuity files and exited before running tests. Reran using the actual repository test paths. The focused identity/batching run passed **10 tests** (7.13 s); broader and revised-pilot validation follows below.

The revised identity/batching/supported-factor/partial-edit suite passed **19 tests** (8.94 s). Repeated the full 1,024-row resource pilot after the topology fixes and independent graph audit: **43.26 s**, peak RSS **4,259,752 KiB**, all primary outcomes and prediction replay unchanged. Passive nodes/edges: **174,236 / 175,654**; factorized: **1,073,232 / 1,657,552**. Node increases reflect the property-term/occurrence separation; small edge reductions reflect true-owner aliases. No cohort selection or candidate budget changed.

## Runtime integration and full labeling

Started full relabeling with `--stage label --output data/interim/bounded_identity_v1_minocc100 --workers 8`. This recomputes primaries on all parent rows and secondaries on all selected rows; it does not reuse audit labels as the new truth. Every primary is compared against its authenticated reference, and V1 expressibility is checked row by row. At 1,545,765 completed rows, no primary outcome differed from the audit. The final 365,029-row distinct-values training shard remains in progress at this entry.

Neural smoke tests instantiate an untrained model and run inference only, without an optimizer or parameter updates. They establish that the model indexes the fixed feature table, UNK remains trainable, predictions obey frozen masks, and unexpressible historical metadata cannot affect inference. Candidate templates now project semantic IDs to V1 references through raw pre-edit roles within their existing budgets. Previously, such semantic IDs could have been silently discarded as out-of-range decoder classes. Training-only gold inclusion and inference gold exclusion are unchanged.

H2 fidelity now uses grounded semantic actions. Its factor reports and downstream summarizer preserve primary/secondary separation and positive-label prevalence. Candidate, model-forward, H2, configuration, and prediction-artifact regressions passed **37 tests** (9.21 s). Added checkpoint identity/vocabulary checks for initialization, proposal loading, direct evaluation, and scheduler execution, including rejection of old passive checkpoints even if shapes fit. Index-only legacy prediction import is rejected for identity datasets. The extended integration run passed **46 tests** (10.00 s).

Added `scripts/verify_identity_dataset.py` for complete parent/selected-row reconciliation, raw-sidecar identity checks, target grounding, constant-support and label-balance accounting, and full persisted graph loading. Executed its `--stage runtime` to install SHA-256-verified pinned registry/hierarchy copies in the working repository's normal runtime locations. No existing incompatible file was replaced. Full row and graph verification await materialization.

Full labeling completed: **27/27 chunks, 1,910,794 rows, zero primary-outcome changes**, elapsed **1,092.5 s**. The last distinct-values training shard was substantially larger than the others; it remained running and was polled to terminal completion, never restarted. Materialization is now running.

The first complete repository suite reported **201 passed, 3 skipped, 1 failed** (11.29 s). The failure was another pre-existing absolute-temporary-path assumption in the strict checkpoint-initialization fixture after placing TMPDIR inside the repository. Fixed that assertion to resolve portable paths; the affected training/configuration tests then passed **11/11** (6.66 s). No assertion about semantic correctness was relaxed.

Added held-out split selection to evaluation and reranker inference, with distinct output directories for core, verified, and unexpressible views. Reranker predictions now persist six raw slots, grounding, row identities, fingerprints, and replayable Parquet manifests instead of requiring the legacy index-only import rejected by the new generation. Added a regression with a partial predicted operation. The identity/configuration/training-boundary test set passed **25/25** (7.59 s). Legacy historical parameter-count constants are omitted from identity configurations because V1 changes decoder dimensions; configurations explicitly retain V1 masks. Architectures and candidate budgets remain unchanged.

The next complete suite passed **204 tests**, with **3 CUDA-only tests skipped**, in 10.62 s. Configuration generation now uses the entire core validation split: the old 25,000-row prefix would favor the earliest families in source-ordered shards. This is an execution setting within the agreed core validation cohort, not a new cohort or test-based model-selection rule. The new compressed-shard/frozen-mask/configuration fixture passed with its four existing configuration tests. Subsequent checkpoint-path and actual-reranker-row-loader tests passed (10 and 26 tests respectively). Historical strata now require raw historical fields on identity rows, independently of whether a loader includes decoder target columns.

## Model edge-view integration correction

Direct inspection of the configured `use_edge_attributes=True` forward path found that the initial storage optimization incorrectly classified the non-flattened edge tensors as visualization-only. Those tensors are required model inputs. Restored both views **before full graph generation**. Also found that PyG's default batching did not offset `edge_attr_non_flattened`, whose values are predicate-node references. Added `IdentityGraphData` with the correct increment and an independent audit of the non-flattened view. A two-layer edge-attribute model fixture now compares standalone inference with the second graph of a batch whose node features differ; it also checks that unexpressible gold metadata has no inference effect.

The first graph-storage estimate and earlier pilots therefore describe an incomplete edge-view payload; they are superseded by the repeated pilots below. No full graph corpus had yet been generated, and no model was trained on that payload. Labels are unaffected. Preserved the exact full-labeling driver bytes at `data/interim/bounded_identity_v1_minocc100/source_snapshots/d9603efe7a2eacbf4d96a62c10a8eaec14cdddfe8b49ee15319a7fe8aa1b5000/scripts/build_identity_dataset.py`, matching the label manifest. New graph contracts fingerprint the corrected driver and graph data class. Existing incompatible generation chunks continue to fail closed on resume.

The corrected edge-view/model tests passed **29 tests with 3 CUDA-only skips** (8.78 s). The final 40-row pilot passed raw tracing, graph auditing, batching, labels, metrics, and replay in **11.75 s**, peak RSS **1,065,396 KiB**. Final 1,024-row resource pilot: **55.23 s**, peak RSS **4,282,712 KiB**; both representations retained their required edge views and all outcomes/replay checks passed. Gzip-1 compression and full reload produced **1,792,674 bytes passive** and **10,540,011 bytes factorized**, approximately **14 GiB** extrapolated for both full stored populations. Available disk space remained **206 GiB**. These replace the earlier incomplete-payload estimates.

Follow-up tests also ran a two-layer edge-attribute and role-embedding forward pass for both ordinary GIN and grouped factor-pressure models; standalone and batched predictions agree and changing gold metadata does not change inference. The focused identity suite passed **16 tests** (7.73 s). No optimizer or model-training run was started.

## Materialized cohorts and full graph run

Materialization completed successfully with no sampling: train **854,411**, core validation **183,114**, core test **183,181**, unexpressible verified validation **15,563**, unexpressible verified test **15,544**, all verified validation **198,677**, and all verified test **198,725**. Manifest: `data/interim/bounded_identity_v1_minocc100/dataset_manifest.json`. Unique selected rows are **1,251,813**; core rows across all three splits are **1,220,706**.

Started full graph generation with `--stage graphs --workers 16`, and complete independent row verification with `scripts/verify_identity_dataset.py --stage rows`. Every graph is audited during construction; persisted-shard verification will follow. Full completion remains pending until those stages terminate and reconcile.

The full repository suite after the final integration fixtures passed **206 tests**, with **3 CUDA-only skips** and three dependency deprecation warnings, in **11.72 s**. `git diff --check` passed. The five generated comparison configurations contain the identity contract and frozen V1 masks; no model checkpoint exists. Configuration creation is preparation only, not training.

Review of the running row-verification script found that comparing a Python boolean with a NumPy boolean promoted an aggregate counter to `numpy.int64`, which standard JSON cannot serialize. Corrected the accumulator to use a Python integer and added family/action counts by split for the final report. The already-running verifier retains its loaded code; its terminal outcome will be recorded before any rerun. This correction affects reporting only, not labels, membership, or generated graphs.

Confirmed the verifier serialization defect independently: the old comparison produces `numpy.int64` and `json.dumps` raises `TypeError`; the explicit integer conversion serializes normally. Source-record checking is now parallel by authenticated chunk through `--workers`, retaining every semantic-field, historical-grounding, and secondary-label consistency check. The graph verifier additionally checks unique storage paths, complete ordered row-group coverage, broader-view composition, source hashes, and graph-code fingerprints before reloading all shards. Verification reports now include their input-manifest and verifier-code hashes. `py_compile` passed for the revised verifier.

Configuration command: `TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/make_experiment_configs.py --variant bounded_identity_v1_minocc100 --encoding node_id --models-root models`. Independently loaded all five generated JSON files: each identity contract matches the dataset, entity/predicate output domains contain **3,044 / 483** classes including the permitted roles and NONE, and `validation_subset_size` is null. The models directory contains no `.pt` or `.pth` checkpoints.

The original sequential source audit was observed at terminal exit **1** after checking all **1,251,813 selected rows** and all split-membership assertions. It failed at final `json.dumps` with the anticipated `TypeError: Object of type int64 is not JSON serializable`; no semantic/data assertion failed. Because the source file had already been edited, Python's displayed traceback source lines came from the newer file, but the exception and loaded call stack identify the reporting failure. Started a complete corrected rerun, not a report reconstructed from assumed intermediate values: `TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --stage rows --workers 8`.

Full graph generation reached terminal exit **0**, with **2,450/2,450 shards** and all construction audits passing. The last shard completed at **1,924.8 s** of worker execution. Started the separate full persisted-artifact audit: `TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --stage graphs --workers 16`. Its sixteen reload workers use the same concurrency already exercised by graph generation; no training is involved. The corrected row audit is still running its final large source chunk.

## Completed full verification

The corrected row verifier reached terminal exit **0** in **654.38 s**. It reconciled all **1,910,794** parent entries and **1,251,813** selected records; no primary outcome or verified-membership difference exists. Frozen V1 support reproduced exactly: **50** zero-support constants, **2,584** with 1–9 occurrences, **610** with 10–99, and **274** with at least 100. Family and historical-action counts also match the decision record, including all **854,411** core training rows with no further sampling. Reports: `reports/identity_dataset_statistics.json` and the identical generation-local `row_verification.json`.

The full graph verifier reached terminal exit **0** in **253.18 s**. All **2,450** stored shards, **2,503,626** graphs, and all fourteen split/representation views passed checksum, reload, source-row/label alignment, feature/index range, unique-storage, exact row-group coverage, and ordered-view checks. Stored totals: **1,481,507,434 nodes**, **2,173,795,548 edges**, **14,574,061,425 compressed bytes (13.57 GiB)**. Full generation took **1,925.77 s**, after the completed resource pilot. Reports: `reports/identity_graph_verification.json` and the identical processed-generation `verification.json`.

Both verification reports bind the dataset manifest and executed verifier; the graph report also binds the generation manifest and graph-code fingerprints. Confirmed those hashes against the current files before rendering `reports/identity_generation_summary.md` from the verified JSON. The summary includes per-family/split/action counts, historical base preservation, all primary transitions, secondary label balance/unknown coverage, vocabulary support, storage, and limitations. No old model result is relabeled as a corrected experiment.

No implementation or dataset-generation blocker remains. Model training, corrected prediction experiments, uncertainty estimates, and empirical manuscript replacement were not authorized and were not started. The original repository remained read-only. Finite tests and full artifact consistency checks do not claim global Wikidata validity, complete historical Wikibase equivalence, or universal validator correctness.

Final repository checks passed: `git diff --check`; compilation of all **31 changed/new Python files**; local links in the completion report and technical guide/index; byte equality of each report with its generation-local copy; current verifier fingerprints in both completed audit reports; and presence of exactly five identity configurations with no model checkpoints. The technical index links the completion report. All generation and verification processes were observed at successful terminal exit before completion was declared.


## Validator-v4 and identity-v2 correction (16 September 2026)

The author approved the audit recommendations and requested regenerated artifacts,
full-population verification against the decision record, and executable tests.
Ranks, qualifiers, statement multiplicity, and snak-kind reconstruction remain
outside the paper's scope. This section follows the completed v1 execution above;
v1 measurements remain historical evidence, not the corrected generation.

The implementation corrects strict subclass reachability, concrete datatype guards,
constraint-scope parsing, property-entity exemptions, record-wide blank-node identity,
Candidate-C slot ordering, paired candidate generation, actual runtime registry
binding, prediction split metadata, and reranker row ordering. Semantic contracts
now identify validator v4, identity representation v2, neural action encoding v2,
and candidate action space v2. The output grounding version remains 1.

The new generation is `bounded_identity_v2_minocc100`. Its stages rebuild semantic
sources, intern lossless terms, verify historical primaries over every parent row,
refit the existing V1 output policy on corrected verified parent-training rows,
recompute labels, materialize the cohorts, and rebuild both graph representations.
The frozen threshold-100 input vocabulary and parent split assignments are retained.
The bootstrap interner is checksum-validated before primary verification, and the
vocabulary fit must use the same bootstrap contract.

The initial source rebuild failed because the local conflictWith training archive
was zero bytes. Its authenticated reference copy was intact. The local copy was
restored to 3,219,892,361 bytes and SHA-256
`56918ceae029d4727709fd6a0817f14cf87d8fe377978129403cc4cb4b725a9e`.
The investigation found no confirmed writer in collected tests or audit scripts;
no cause is asserted. The builder now checks the size and checksum of every raw
input before processing and caches each completed source chunk with its input and
parser fingerprints. The failed log is preserved as
`semantic_fixes_2026-09-16/sources.log`; the restarted run uses `sources_retry.log`.
The reference repository was not modified.

The acceptance tests independently reconstruct historical primary states and
verify checkability, violated-to-satisfied transition, complete/applicable edits,
legal output slots, exact historical grounding, stored labels and core membership.
They scan every core train/val/test row when `IDENTITY_ACCEPTANCE_DATASET` is set;
an explicitly missing dataset fails rather than silently skipping. Small adversarial
fixtures run in the ordinary suite. The broader verified held-out cohorts deliberately
include unexpressible historical edits and are not subject to the core's 100%
expressibility condition. Population results are appended after the completed run.


The restarted source stage completed all **27 chunks / 1,910,794 parent rows**
in **217.91 s**. It reparsed **17,800** blank-bearing records and changed **17,747**
serialized records. The completed interner has **8,161,872** semantic terms, with
unchanged **98,873** input features. Primary-only verification then completed all
parent rows in **456.47 s**: **1,323,361** violated-to-satisfied historical fixes,
including **925,892** training rows. These outcomes were computed before fitting
the corrected output vocabulary.

A version-migration review caught two remaining v1-only readers before the graph
build: artifact discovery ignored ordered manifests for v2, and the persisted
verifier asserted graph representation version 1. Discovery now honors ordered
shards for supported versions 1/2 and rejects unsupported declared versions;
the verifier uses the current representation constant. Tests cover broader views
that reuse core/unexpressible shards, their exact ordering, and malformed versions.
The ordinary repository suite passed **305 tests**, with **7 skips** (3 full-data
opt-ins, 3 CUDA-only checks, 1 sandbox multiprocessing check), in **11.79 s**.
The final builder-input tests separately passed **9 tests** after the Arrow worker
thread setting was fixed at one per labeling/primary worker. Population tests,
row reconciliation, and persisted graph checks are recorded below when complete.


Corrected V1 fitting completed on **925,892 verified training rows**. It retains
**3,040 entity/value constants** and **479 predicate constants**, yielding full
head domains of **3,045 / 483** classes. The sole added concrete constant relative
to v1 is `wd:Q8837`; no constant was removed. This is a training-only refit under
the existing policy, not a held-out vocabulary expansion. Final cohort counts
must therefore include the refit's expressibility effects, rather than simply
copy the earlier fixed-V1 counterfactual.

The 40-row correctness pilot (four raw rows per family) completed in **12.26 s**.
All **40 raw traces**, both graph representations, batch round trips, complete
historical-grounding checks where expressible, final metric evaluation, and
prediction persistence/replay passed. These raw diagnostic rows include non-fixes
and unknowns; the pilot checks pipeline consistency, not that arbitrary parent
history is a verified repair. Replay inputs are synthetic historical/no-op edits,
not trained model outputs. Evidence: `semantic_fixes_2026-09-16/correctness_pilot.json`
and its matching log. Full population acceptance remains separately required.


The full label stage completed all **1,910,794** parent rows in **1,226.67 s**.
Materialization then reached terminal exit **0**, writing core train/validation/test
cohorts of **854,576 / 183,149 / 183,214** rows (**1,220,939 total**) and broader
verified validation/test cohorts of **198,712 / 198,757** rows. Their separate
unexpressible strata contain **15,563 / 15,543** rows. The selected unique population
is **1,252,045** rows. All runtime registry/hierarchy input installation checks passed.
The full row reconciliation, full-population acceptance tests, resource pilot, and
graph generation were launched against the finalized manifest; completed results
are recorded below.


The uniform **1,024-row** resource pilot completed at terminal exit **0** in
**54.49 s**, sampling the final selected population with seed
20260916. All ten families were represented; every sampled primary independently
recomputed as violated-to-satisfied. Both graph representations, PyG batch
round trips, shared final evaluation, prediction persistence and replay passed.
Peak RSS was **4,396,996 KiB**. The replay remains synthetic; no
model predictions or optimizer updates were produced. Evidence:
`semantic_fixes_2026-09-16/resource_pilot.json` and `resource_pilot.log`.


The opt-in full-population acceptance suite reached terminal exit **0**:
**20 passed in 228.81 s**, including all three production core splits and the
17 fixture/model-domain checks. All **1,220,939 / 1,220,939** core instances
(**100%**, zero failures) passed each of the eleven conditions. Per split:
**854,576 train, 183,149 validation, 183,214 test**. Checks independently recomputed
primary pre/post outcomes, full applicability, complete historical operations,
six-slot legality and exact grounding, then reconciled cached labels/membership.
Actual production vocabulary loading and GIN/GIN-pressure head capacity checks
passed against the same frozen domain. This establishes representability, not
learned prediction accuracy or learned candidate recall. The generation-local
and `reports/identity_acceptance_tests.json` copies agree byte-for-byte.
Evidence: `semantic_fixes_2026-09-16/acceptance.log`.


The full row verifier completed at terminal exit **0** in **578.19 s**.
All **1,910,794** parent ledger entries and **1,252,045**
selected source records reconcile with their artifacts, split assignments, exact
historical targets and complete primary/secondary label vectors. Source fields
remain lossless. The report confirms **282** changed primary transitions,
**240** changed verified memberships, and **3** changed complete-edit
expressibility decisions relative to the prior audit. Corrected V1 support has
**50** zero-support constants, **2,585** with 1–9 target occurrences, **610** with
10–99, and **274** with at least 100. Current and generation-local row verification
reports are byte-identical. Evidence: `identity_dataset_statistics.json` and
`semantic_fixes_2026-09-16/rows.log`.


The full stored-secondary-label comparison completed at terminal exit **0** in
**696.98 s**. It authenticated both generations and decoded constraint IDs from
their separate interners, then joined all training-core and verified held-out
rows after merging core/unexpressible strata. The three diagnostic control tests
had already passed, including changed integer IDs, stratum movement, definition
changes, and rejection of unsorted source streams. No production code or dataset
was modified by this study.

Across **1,251,809 common selected rows**, it matched **63,383,019 secondary
checks per state**. **3,886 rows** have changed secondary labels: **2,716 train,
588 validation, and 582 test**. There are **3,887 pre-edit** and **3,883 post-edit**
label changes, confined to type and value-type constraints. Type contributes
three changes in each state; value-type contributes 3,884 pre and 3,880 post.
Pre/post transitions are satisfied-to-violated **3,779 / 3,777**,
satisfied-to-unknown **35 / 33**, and unknown-to-violated **73 / 73**.
No common row changes its selected secondary definition set. The cohorts
separately add **236** rows and remove **4**; two common held-out rows become
expressible and remain matched rather than being counted as additions.

This extends the primary-outcome audit: **0.3179% of retained training rows**
have changed auxiliary supervision, while changed checks are **0.00613%** of
the common secondary-check population. It does not measure trained-model
performance or attribute individual changes to a specific fix. Evidence:
[secondary-label impact](semantic_fixes_2026-09-16/secondary_label_impact.json),
`semantic_fixes_2026-09-16/secondary_label_comparison.log`, and
`semantic_fixes_2026-09-16/compare_secondary_labels.py`.


Full graph generation reached terminal exit **0** after **2054.49 s**.
All **2,450** shards passed construction checks and contain
**2,504,090** physically stored graphs across
passive and factorized representations, using **14,576,440,358 compressed bytes**.
The broader views reuse the core and unexpressible shards in declared order.
The separate full persisted reload audit was launched with 16 workers; configuration
generation and actual configured-model smoke checks began in parallel.


The canonical configuration generator completed at terminal exit **0** and
created exactly **five v2 configs**. Every config matches the final identity
contract, uses **3,045 entity** and **483 predicate** output classes, and uses
the complete core validation split. Candidate caps remain **80**, and reranker
prediction excludes injected gold. Hash comparison confirms all five v1 config
files remain unchanged. Evidence:
[configuration checks](semantic_fixes_2026-09-16/config_generation.json) and
`semantic_fixes_2026-09-16/config_generation.log`.

The actual configured-model CPU integration smoke completed at terminal exit
**0** in **12.49 s**, using fresh random weights and real final graph shards.
The first two training graphs pass single/batch forward parity, complete output
mask checks and ordinary post-gold versus target-free edit-logit parity.
Candidate-C and Candidate-SR pass packed/independent scoring parity, and the
ordered post-gold projection distinguishes action swaps. The first actual
`val_unexpressible` graph, source index **818**, contains a **-1** target slot.
Every inference backbone returns identical legal logits with those targets
present or removed; Candidate-SR's graph-encoding path also returns identical
embeddings in both cases.

Measured instantiated parameters are **27,336,412** for Direct--Passive,
**48,587,863** each for Direct--Factor and Candidate--DP, **89,093,464** for
Candidate--C, and **41,291,886** for Candidate--SR. Candidate--DP shares the
checked Direct--Factor architecture; its objective is covered separately by
unit tests. Candidate--SR's total excludes its separate proposal model. These
counts do not establish parameter matching or predictive quality. No optimizer
steps, parameter updates, checkpoint loading or checkpoint writes occurred.
Evidence: [model smoke report](semantic_fixes_2026-09-16/model_config_smoke.md)
and its linked JSON with graph, config and implementation fingerprints.


The full persisted graph verifier reached terminal exit **0** in **222.53 s**.
All **2,450** shards, **2,504,090** stored graphs and **14** ordered views passed
checksum/reload, exact source/target/label alignment, feature/index range, unique
storage and ordered row-group coverage checks. Physical totals are
**1,481,722,947 nodes**, **2,174,153,002 edges**, and **14,576,440,358 compressed
bytes (13.575 GiB)**. Current and generation-local graph reports are byte-identical.

The generation summary was rendered from the passed row, graph and acceptance
reports after reconciling all cohort counts and artifact identities. Section 14
of `bounded_validator_identity_and_dataset_decisions.md` now records the approved
implementation amendment, all eleven **100%** acceptance conditions, vocabulary
and secondary-label changes, executable tests, artifact hashes, and actual-model
smoke results. `symbolic_validator_semantics_changes.md` describes all implemented
semantic and pipeline corrections and their measured exposure. No corrected
empirical model result or optimizer run is claimed.


Final repository checks passed: `git diff --check`, compilation of all **45**
changed/new Python files, and local-link checks across **31** changed/new Markdown
files. The row, graph, and acceptance report copies match their generation-local
files byte-for-byte. Dataset/graph manifest hashes, every pinned labeling source
hash, and the acceptance-code hash still match current files; all integration
reports say passed. No temporary graph files remain, no dataset files are staged
or changed in tracked Git paths, and no model training/checkpoint writes occurred.
All generation, verification, and smoke processes were observed at successful
terminal exit before completion was declared.

## CUDA and paper-suite readiness follow-up — 2026-09-17

The subsequent user request authorized readiness fixes and CUDA integration
checks. The scheduler, diagnostics and final gates now target the completed
identity-v2 population, require full core validation, and cover both core and
broader verified test. This follow-up also fixes identity-aware candidate
membership, semantic fidelity reconciliation, and Delete-Focus references in
the deletion audit; it does not alter the completed dataset or validators.

All five learned systems completed one isolated training epoch on the A30,
saved/reloaded checkpoints, and evaluated both sampled cohorts. Four baselines
and all required sidecar types also ran. The full-data preflight passed and the
regression suite ran with GPU/device and multiprocessing access. Detailed scope,
counts, commands, artifact bindings and limits are in the
[readiness report](training_readiness_2026-09-17.md). These optimizer runs belong
to the separate integration sample. Full corrected training had yet to begin
at the time of this readiness check.
