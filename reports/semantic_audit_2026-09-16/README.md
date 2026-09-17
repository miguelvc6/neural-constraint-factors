# Symbolic semantics and pipeline audit — 16 September 2026

**Historical audit of commit `59144be`.** The approved fixes described below have now been implemented. See [all semantic and pipeline changes](../symbolic_validator_semantics_changes.md), the [current generation summary](../identity_generation_summary.md), and the [decision-record acceptance study](../bounded_validator_identity_and_dataset_decisions.md#14-approved-implementation-amendment-and-exhaustive-acceptance-study) for the corrected generation. The findings and counterfactual counts below preserve the pre-fix evidence. Ranks, statement qualifiers, multiplicity, and snak-kind reconstruction were explicitly excluded from this task by the author.

**The pipeline does not yet satisfy the claim “Wikidata constraint semantics, restricted only to the local graph.”** The audit found reproducible checker differences, an identity error during dataset construction, training/inference restrictions, and evaluation provenance defects. Table 1 also describes an older contract and substantially disagrees with six of the ten implemented family rules.

Audited repository commit: `59144beac342ec41e1729087e9552b5aa3968967`. The deployed registry matches its recorded SHA-256, `f263b5a33d9d49af971692e2d180bfd7b89d678625f0547682cee035af81ae4b`. Only diagnostic scripts, fixtures, and reports were created. Production code, datasets, configurations, checkpoints, and manuscript were not changed; no model training was run.

## Findings requiring attention

| Finding | Evidence and effect | Scope |
| --- | --- | --- |
| **D1. One source blank node becomes different semantic values across fields.** | `semantic_identity.py:256,274-276` scopes roles and edits to the source record, but `:300` scopes description values separately. An identical raw blank label in the focal statement, historical deletion, and attached subject description is split. Deleting the focal value leaves an invented alias. Correcting identity alone changes 280 primary transitions and removes four falsely eligible core records. | Actual dataset-construction error; propagates to graph topology, supervision, candidate evidence and evaluation. See the dataset analysis below. |
| **S1. Subclass membership accepts a zero-edge path.** | A class equal to an allowed class passes without a P279 edge (`constraint_checkers.py:401`). Wikidata requires an actual first relation edge: subclass is P279+, instance is P31/P279*. Both inspected 2018 and 2026 implementations agree on this point. | Shared checker, so labels, losses and metrics inherit the discrepancy. The full parent scan found three primary exposures; replay changed two outcomes but zero verified/core memberships. Secondary and future-prediction impact was not exhaustively measured. |
| **S2. Known non-entity targets become unknown instead of a definite violation.** | Inverse, symmetric, value-requires-statement and value-type lack the reference checker's concrete datatype guard. Missing facts about an item justify unknown; a known literal failing an entity-valued requirement does not need an external lookup. | Four reproductions. No such historical focal targets found in these families during the parent scan; secondary occurrences and model outputs remain a separate exposure. |
| **T1. Candidate-C erases action and slot position.** | Mean pooling of six slot embeddings (`models.py:835,879`) gives identical scores to ADD(A,p,B), ADD(B,p,A), and DELETE(A,p,B), although the reproduced symbolic outcomes differ. | Active chooser architecture; correct symbolic losses cannot teach distinctions erased by its representation. Candidate-SR's concatenating scorer does not have this particular defect. |
| **T2. Candidate inference cannot propose paired edits.** | The candidate builder emits only addition-only or deletion-only edits. Paired historical actions enter training through gold injection, which correctly disappears at inference. | Candidate-C/DP/SR cannot exactly reproduce any paired historical action. The core contains 44,250 paired rows, including 6,674 test rows. This does not imply that no alternative single-operation repair can satisfy a constraint. |
| **E1. The runtime registry is not checked against the dataset contract.** | Replacing P2306 in a fixture's registry changes identical predictions from primary-fix rate 1/1 to 0/1. Training/evaluation/replay accept it, and the output manifest still claims the original registry hash. | Proven integrity gap across candidate objectives and final evaluation. The actual current registry matches its contract; this is not evidence of existing registry drift. |
| **E2. Non-test prediction artifacts are labeled `test`.** | Evaluator and reranker persistence omit the requested split. Validation metrics use validation rows, but the manifest says test; correctly split-tagged replay fails. | Supported non-test evaluation paths. Dataset/row identity checks still prevent the demonstrated issue from being described as test-row substitution. |
| **T3. Multiworker reranker output can be assigned to the wrong rows.** | Two-worker, batch-size-two streaming emits 0,2,1,3,4,6,5,7; persistence attaches predictions to 0,1,2,3,4,5,6,7. | Conditional bug. The generated G0 default uses zero workers and avoids it. |

Two additional parser compatibility defects have **zero exposure among the current supported definitions**: mixed main-value/qualifier P4680 scopes wrongly invalidate a main-value check, and P2303 property-entity exceptions invalidate the entire definition. The parser also accepts the P5314 main-value item as a P4680 identifier. The registry has no P4680 parameters among the ten supported families (1,456 unsupported-family definitions do have them), and no P-valued P2303 among all 23,989 definitions. These findings and reference links are in [the checker audit](constraint_findings.md) and [registry inventory](registry_exposure_scan.json).

## Dataset impact and evidence

The identity issue is demonstrated directly from the exported raw TSV as well as the imported semantic records. For example, `constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz:101` repeats the same blank label in the focal P814 value, deletion, and subject-description value. The parser produces two canonical identities. The diagnostic changes only their scope to the same source record; it does not infer unknown-value/no-value semantics, invent metadata, or merge blank nodes across records.

The completed full scan covers **all 1,910,794 parent rows**. Of 17,800 rows containing blank nodes, **820 have the same source label split across identities**: 797 involve roles/edits and descriptions, and 23 involve descriptions only. The latter require separate source-producer verification before assuming shared identity and have no primary outcome changes in this counterfactual. All 820 historical primary checks were replayed, and every original outcome matched the production ledger. Consistent record-wide identity changes **280 primary transitions**, all among the role/edit cases:

| Family | Current pre→post | Consistent identity pre→post | Records |
| --- | --- | --- | ---: |
| oneOf | violated→violated | violated→satisfied | 13 |
| single | violated→violated | violated→satisfied | 223 |
| single | violated→violated | satisfied→satisfied | 40 |
| single | violated→satisfied | satisfied→satisfied | 4 |

The four formerly verified records contain a primary violation manufactured by the identity split. They are present in the generated core files: **one training, two validation, and one test record**. Holding V1 and every other validator rule fixed, correction admits **234 additional core records** and removes those four: net **+230**, distributed +164 train, +34 validation and +32 test. Verified membership gains 236 and loses four, net +232. These are isolated diagnostic counterfactuals, not a finalized regenerated cohort or the result of refitting V1. Full secondary-label effects were not recomputed. See [dataset findings](dataset_findings.md), the [full scan and replay](training_dataset_blank_full_scan.json), and the [initial focused/raw-source demonstration](training_dataset_blank_audit.json).

The independent [full parent exposure scan](dataset_exposure_scan.json) read **1,910,794 records**, covering all ten families. Its three class-self primary exposures were replayed with the production encoder implementation, frozen feature/V1 mappings, registry, hierarchy and evaluator, using a small lossless interner and substituting only a strict first-edge subclass branch in memory. Current outcomes match the persisted ledger. One validation record changes unknown→satisfied to unknown→violated; one training record changes unknown→unknown to violated→unknown; the third remains satisfied→satisfied because another valid path exists. None was or becomes a verified historical fix. See [the three-record replay](constraint_corpus_replay.json).

These checks distinguish agreement with the earlier imported audit from correctness of its assumptions. Reproducing the earlier labels exactly cannot detect an identity or semantic mistake shared by the earlier audit and the production pipeline.

## Comparison with paper Table 1

The complete [family-by-family comparison](table1_comparison.md) refers to `latex_paper/main.tex:183-575`, including the definitions preceding Table 1. Thirteen independent separating examples reproduce the disagreements.

| Topic | Table 1 and its definitions | Current code |
| --- | --- | --- |
| Inverse parameter | P1696, defaulting to the constrained property | Exactly one explicit P2306 |
| Type relation | P2309 treated as a relation set, with a default | Exactly one instance/subclass/either enum selector |
| Typing graph | Direct typing only; transitive background explicitly excluded | Local edges plus fixed 1 July 2018 hierarchy and transitive traversal |
| Missing typing | Nonempty typing needed to be checkable | Complete represented absence can establish violation |
| Inverse, symmetric, value-requires, value-type | Original focal statement/value | Every current value of the focus subject's constrained property |
| Distinct-values | Original statement and recorded witness | All current constrained values against all represented owners; witness deletion is respected |
| Checkability | Blanket prerequisites, including observed predicate closure | Three-valued evaluation using decisive evidence and represented-map completeness |
| Metadata and secondary checks | Incomplete specification | Definition validity, exceptions before vacuity, unsupported metadata, and aggregation over selected secondary definitions |

Conflicts-with, item-requires, one-of and single-value retain their basic formulas for clean, supported, non-exempt definitions, but the shared parameter/evidence omissions still matter. Distinct, inverse, symmetric, value-requires, subject-type and value-type have substantial anchor or typing differences. The printed distinct formula additionally fails to require that its recorded witness still exists after editing.

Several implemented differences are explicit decisions in the [agreed contract](../bounded_validator_identity_and_dataset_decisions.md), including whole-subject primary scope and fixed hierarchy evidence. The manuscript should be updated to the chosen corrected contract; restoring the old table's algorithm would introduce another semantic change. The hierarchy must be described as additional frozen symbolic evidence, rather than claiming validation uses only edges present in each neural input graph.

## Limits of the equivalence claim

Even after the concrete defects are fixed, locality is not the only abstraction. Single-value counts distinct triple values, whereas Wikidata counts statement snaks; two distinct statements with the same main value are a counterexample. Ranks, qualifiers, separator grouping and special snak kinds are absent or unsupported. Whole-subject primary aggregation also changes the unit of reporting from Wikidata's individual statement context. These are acknowledged design limits, but they prevent an unqualified claim of identical Wikidata semantics restricted only by graph size. They must be supported, conservatively excluded where detectable, or explicitly stated as part of the benchmark contract.

## Validation record and next steps

- **206 existing tests passed; three CUDA-only tests skipped**, with dependency deprecation warnings. [Full test log](full_pytest.log).
- **14,000 independently specified ordinary-value graph comparisons** cover all ten families and all typing selectors. The 139 mismatches are explained by subclass reflexivity. Additional focused counterexamples cover the parser/datatype/projection differences. Reference PHP was inspected, not executed. [Checker diagnostics](constraint_diagnostics.json).
- Production-path evaluation reproductions cover eight independently specified edit/outcome/denominator/preservation cases, role-versus-constant equivalence, original-slot persistence, registry substitution and non-test replay. [Evaluation findings](evaluation_findings.md).
- Both chooser scorers reproduce the permutation collision; candidate generation reproduces the training/inference action-space difference; actual multiworker streaming reproduces row ordering. [Training findings](training_findings.md).
- **13/13 Table 1 counterexamples** reproduce their expected disagreements. [Results](evaluation_table1_counterexamples.json).

The confirmed shared behavior includes delete-before-add application, preserved raw partial requests, semantic grounding independent of feature UNK, fixed pre-violated primary denominators, and no credit for unknown as a proven fix. Secondary conditional denominators are the explicit retained research choice. Passing these checks does not certify every unsupported or future input.

Resolve identity and checker discrepancies before treating the generated cohorts as final, then version the affected contracts and regenerate dependent labels, graphs and vocabulary artifacts as required. Enforce runtime provenance and fix split/row persistence before corrected evaluation. Candidate scoring and paired-edit search require an explicit architecture/action-space decision, or clear disclosure if retained. Finally align Table 1 with that resulting contract. This audit reports the changes needed; it does not implement or silently choose them.
