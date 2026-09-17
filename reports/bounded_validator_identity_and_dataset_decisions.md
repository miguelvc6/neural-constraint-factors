# Decision record: bounded symbolic validation and identity-preserving repair data

**Project:** *The Fidelity–Safety Gap in Neural Repair of Wikidata Constraint Violations* — TGDK special-issue manuscript  
**Decision date:** 16 September 2026  
**Status:** Implemented and regenerated under the subsequently approved validator-v4 / identity-v2 amendment; exhaustive core acceptance passed. Corrected model experiments remain pending. See Section 14 for current versions, counts, and test evidence.
**Implementation destination:** `miguelvc6/fidelity-safety-gap-validator-work`  
**Audit and historical-reference repository:** `miguelvc6/fidelity-safety-gap`

## 1. Executive decision

We will study **historical repairs verified under an explicitly bounded symbolic contract**, using a representation that keeps semantic identity separate from neural vocabulary compression. The core dataset will contain historical edits that both resolve a reproduced primary violation and are expressible by the existing six-slot, role-and-constant decoder.

**We will train on all 854,411 eligible training examples.** This is the author's final choice of **Option 1: use the entire verified, no-copy-expressible training pool**. It replaces the earlier proposals to retain approximately 668,779 rows through proportional or family-adjusted sampling. There will be no additional 50% subsample, no family-based downsampling, and no oversampling for this dataset generation.

The Results section will report model evaluations **by constraint type**, alongside aggregate results and their denominators. Per-type reporting exposes heterogeneity; it does not remove the selection effects introduced by the verified/expressible cohort definition.

| Decision area | Adopted position |
|---|---|
| Symbolic contract | Retain `audited_v3_bounded`, including its corrections and declared evidence assumptions. |
| Meaning of validity | Bounded validation, not global Wikidata validity or exact reproduction of every historical checker invocation. |
| Semantic identity | Preserve raw, lossless term identity for facts, edits, constraint parameters, role binding, and structural graph nodes. |
| Neural input vocabulary | Keep the threshold-100 feature vocabulary and a trainable `UNK` embedding. |
| Output architecture | Keep six slots, existing role references, and retained concrete constants. No copy head or retrieval extension. |
| Output vocabulary | Use V1, fitted once on verified parent-training rows; freeze it before held-out evaluation. |
| Additional output-frequency filtering | None. Retain the measured V1 reference sets, including the documented zero-support constants. |
| Core cohort | Verified historical bounded fixes intersected with complete-edit no-copy expressibility under V1. |
| Training | Use all **854,411** core training rows, retaining audited parent split assignments. |
| Core validation/test | **183,114** validation rows and **183,181** test rows. |
| Broader evaluation | Evaluate the same trained models on all verified held-out rows, with expressible and unexpressible strata reported separately. |
| Constraint families | Retain all ten measured families, including bounded-local distinct-values and the requires-statement families. |
| Reporting | Overall, per-type, historical-action, and base-preservation analyses; no outcome-dependent removal of model predictions. |
| Production regeneration | Rebuild identity-sensitive topology, grounding, primary/secondary labels, predictions, and metrics; retrain the neural comparisons, including the passive model. |

The measured core contains **1,220,706 rows** across the three splits. These are audit-derived target counts for the new pipeline to reproduce, not a claim that its production graph artifacts have already been built. [^followup]

## 2. Why this work became necessary

### 2.1 The initial problem was validator correctness

The conversation began with implementation and logical errors in the symbolic validators. The manuscript was explicitly stale: Table 1 and the reported model results were not evidence that the revised validators were correct. The intended task was to verify edits on bounded local graphs, consistently across supervision, candidate objectives, and final evaluation.

The initial diagnostic reported 848,752 passing historical post-edits out of 955,405 rows, with 873,565 checkable outcomes and a 97.16% conditional pass rate. Those numbers motivated investigation, but they were never an acceptance threshold. A high historical agreement rate cannot distinguish a correct validator from a permissive or incorrectly grounded one. This initial figure belongs to the conversation's earlier v2 diagnostic, not the later identity-preserving population.

The audits found problems in several connected layers: parsing constraint parameters, constructing evidence, evaluating edited class-hierarchy paths, identifying the primary constraint, propagating unresolved operations, and computing candidate losses. Subsequent changes addressed those defects, but new edge cases showed that passing previously supplied tests was not sufficient for a blanket correctness claim. [^v3-contract] [^review-e5] [^review-0db]

### 2.2 The decisive later finding was corrupted identity

The dataset-rate audit showed that the model's frequency filter did more than share embeddings: it replaced different raw terms with one ordinary `unknown` integer, which was then used as a semantic entity, a set member, and a graph-node key. That could merge subjects, values, owners, and unrelated role descriptions before validation. [^rate-audit]

The report supplied particularly clear structural evidence:

| Observation from the rate audit | Reported result |
|---|---:|
| Genuine self-loops in the inspected raw symmetric records | 0 / 59,652 |
| Equal processed subject/object IDs in the sampled symmetric records | 27,507 / 29,642 — 92.80% |
| Sampled single-value records whose first and second violation triples became identical after compression | 72,277 / 119,723 — 60.37% |
| Sampled distinct-values records whose first and second violation triples became identical after compression | 55,220 / 228,208 — 24.20% |

For example, two different rare endpoints could turn `(A, p, B)` into `(UNK, p, UNK)`, which is its own reverse. Two different values could become one set element, hiding a cardinality violation. Different owners could become one owner, hiding a uniqueness violation. These are changes to the problem being evaluated, not merely imperfect learned features. [^rate-audit]

This finding also changed the scope of the repair. **A validator sidecar alone is insufficient if the neural graph still merges nodes using pruned IDs.** Both symbolic evidence and structural graph construction need lossless identity. Existing helper tests on hand-built states did not establish that raw records were converted into those states correctly.

### 2.3 Post-edit satisfaction was being confused with repair success

The rate audit also distinguished two quantities:

- Satisfaction among all checkable historical post-states.
- Successful repairs within the fixed population that was violated before editing.

In its still-corrupted symmetric diagnostic, a 99.94% post/checkable rate coexisted with only 600 of 1,796 pre-violated cases becoming satisfied; 1,181 became unknown and 15 remained violated. Those figures are evidence about the old diagnostic's interpretation, not corrected benchmark results. [^rate-audit]

The adopted repair population and metrics therefore use fixed preconditions and retain unknown predicted outcomes in the denominator where applicable.

## 3. How the validator work evolved

This is a trace of the decisions, not an assertion that every version or every production path was independently certified.

| Stage | Evidence or finding | Consequence |
|---|---|---|
| v2 audit, ending at `2d6f212` | Edited `P279` evidence could be ignored; primary positions could refer to different definition vectors; unresolved edits and exceptions were inconsistent; hierarchy parsing and candidate normalization had defects. | Move toward a shared state/parser/evaluator contract, state-aware hierarchy traversal, exact primary identity, and explicit unknown handling. |
| v3 implementation, `e5cd092` | The original core counterexamples passed, but the independent review found partial-slot loss before final metrics, incorrect replay ordering, and overly broad partial-edit relevance. | Preserve raw prediction slots and replay uncertain executions from the pre-state in canonical order. |
| Partial-edit correction, `0db57f5` | The previous 100 audit cases passed; three new cases showed unsafe relevance exclusions for unknown predicates and self-inverse roles. | Combine trigger and support dependencies as a union; treat unknown predicates as wildcards rather than selecting one exclusive role. |
| Role-dependency correction, `018e284` | Corrected trigger/support handling became the pinned audited-v3 profile used by the later data audits. | Retain this profile as the semantic reference, not the separately restored older implementation. |
| Raw/processed rate audit | Large identity collisions explained implausible pre-edit satisfaction and damaged graph structure. | Separate semantic identity, structural nodes, input features, and output grounding. |
| Full coverage audit, `8582c541` | Exact decoder-coverage and verified-fix intersections were measured over the parent population. | Copying offered little extra expressibility; a large verified no-copy cohort was available. |
| Verified-training vocabulary follow-up, `3f256b68` | Fitting output references only on verified training rows removed 219 held-out verified examples, but no training examples. | Adopt V1; retain its long tail rather than add another frequency filter. |
| Final author decision | Choose all eligible training rows and show evaluations by constraint type. | Use 854,411 training rows without further sampling; retain family-specific analysis in Results. |

The independent reviews documented finite regression tests and small exhaustive reference comparisons. Those establish tested behavior and counterexamples, not a theorem of complete correctness or a production error rate. Later Codex test reports are execution records from the project environment, not additional experiments rerun for this decision document. [^review-e5] [^review-0db] [^followup-log]

## 4. The bounded symbolic contract we are retaining

### 4.1 Scope and evidence boundary

The authoritative profile is **`audited_v3_bounded` at the pinned corrected code**, evaluated on lossless semantic records. It combines the supplied local facts and explicit violation witness with the existing fixed-cutoff hierarchy evidence where typing requires it.

“Bounded” does not mean that no external artifact exists: the fixed hierarchy is declared symbolic background. It is not an inference-time query to current Wikidata, and it is not automatically part of the neural input.

The audited population assumes the represented entity fact maps are complete within the declared local projection. This is a **bounded closed-world assumption**, not a claim that all corresponding Wikidata information is known. Preserve and document that exact policy when reproducing the audit. Knowing a term's identity does not itself mean that its outgoing facts are available or that it is a represented subject. Any later change to the completeness policy requires a separately identified generation and renewed cohort accounting. [^coverage] [^v3-contract]

### 4.2 Outcomes and anchors

Validators return `satisfied`, `violated`, or `unknown`. Checkable means one of the first two; unknown is neither a positive result nor a known violation.

We retain the current broader primary binding: where the implementation evaluates the focus subject and all its represented values for the constrained property, that remains the task. We are **not switching to a focal-statement-only successor/lineage policy** in this implementation. Single-value remains a subject-level cardinality check. Secondary definitions retain their existing bounded occurrence aggregation and definition-selection policy. [^v3-contract]

This is an explicit task choice. The rate audit correctly showed that whole-subject/property checking and statement-context checking differ. We chose to report the former as a bounded contract rather than simultaneously redesign primary lineage and the dataset. An edit that repairs one focal statement but leaves the broader primary check violated will not enter the verified core.

A definitely removed non-exempt trigger may produce vacuous satisfaction according to the existing family rule. That remains a legal bounded repair, but is separately analyzed for base removal. Exemption and definition-validity checks precede vacuity; deleting an exempt anchor does not turn it into a satisfied checked anchor. The existing secondary no-anchor policy remains unchanged. [^v3-contract]

### 4.3 Corrections that must survive the new pipeline

The new identity bridge must preserve the following corrected behavior, not replace it with simplified legacy logic:

1. **Parameters and primary identity.** Use `P2306` for required/conflicting/inverse properties; interpret `P2309` as the instance/subclass/either selector; retain value restrictions and exemptions. Resolve the primary by exact constraint ID within the actual evaluated vector, checking any supplied position.
2. **Edited hierarchy.** Combine immutable background edges with local `P279` edges and deletion tombstones. Delete/reinsert restores an edge, alternate paths remain usable, and a negative reachability result requires complete relevant ancestry. Cache identities distinguish parser correctness from source-revision identity.
3. **Ordered operations.** Apply deletion before addition. Replay possible successes/failures from the pre-state with the same order; do not apply an unresolved deletion after a later successful addition.
4. **Partial and unresolved edits.** Preserve the original six slots through symbolic evaluation and replay. Propagate uncertainty only to potentially affected checks, considering the union of trigger and support roles, wildcard predicates, and predicate-role aliases such as self-inverse properties.
5. **Exempt competitors.** An exemption removes an anchor from checking, not its statements from evidence when checking another non-exempt distinct-values anchor.

These are requirements inherited from the audited-v3 contract and its regression history. [^v3-contract] [^review-e5] [^review-0db]

### 4.4 What we are not claiming or expanding

Distinct-values remains **bounded-local uniqueness**. Absence of a second represented owner is not a global Wikidata uniqueness certificate. We retain this family and label its scope explicitly rather than building a complete historical value index or excluding it from the current bounded experiment.

Typing retains the fixed **1 July 2018** hierarchy artifact. It is not exact reconstruction at each correction's timestamp. Unsupported separator-dependent definitions, special snaks, or missing metadata continue to receive the existing conservative treatment. We will not infer snak semantics from blank-node spelling, silently drop mandatory values, or fabricate ranks, qualifiers, or statement multiplicity. Source-definition discrepancies and missing historical dimensions remain limitations of the evidence. [^rate-audit] [^v3-contract]

## 5. Identity and neural representation decisions

### 5.1 Three separate identity domains

The production representation will separate:

| Domain | Purpose | May different raw entities share it? |
|---|---|---|
| Semantic identity | Equality, facts, owners, edits, role binding, constraint parameters, hierarchy queries | No, except genuinely equivalent normalized terms. |
| Graph-local structural index | Identifies a particular term node or predicate occurrence within one input graph | Different semantic term nodes remain distinct. |
| Neural feature ID | Looks up a learned categorical embedding | Yes; rare or unseen terms may share `UNK`. |

For example, semantic entities `A` and `B` may occupy different graph nodes while both have `feature_id = UNK`. The model can learn one fallback vector without changing the truth of `A != B`.

Semantic identifiers are ordinary data, not indices into a per-entity trainable embedding table. A compact intern table or canonical strings can implement this distinction; the exact storage format is an engineering choice still to be specified. The audit's reversible integer adapter is evidence that lossless evaluation is feasible, not a requirement to put arbitrary-size integers into neural tensors. [^identity-code]

### 5.2 Preserve the threshold-100 input vocabulary

Retain the measured threshold-100 input encoder and trainable `UNK` feature. Do not recompute the input threshold after verified-fix filtering. The measured input table has 98,873 entries; restoring semantic identity does not require a dedicated learned embedding for every raw term. [^coverage]

Training occurrences mapped to the fallback feature still train that embedding. `UNK` must remain distinct from padding, the absent-operation sentinel, a partially specified prediction, and Wikibase unknown/no-value snaks.

Reducing the threshold to 50 was considered, but would not repair collisions among terms still mapped to `UNK`. It was not measured because the earlier run did not retain the necessary exact frequency counts. It is not selected and is not a prerequisite for this generation.

### 5.3 Rebuild topology, not just labels

Construct structural nodes from semantic identities. True aliases across roles merge; unrelated rare terms do not. Preserve the predicate-occurrence design and use raw identities to associate local descriptions with their owners.

The old pruned Parquet and graph files are not authoritative semantic states or graph topology. Their retained feature mapping and independently established lineage may be reused, but the input structure must be regenerated from the lossless records. Historical model checkpoints trained on collapsed topology are not valid corrected baselines merely because they lacked validator-derived auxiliary labels. [^rate-audit]

## 6. Decoder and vocabulary decisions

### 6.1 Keep the no-copy six-slot action language

An edit contains at most one addition and one deletion, each with subject, predicate, and object slots. Output choices use existing role references and retained concrete constants, plus the absent-operation representation. No node-copy head, generative literal mechanism, or retrieval subsystem is added.

Roles resolve through the record's **raw pre-edit bindings**. For example, `ADD(object, predicate, subject)` can reverse a focus statement between two unseen entities without either entity having its own output constant. Role/constant encodings that resolve to the same semantic operation must agree under grounding and fidelity evaluation.

An unavailable concrete target is not made representable by emitting `UNK`. The model's input fallback is not an executable entity reference. Retain the raw predicted slots and grounding status; do not discard a partial operation before symbolic evaluation or falsely count an ungrounded output as an exact historical match.

### 6.2 What the two coverage measurements established

Let `A(V)` mean that the **complete historical edit** can be expressed by roles and legal constants under vocabulary `V`. Let `B(V)` additionally allow hypothetical copying of terms supplied in the pre-edit neural input. Copy availability excludes gold-only terms and hierarchy-only evidence not supplied to the neural model.

The original clean parent-training profile, subsequently called V0, produced:

| Parent-population measure under audited v3 | No copying | Hypothetical factorized-input copying |
|---|---:|---:|
| Expressible historical edits | 1,710,505 | 1,719,936 |
| Expressible verified historical fixes | 1,220,925 | 1,226,075 |
| Coverage among verified fixes | 92.276% | Approximately 92.66% |

The additional verified gain was **5,150 edits**, approximately **0.389 percentage points** of the verified population. Passive-input copying covered only 57 fewer verified fixes than factorized-input copying. Most unexpressible verified targets remained unavailable even with copying. [^coverage]

This evidence, combined with the author's preference to avoid architectural complication, supports the no-copy choice. It measures **expressibility**, not prediction accuracy, candidate recall, or an upper bound on the effect a different architecture could have on learning. These copying figures belong to V0; they are not relabeled as a newly measured V1 copy experiment.

### 6.3 Adopt V1 and freeze it

V0 fitted output references on compatible parent-training rows. **V1 fits them once on verified parent-training rows**, while preserving the threshold-100 input encoder. Validation and test targets do not expand the output constants or masks. We do not refit repeatedly after filtering on complete-edit expressibility.

The follow-up found:

| Core cohort | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| V0: `F ∩ A(V0)` | 854,411 | 183,221 | 183,293 | 1,220,925 |
| **V1: `F ∩ A(V1)`** | **854,411** | **183,114** | **183,181** | **1,220,706** |
| Difference | 0 | −107 | −112 | −219 |

V1 is an exact subset of V0's reference sets in the audit. The loss is **0.0166 percentage points of all verified fixes**, with no loss of training rows. This favors the cleaner verified-training provenance without materially shrinking the intended core. [^followup]

### 6.4 Do not impose another output-support cutoff

V1 contains **3,518 concrete classes: 3,039 entity/value terms and 479 predicates**, separate from role and absent-operation tokens. In the complete core training pool, their positive historical target-support counts are:

| Support per concrete class | Number of classes |
|---|---:|
| 0 | 50 |
| 1–9 | 2,584 |
| 10–99 | 610 |
| At least 100 | 274 |

Many classes are rare, but most evaluated components do not come from that tail. Within the expressible test set, approximately **76.73% of populated components are role references**. Among 132,558 concrete target components, 1,113 use classes with 1–9 training occurrences, one uses a zero-support class, and 127,254 use classes with at least 100 occurrences. [^followup] [^support]

We retain V1 as measured, including the 50 documented zero-support constants. Their presence in V1 reflects targets in verified training edits whose complete actions can become unexpressible because of another component; vocabulary membership does not guarantee positive supervision after whole-edit filtering. Do not claim these outputs are positively supervised.

No additional minimum-support threshold or per-slot pruning redesign is adopted. Removing rare outputs would disproportionately reduce uncommon additions and replacements. Using the entire 854,411-row training pool also avoids losing singleton supervision through a subsequent sampling step.

## 7. Cohort definition and final training decision

### 7.1 Define verified bounded repairs independently of the decoder

For source record `i`, reconstruct `G_pre(i)` from lossless local evidence and apply its complete historical edit `Δ_H(i)` to obtain `G_hist(i)`. Under the frozen bounded validator `V_B` and primary definition `c*(i)`:

```text
E = {i : V_B(G_pre(i), c*(i)) = violated}

F = {i ∈ E : V_B(G_hist(i), c*(i)) = satisfied}

D_core = F ∩ A(V1)
```

Both conditions defining `F` imply checkability. Verification is computed even when the decoder cannot express the historical edit; decoder coverage must not alter the symbolic outcome.

The full identity-safe audit reported 1,910,794 parent records, all supported by its source edit language, and the following fixed pre-violated transitions:

| Transition from a pre-violated primary | Count | Share of `E` |
|---|---:|---:|
| Violated → satisfied (`F`) | 1,323,129 | 86.38% |
| Violated → violated | 115,233 | 7.52% |
| Violated → unknown | 93,412 | 6.10% |
| **Total pre-violated (`E`)** | **1,531,774** | **100%** |

All audited-v3 verified historical fixes were reported fully applicable under the bounded edit contract. This does not imply that arbitrary future predictions are fully applicable. The restored older comparator had different semantics and must not be substituted for the audited-v3 profile. [^coverage]

### 7.2 Selection is a task definition, not proof that all excluded rows are wrong

The core deliberately restricts historical supervision to edits that are bounded-verified and expressible. Excluded rows may reflect missing evidence, unsupported metadata, broader primary scope, temporal/registry differences, or unexpressible targets. They are not automatically incorrect historical curation.

Do not require secondary perfection to enter the core. Historical edits can have collateral effects; removing all such examples would select away part of the paper's research question.

Within `F`, historical primary-fix rate is 100% by construction. Also, exact semantic reproduction of a retained historical edit implies primary satisfaction under the same reconstruction and validator. The paper must therefore distinguish alternative valid edits, imperfect imitation, and collateral effects from a claim that the retained historical targets themselves fail their primary checks.

### 7.3 Use the entire eligible training split

The author selected **all 854,411 rows in `D_core_train`**, not a sample of that pool. Preserve the recovered audited parent split memberships and include eligible rows from both the previously kept half and the previously discarded half.

The old 668,779-row training set is now only a historical compute reference. The adopted training set has **185,632 more rows**, or approximately **27.76% more**. That ratio is not a runtime estimate: corrected topology, graph-size distributions, labels, batching, and candidate costs also matter. [^followup]

There is no decision to restore old family proportions, equalize action frequencies, oversample small families, or cap training at the old row count. A resource pilot should tune execution and establish costs, not silently reintroduce sampling. A genuine feasibility problem would require a new explicit author decision.

### 7.4 Retain all ten constraint families

| Constraint type | All verified fixes `F` | Core rows, all splits | Core training rows |
|---|---:|---:|---:|
| `conflictWith` | 153,675 | 152,970 | 106,965 |
| `distinct` — bounded-local | 454,400 | 441,214 | 308,880 |
| `inverse` | 124,787 | 124,782 | 87,319 |
| `itemRequiresStatement` | 166,379 | 98,502 | 69,177 |
| `oneOf` | 3,016 | 2,979 | 2,123 |
| `single` | 105,434 | 105,410 | 73,699 |
| `symmetric` | 20,527 | 20,525 | 14,428 |
| `type` | 128,443 | 128,153 | 89,740 |
| `valueRequiresStatement` | 91,155 | 70,949 | 49,599 |
| `valueType` | 75,313 | 75,222 | 52,481 |
| **Total** | **1,323,129** | **1,220,706** | **854,411** |

Sources: V1 follow-up and its available-training counts, not its hypothetical sampling allocations. [^followup] [^budget]

The requires-statement families remain useful despite lower coverage. Their retained cases are still overwhelmingly additions: 97.19% of retained `itemRequiresStatement` rows and 98.94% of retained `valueRequiresStatement` rows are addition-only. We retain these families while restricting claims to their represented subpopulations. [^followup]

## 8. Evaluation and Results-section decisions

### 8.1 Core and broader evaluation populations

| Evaluation population | Validation | Test | Purpose |
|---|---:|---:|---|
| **Core: `F ∩ A(V1)`** | **183,114** | **183,181** | Primary comparison when the historical bounded repair is expressible. |
| Verified but historically unexpressible: `F \ A(V1)` | 15,563 | 15,544 | Exposes the action-space boundary and permits assessment of alternative predicted fixes. |
| All verified rows: `F` | 198,677 | 198,725 | Broader evaluation of the same trained systems. |

The unexpressible counts are arithmetic differences between the audited verified totals and the V1 core. These strata do not require separate training runs. Exact historical reproduction is impossible for a fully unexpressible action, but alternative bounded-valid repairs may still be expressible. [^coverage] [^followup]

The core validation population supports model selection under a protocol to be fixed before corrected model experiments. Broader held-out evaluation is reported separately; test outcomes must not choose checkpoints, expand output vocabularies, or redefine eligibility. Exact checkpoint-selection and uncertainty-reporting settings remain implementation/experiment specifications, not new decisions established by the coverage audit.

### 8.2 Report evaluations by constraint type in Results

The author explicitly chose per-constraint-type evaluation in the Results section rather than solving heterogeneity through another training subsample. Each type should have its eligible support, historical-fidelity result, primary-fix outcome, unknown coverage, and base-preservation behavior visible.

Retain pooled summaries, but interpret them alongside the per-type results and suitable macro-by-type summaries. The core is not balanced: bounded-local distinct-values accounts for approximately 36.14% of its rows. Per-type reporting prevents a large family from silently determining the apparent general conclusion; it does not make the sample population-independent. [^followup]

### 8.3 Fixed denominators and common evidence

Evaluate historical and predicted edits independently from the same identity-preserving pre-state. Main primary-fix metrics retain a fixed pre-violated eligibility set. A post-edit unknown prediction is not a proven fix and does not leave that denominator.

Historical fidelity compares resolved semantic actions with raw historical actions, not shared `UNK` tokens or arbitrary role-token spellings. Report both operation-level agreement and the action/preservation diagnostics without calling them factual correctness.

Retain secondary improvement/regression and local-satisfaction analyses under the chosen bounded contract, but show their checkable/common-support denominators and changes in coverage. A low conditional regression rate is not a global safety or no-regression certificate. No new occurrence-level secondary redesign is adopted here; regenerate the existing definition-level secondary labels correctly.

### 8.4 Expose action-selection effects

The V1 core has the following historical-action retention:

| Historical action | Verified `F` | Retained core | Retention |
|---|---:|---:|---:|
| Addition only | 587,650 | 499,197 | 84.948% |
| Deletion only | 677,259 | 677,259 | 100.000% |
| Paired addition/deletion | 58,220 | 44,250 | 76.005% |
| Same-subject/property replacement — subset of paired | 37,092 | 23,179 | 62.491% |

The first three rows partition the edits; the replacement row must not be added to them. The no-copy restriction raises deletion-only composition from **51.186% of `F` to 55.481% of the core**, a **4.295-percentage-point shift**. No further sampling will be used to conceal or reverse that effect. [^followup]

Report model results by historical addition/deletion/replacement category and on historical base-preserving cases. Distinguish deletion of the base from deletion of a conflicting witness; distinguish definite base retention from a replacement of an erroneous base value. Neither all deletions nor all replacements are intrinsically harmful.

The stronger deletion question is whether a model prefers base removal on examples where the recorded repair is verified, expressible, and base-preserving. Historical actions may define this evaluation stratum, but must not be inserted into inference candidate sets. Per-type and action-stratified analyses are complementary because both within-type filtering and changes in type composition affect pooled deletion rates.

## 9. Learning objectives and evidence about constraint use

Keep the corrected Candidate–C/DP primary objective: an instance is eligible based on its pre-edit primary, and a candidate succeeds only when its post-state is definitely satisfied. Unknown post-states are failures to prove a fix, not relabeled violations. Retain stable conditional-logit calculations where conditional losses are intentionally used, auxiliary masking of unknown labels, and Candidate–SR's deliberately satisfaction-only objective. [^v3-contract]

The new data contract does not authorize silently changing architectures, candidate budgets, inference access to gold edits, or the meanings of secondary penalties. Those should remain comparable while their inputs and symbolic labels are corrected.

Verified-fix selection makes primary labels trivial on the core: every primary is violated before editing and satisfied after the historical edit. Therefore, primary auxiliary-head accuracy alone cannot demonstrate learned constraint discrimination. Separate primary and secondary probe results and report class balance. Secondary labels and candidate-dependent outcomes can still vary and remain informative. This conclusion follows from the cohort definition; it is not a measured result about the retrained models.

The corrected paper may still find differences between historical fidelity, alternative valid repairs, collateral effects, and preservation. It must not assume the old model rankings or deletion percentages will survive. Previous manuscript results remain stale until the corrected systems are run.

## 10. What implementation in the new repository must do

The next work belongs in **`fidelity-safety-gap-validator-work`**. Its source-only initialization was based on the corrected `018e284` revision. The completed measurement commits reside in the original repository; this is historical audit provenance, not a reason to use the restored original validator as the new pipeline's reference.

The implementation should proceed in reviewable stages:

1. **Preserve lineage and evidence.** Import the audited semantic records, source mappings, pinned registry/hierarchy identities, V1, and cohort flags. Verify source keys and split membership. Preserve originals and write a separately versioned generation.
2. **Implement the identity/grounding boundary.** Separate semantic terms, graph-local indices, and feature IDs. Share one raw-role/constant resolver across historical targets, candidates, predictions, and replay.
3. **Rebuild all affected supervision and structure.** Generate identity-preserving passive/factorized graphs and primary/secondary labels from the same bounded state constructor. Old topology and secondary labels are not reusable truth.
4. **Establish end-to-end parity.** Check raw source → semantic record → graph batching/roles → historical labels → candidate evaluation/loss inputs → final metrics → persistence/replay. Include real traced records and independent small fixtures, not only agreement between callers of one helper.
5. **Run a resource pilot, then generate the agreed full cohort.** Measure runtime and memory without choosing a smaller population by default. Materialize all 854,411 training examples and the agreed held-out populations.
6. **Retrain and re-evaluate.** Retrain the main neural comparisons, including Direct–Passive, on corrected graphs. Regenerate predictions, candidate analyses, secondary metrics, and per-type Results tables before replacing old empirical claims.

Required regression properties include injective-renaming invariance, independence of symbolic outcomes from feature-frequency thresholds, no false self-loops/owner mergers from `UNK`, exact role grounding, replacement and delete/reinsert behavior, ordered uncertainty replay, predicate-role aliasing, candidate isolation, and exact reconciliation of cohort/transition counts.

Version the representation and artifact contracts in addition to retaining the validator-profile identity. A generation containing corrected semantic IDs and topology is not interchangeable with one carrying the same nominal validator version on compressed IDs. The precise new schema/version numbers and on-disk representation are still engineering choices.

## 11. Alternatives considered and superseded

| Earlier possibility | Final position and reason |
|---|---|
| Lower threshold 100 → 50 to fix `UNK` | Not a correctness fix: remaining collisions would still alter equality. Keep 100; separate identities from features. |
| Learn a separate embedding for every semantic entity | Unnecessary. Lossless bookkeeping and structural nodes do not require a per-entity trainable table. |
| Add a general node-copy head | Not selected. The measured V0 gain is only 5,150 additional verified actions, and most missing targets remain unavailable. |
| Filter using pre/post outcomes on compressed IDs | Rejected. Compression can itself manufacture a violated → satisfied transition. Evaluate lossless states first. |
| Never filter on historical post-edit validity | Superseded by an explicit verified-bounded-repair task definition, with retention and external-validity limits reported. |
| Refit vocabularies repeatedly after expressibility filtering | Not selected. Freeze V1 fitted on verified training rows; retain and disclose zero-support outputs. |
| Keep only frequent output targets | Not selected. Long-tail class counts exaggerate their component-level prevalence; extra filtering would remove uncommon additions/replacements. |
| Proportionally sample approximately 668,779 core training rows | Superseded by the author's explicit choice to use all 854,411. |
| Retain small families and downsample large ones to old proportions | Not selected. Keep the full eligible pool and report evaluations by type. |
| Remove requires-statement families | Not selected. Their retained samples are substantial and predominantly support additions; report limited coverage. |
| Remove distinct-values from the bounded study | Not selected. Retain it as explicitly bounded-local uniqueness, without global claims. |
| Change primary scope to focal-only checking now | Not selected. Preserve the measured whole-subject/property bounded task and avoid another simultaneous semantic redesign. |
| Reuse the passive checkpoint because it lacks validator labels | Superseded. Its topology was also affected by identity collapse; retrain it for corrected comparisons. |
| Reimplement complete historical Wikibase semantics | Outside this generation: no global uniqueness build, broad qualifier recovery, per-edit temporal reconstruction, or additional retrieval architecture. |

These decisions narrow the implementation scope while preserving the central scientific comparison. They do not endorse the previous numeric conclusions or guarantee publication.

## 12. Evidence status, limitations, and remaining specifications

The full coverage audit reports a complete local scan of 27 raw shards and 1,910,794 parent records, with exact membership accounting for 955,405 previously sampled and 955,389 previously discarded records. It reports no malformed or unsupported edit shapes in that population. The follow-up scanned completed identity-safe sidecars, reused immutable audited-v3 outcomes, and did **not** rerun the symbolic validators. [^coverage] [^followup-log]

The follow-up execution log records 24 passing current-checkout tests and 66 passing pinned audited-v3 regression tests. Codex additionally reported 11 passing aggregate invariants and 15/15 output checksum matches. These are attributed project verification results. No full corpus scan, GPU experiment, or model training was rerun to prepare this document. The full row-level/chunk artifacts remain local and were not independently downloaded and revalidated here. [^followup-log]

The follow-up report records a non-core `aggregate_manifest.json` fingerprint mismatch after later CSV reserialization; it states that this file was not used and that authoritative source, row, semantic, profile, lineage, and vocabulary fingerprints matched. Preserve that provenance note rather than claiming every historical file was byte-identical. [^followup]

Remaining implementation/experiment specifications include the semantic storage format, portable manifests and version increments, batching/resource settings, checkpoint-selection configuration, number of training seeds, uncertainty reporting, and the precise presentation of malformed-prediction/fidelity counts. These do not change the adopted cohort or authorize a new action vocabulary. Any change that alters semantic outcomes, V1's reference sets, or membership counts must be made explicit and reviewed, not hidden as an optimization.

**This record does not establish** complete Wikibase equivalence, temporal or entity-disjoint generalization, global repair safety, corrected secondary-label coverage, or improved model accuracy. It establishes the selected bounded task, the empirical basis for a no-copy decoder, the full-data training choice, and the reporting obligations for the corrected experiments.

## 13. Source and decision provenance

Pinned links below are the evidence base, not assertions about whatever the repositories' default branches may contain later. The author's final message selecting Option 1 and Results-by-type is the decision source for full training-pool use; it is a choice, not a result of a benchmark comparison.

[^rate-audit]: **Uploaded report:** `symbolic_validator_rate_audit.md`, *Audit of Primary Symbolic-Validator Rates*, inspected revision `018e2845de43bdb9480a1aa9a7791befb8b317ee`. Relevant sections: Findings 1–7, especially identity corruption, fixed-denominator transitions, anchor scope, bounded uniqueness, and source/evidence limitations. The conversation attachment's SHA-256 is `45d1a3fb22f7bb63f6629bc50306088595b570fd9613286afee5209eb561f7fe`. Its legacy-rate counts are not the later corrected cohort results.

[^v3-contract]: **Pinned semantic specification:** [Validator Semantics v3 and Regeneration](https://github.com/miguelvc6/fidelity-safety-gap/blob/018e2845de43bdb9480a1aa9a7791befb8b317ee/docs-technical/12_validator_semantics_revision.md). Reference revision: `018e2845de43bdb9480a1aa9a7791befb8b317ee`. This record supersedes the older document's passive-checkpoint reuse and old-generation execution plan where identity preservation requires rebuilding inputs.

[^review-e5]: **Earlier independent audit attachment:** `fidelity_safety_gap_v3_review_e5cd092.md`, reviewing `e5cd0924d4c095d1cc3540a7a60a03fb2f24916a`. Documents the partial-slot, ordered-replay, and relevance counterexamples and the execution limits. Attachment SHA-256: `a821f9e3857935debe7eb6231990b1ee7458405a942c02ce5676a7ffd54f4ab3`.

[^review-0db]: **Earlier independent audit attachment:** `fidelity_safety_gap_review_0db57f5.md`, reviewing `0db57f55a09a4117ed3a6d98d015dc5c4a9f3c29`. Documents the missing-predicate and self-inverse relevance regressions, the union-of-dependencies correction, finite reference tests, and execution limits. Attachment SHA-256: `301e461879b56d642830eb98559eeebe1852b3e7b93200dc0ffecf8bb34c2c22`.

[^coverage]: **Full identity-safe coverage and verified-fix audit:** [Decision report](https://github.com/miguelvc6/fidelity-safety-gap/blob/8582c5418965690eb8cfdeb454ca43cef00c662a/audits/decoder_verified_fix_2026-09-16/decision_report.md) and [run manifest](https://github.com/miguelvc6/fidelity-safety-gap/blob/8582c5418965690eb8cfdeb454ca43cef00c662a/audits/decoder_verified_fix_2026-09-16/run_manifest.json), committed as `8582c5418965690eb8cfdeb454ca43cef00c662a`. Source for parent/split counts, V0 and hypothetical-copy coverage, primary transitions, applicability, and resource-scope limitations.

[^identity-code]: **Diagnostic implementation:** [Identity bridge](https://github.com/miguelvc6/fidelity-safety-gap/blob/8582c5418965690eb8cfdeb454ca43cef00c662a/src/modules/identity_audit.py) and [audit entry point](https://github.com/miguelvc6/fidelity-safety-gap/blob/8582c5418965690eb8cfdeb454ca43cef00c662a/scripts/audit_decoder_verified_fixes.py). These are diagnostic components, not evidence that the full production graph/decoder migration has been completed.

[^followup]: **Verified-training vocabulary follow-up:** [Decision report](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/decision_report.md), [manifest](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/manifest.json), and [family/action retention table](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/family_action_retention.csv), committed as `3f256b68efbaad7b905644240e2aa78ffed9983f`. Source for V1, core sizes, coverage losses, family/action effects, and the provenance qualification.

[^support]: **Target-support evidence:** [Support histogram and component counts](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/target_support_histogram.csv). Distinguish counts of classes from counts of target components and keep role references separate from concrete constants.

[^budget]: **Available training counts:** [Budget-feasibility table](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/budget_feasibility.csv). This record uses its `available_F_and_A_V1_train` column. Its alternative 668,779-row allocations were hypothetical and have been superseded by full-pool training.

[^followup-log]: **Recorded execution:** [Follow-up execution log](https://github.com/miguelvc6/fidelity-safety-gap/blob/3f256b68efbaad7b905644240e2aa78ffed9983f/audits/verified_train_vocab_followup_2026-09-16/execution_log.md). Confirms reuse of outcomes, full derivative scans, no selected-row list, and the 24- and 66-test results.


## 14. Approved implementation amendment and exhaustive acceptance study

**Completed 16 September 2026.** The author subsequently approved the semantic,
identity, candidate-representation/search, and provenance corrections found in
the [full pipeline audit](semantic_audit_2026-09-16/README.md), and requested
regeneration plus executable tests of this record's requirements. This amendment
supersedes the earlier v3 version and measured cohort counts above. It preserves
the decision to use the entire eligible training pool without additional sampling.
The [semantic changes document](symbolic_validator_semantics_changes.md) explains
every correction; the [generation summary](identity_generation_summary.md) gives
the complete family, action, label-balance, and artifact accounting.

The completed generation is `bounded_identity_v2_minocc100`, with validator
semantics **4**, identity representation **2**, output grounding **1**, neural
action encoding **2**, and candidate action space **2**. The input feature table,
fixed 1 July 2018 hierarchy, parent splits, bounded evidence/completeness policy,
six-slot no-copy action language, and V1 fitting policy are retained. V1 was
refitted once on corrected verified **parent-training** rows and frozen before
held-out selection; no validation/test target expanded it. The decoder still
allows at most one addition and one deletion. Ordered slot representations and
paired candidate proposals make that existing language available to the compared
architectures. They do not guarantee learned proposal recall.

Ranks, statement qualifiers, statement multiplicity, and snak-kind reconstruction
are outside the paper's bound, as explicitly instructed by the author. No
reconstruction of those dimensions was added or required for acceptance.

### 14.1 Recomputed cohorts and changes from the historical baseline

All **1,910,794** parent rows were re-evaluated. The source rebuild authenticated all
27 original archives and reparsed all **17,800** blank-bearing records. It changed
17,747 serialized semantic records; many changes only rename a blank-node scope,
so that count is not the number of truth-value changes. Record-wide identity
keeps a repeated raw label consistent across roles, evidence, and historical edits.

| Split | Parent | Verified historical fixes | Core | Core change from v1 | Verified but unexpressible |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1,337,555 | 925,892 | 854,576 | +165 | 71,316 |
| val | 286,619 | 198,712 | 183,149 | +35 | 15,563 |
| test | 286,620 | 198,757 | 183,214 | +33 | 15,543 |

There are **1,220,939 core rows**, and all
**854,576 core training rows** are retained.
The primary transition changed for **282**
parent records; verified membership changed for
**240** records. These are counts
of changed records, not net cohort growth. Complete-edit expressibility changed
for **3** parent rows under
the refitted vocabulary. V1 contains **3,040**
entity/value constants and **479**
predicate constants. Its full head domains, including roles and NONE, contain
**3,045 / 483** classes.
The only added concrete constant is `wd:Q8837`, supported by a corrected verified
training row; no constant was removed. It makes one complete historical edit per
split newly expressible, with no expressibility regressions among verified rows.
The [vocabulary delta study](semantic_fixes_2026-09-16/vocabulary_delta.md) records
the training origin and all three gains. Archival filenames do not determine the
current parent split; the vocabulary fit uses the frozen parent assignment.

The [secondary-label study](semantic_fixes_2026-09-16/secondary_label_impact.json)
compares **1,251,809** common selected source rows,
matching decoded constraint identities across the two interners. Secondary labels
change on **3,886**
common rows, including **2,716**
training rows. Of **63,383,019**
matched checks per state, **3,887**
pre-state and **3,883**
post-state outcomes change, all in `type` or `valueType`. No common row changes
its selected secondary definitions. Thus primary cohort changes alone understate
the impact on training supervision and safety metrics. This comparison measures
the combined correction; it does not isolate causality per code change or measure
new model accuracy.

### 14.2 Every core instance passes the required conditions

The acceptance suite reconstructed each primary check from the final row's
lossless evidence and raw historical action, using the authenticated registry,
interner, vocabulary, and fixed hierarchy. It selected the primary by exact
constraint identity, rather than accepting stored outcomes or eligibility flags.
Every row group was visited; there was no sample limit or tolerated failure rate.

| Required check | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Primary recomputed | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Primary checkable before | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Primary violated before | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Primary checkable after | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Primary satisfied after | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Historical edit fully applicable | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Both operations complete or absent | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| All six target slots legal | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Targets ground to the exact historical edit | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Stored primary labels consistent | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |
| Stored core membership consistent | 854,576/854,576 (100%) | 183,149/183,149 (100%) | 183,214/183,214 (100%) |

**Result: 1,220,939/1,220,939 valid core
instances (100%); zero failures.** The production vocabulary loader was also
checked against all six persisted masks, and actual GIN and GIN-pressure output
heads were instantiated to verify legal class capacity, sparse-class expansion,
and slot order. These checks connect row-level expressibility to the models'
actual output language. Candidate action tests additionally show add-only,
delete-only, and paired historical shapes can enter the bounded generated pool
under ideal proposal logits without gold injection.

This is a structural representability result. It does **not** mean that a trained
model will predict every historical edit or that a bounded candidate pool will
retrieve every historical edit under learned logits. Those are empirical fidelity
and proposal-recall measurements for the subsequent experiments.

Broader verified validation/test intentionally retain historically unexpressible
rows, as required by Section 8. Their primary pre/post conditions remain verified,
but the 100% output-expressibility claim applies to the **core** cohorts. Removing
the unexpressible diagnostic strata to obtain an artificial 100% would change
the adopted evaluation design.

### 14.3 Executable tests, artifacts, and reproducibility

The [acceptance tests](../tests/test_identity_dataset_acceptance.py) include small
positive/adversarial cases and the opt-in full-population checks. They reject
no-op historical actions, already-satisfied pre-states, wrong role bindings,
illegal UNK outputs, unresolved owners, partial operations, forged membership,
invalid primary positions, and inconsistent model output domains. A missing
explicitly requested dataset fails rather than silently skipping.

```bash
IDENTITY_ACCEPTANCE_DATASET=$PWD/data/interim/bounded_identity_v2_minocc100 \
IDENTITY_ACCEPTANCE_WORKERS=8 TMPDIR=$PWD/data/tmp PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/test_identity_dataset_acceptance.py
```

The final full-data invocation completed with **20 passed in 228.81 s**: 17
fixture/model-domain checks plus all three complete population scans. The
ordinary implementation suite separately passed **305 tests**, with seven
environment/data-dependent skips. Evidence: [full-data test log](semantic_fixes_2026-09-16/acceptance.log)
and [ordinary regression log](semantic_fixes_2026-09-16/pytest_final.log).

The independent row reconciliation also checked every parent ledger entry,
selected source field, historical target, and split assignment, together with
stored label-vector alignment and outcome/mask consistency. Independent truth
recomputation in the acceptance suite covers the primary constraint; secondary
truth labels were regenerated by the shared evaluator and compared across
generations in the separate secondary-impact study. The persisted graph audit reloaded all **2,450**
shards, covering **2,504,090**
stored graphs across passive and factorized representations and all fourteen
ordered evaluation views. Broader views reuse their core and unexpressible shards.

Machine-readable evidence:
[acceptance results](identity_acceptance_tests.json),
[row reconciliation](identity_dataset_statistics.json),
[graph verification](identity_graph_verification.json), and the
[execution log](implementation_and_validation_log.md).

| Bound artifact | SHA-256 |
| --- | --- |
| Dataset manifest | `da49687fa12c0f33dec88fd2d477ba6f2985439981f679270ef38daef964f1a4` |
| Graph generation manifest | `153e7e009f17a25de1cd29d789cfefdd60d0b7a8cb48db9f9915efb264a1031d` |
| Acceptance implementation | `b81d8c02e3ca984da83b5c6d4e87aa0b2bc1ab9e7587cc46c81a6d8594ad5389` |
| Acceptance test file | `ecd59abd429c60492ee9661b30ddc63ac434ac73ebdb60d05c7968e34b3ba3e8` |
| Final semantic interner | `196132af709ceb119a4e43e621e79b6c1fe131abbec26871abc1bfdf8199baca` |
| Frozen V1 vocabulary | `bd524a0bc7162f85c384dda4219c8d29feb449dc5d8a190a5abd86cb94757bd2` |

Five corrected experiment configurations are prepared. The
[actual configured-model smoke](semantic_fixes_2026-09-16/model_config_smoke.md)
passed on final stored graphs using fresh weights: legal masks, batch parity,
ordered candidate scoring, and target-independent inference also hold on an
actual unexpressible validation row. It records the instantiated parameter counts;
the configurations do not establish parameter matching. No model optimizer run,
trained predictions, or replacement empirical results were produced by this
regeneration. Table 1 and the methods now describe the corrected contract;
existing numerical paper results are explicitly marked as predating these fixes.
The finite semantic regression tests and complete population/artifact checks
establish the tested bounded behavior, not global Wikidata validity.

## 15. Training and evaluation readiness follow-up (2026-09-17)

The scheduler and final artifact gates now use `bounded_identity_v2_minocc100`
and obtain population sizes from its authenticated manifest. Every one of the
eleven acceptance conditions is required on every core row before the complete
paper suite can start. The preflight also checks current row and graph bytes,
the interner, output vocabulary, runtime registry, hierarchy, generation source
fingerprints and configuration contracts. Training-cohort graph bindings prevent
an integration-sample checkpoint from being accepted as a full training run,
even when it shares the frozen semantic vocabulary.

The complete suite evaluates all five learned systems and all four baselines on
both core test and broader verified test. Its final checks use grounded semantic
fidelity and separately reconcile core and verified-unexpressible strata, without
filtering failed or unexpressible predictions. CUDA integration results and their
sampled scope are recorded in the [readiness study](training_readiness_2026-09-17.md).
The exhaustive 1,220,939-row acceptance study in Section 14 remains the evidence
for the 100% historical-edit conditions; the smaller training smoke is additional
execution evidence and does not replace that study.
