# Training and candidate-interface semantic audit

**Status after authorized implementation, 2026-09-16:** T1--T4 below describe
the audited historical revision. Ordered chooser and post-gold encodings,
bounded paired candidates, runtime registry binding, and stable reranker row
persistence are now implemented. See the
[semantic and pipeline changes](../symbolic_validator_semantics_changes.md).
The original reproductions and measurements below are preserved as the
before-fix record; they do not describe newly trained model results.

Date: 2026-09-16. Scope: the agreed bounded decision record, `07_train.py`, `08_train_reranker.py`, shared candidate construction/evaluation, neural candidate scoring, streaming row alignment, and runtime provenance gates. Production code, datasets, checkpoints, and configurations were not changed. No model training was performed.

## Confirmed findings

### T1 — Candidate-C cannot distinguish slot permutations with different symbolic meanings

**High impact; active in the generated Candidate-C configuration.** `src/modules/models.py:835` and `:879` average the same embedding lookup over all six candidate slots. There is no slot/action position information before pooling. As a mathematical function this representation is invariant to every permutation of the six IDs, including reversing subject/object and exchanging addition with deletion. Floating-point summation can introduce negligible rounding differences but provides no learnable distinction.

Reproduction: a complete two-entity symmetric fixture contains `A p B` and lacks `B p A`. Shared symbolic validation correctly gives these outcomes:

| Candidate | Symbolic post-primary | Chooser score |
|---|---|---|
| ADD(A,p,B) | violated | identical |
| ADD(B,p,A) | satisfied | identical |
| DELETE(A,p,B) | satisfied, vacuously | identical |

Both the individual and packed scorer reproduce the equality. The relevant generated model is `m1c_safe_factor_chooser_compact_grouped`; its primary symbolic penalty is correct but its scoring representation cannot learn to prefer the satisfied candidate in this collision class. Final selection at `src/09_eval.py:710` uses `argmax`, so candidate insertion order can resolve these ties. The independent Candidate-SR reranker concatenates its six slot embeddings (`src/modules/reranker.py:83`) and does not share this particular defect.

This is a neural-interface mismatch, not an incorrect symbolic truth value. Fixing it changes the chooser architecture and should be an explicit research decision. The auxiliary post-gold representation also mean-pools slots (`src/modules/models.py:1014`); its counterfactual action discrimination has the same structural limitation, though the current post-gold loss supplies only one historical action per graph.

### T2 — Paired repairs are present during training but impossible for candidate inference

**High impact; active in Candidate-C, Candidate-DP, and Candidate-SR inference.** `src/modules/candidates.py:254`–`:255` and `:285`–`:286` create only addition-only or deletion-only candidates. The only route for a paired edit into the set is the gold injection at `:216`–`:217`, disabled correctly during inference. Candidate-C and Candidate-DP use this builder in `src/09_eval.py:680` and `:723`; Candidate-SR uses it through `src/08_train_reranker.py:677`.

A fixture whose six independent logit maxima exactly equal paired gold `(ADD(1,2,4), DELETE(1,2,3))` yields that paired candidate in the training set. Its inference set contains only the two separate operations. This is structural: no choice of logits can create a paired inference candidate with the existing builder.

Existing verified dataset statistics contain **44,250 paired core rows**: **31,012 train, 6,564 validation, 6,674 test**. The test core includes **3,464 same-subject/property replacements** among these. Therefore exact historical-action fidelity on every paired row is impossible for these candidate systems even though the row passed the complete-edit V1 expressibility test. Direct independent six-slot argmax systems do not have this search restriction. Alternative single-operation valid repairs may exist; this finding does not claim zero primary-fix performance on the paired stratum.

This predates the identity regeneration and is best characterized as an undisclosed action-space/search restriction and training/inference mismatch, not an error in the shared validator. The decision record preserves candidate budgets and architecture, so expanding the search should be explicitly approved rather than silently introduced during validation.

### T3 — Reranker prediction persistence misaligns rows when streaming with multiple workers

**Conditional correctness bug.** `src/modules/data_encoders.py:615` shards an iterable stream by global index modulo worker count. With batch size 2 and two workers, an eight-row fixture is emitted as **0,2,1,3,4,6,5,7**. With zero workers the same fixture is emitted as **0,1,2,3,4,5,6,7**.

Reranker inference uses the correct `context_index` while building each candidate (`src/08_train_reranker.py:674`), then discards that identity and appends predictions in loader order (`:705`). Persistence zips them against rows in original order (`:610`–`:611`). Consequently predictions can be grounded against a different row's roles and source identity and evaluated under the wrong constraints. Artifact provenance generated afterward does not reveal that initial reassignment.

The generated G0 configuration does not set `num_workers`; `RerankerTrainingConfig` defaults to **0**, so its current default path is unaffected. The CLI supports the configuration that triggers the bug. The direct evaluator's loader currently defaults to zero workers too. Training losses themselves retain `context_index` and do not share this ordering failure.

### T4 — Training gates do not bind runtime registry contents to the generated identity contract

**Compatibility enforcement gap; coordinated with the evaluation audit.** Candidate-C and Candidate-DP instantiate the evaluator from a resolved registry path at `src/07_train.py:3432` and `:3504`. The reranker does so at `src/08_train_reranker.py:953`. Registry selection checks existence, not `identity_contract.registry_sha256`. `CandidateConstraintEvaluator.__init__` immediately loads the supplied registry (`src/modules/reranker_eval.py:402`).

`validate_graph_semantics` validates version fields, hierarchy identity, build-contract bytes and matching recorded provenance, but never opens the runtime registry. `load_pipeline_encoder` likewise restores encoder state without comparing its bytes to the identity contract. A changed runtime registry could therefore silently produce candidate outcomes/losses inconsistent with graph auxiliary labels while the checkpoint retains the graph manifest's original registry fingerprint. This is a guardrail gap, not evidence that the current runtime artifacts have actually changed. The evaluation audit owns the registry substitution reproduction and broader reporting of this issue.

## Behavior confirmed in the inspected paths

- Dataset and candidate symbolic evaluation share `CandidateConstraintEvaluator`; historical actions use raw semantic historical slots, decoder candidates use V1 grounding, and requested partial operations are retained.
- Candidate-C/DP's primary penalty fixes eligibility using pre-edit violation and treats an unknown post-state as failure to prove a fix (`src/07_train.py:150`–`:168`). The relevant conditional secondary loss remains a deliberate conditional objective. Candidate-SR's satisfaction-only objective is intentional in the decision record.
- Candidate inference excludes injected gold, and proposal evaluation uses `forward_for_evaluation`. The focused regression tests cover unknown masking, output grounding, feature/semantic identity separation, batching, partial replay, unexpressible held-out labels, and checkpoint identity rejection.
- Current graph/context alignment within training uses stable global context indices; all eligible rows can be streamed. There is no observed downsampling or outcome-based prediction filtering in these paths.

## Reproduction and test record

Run:

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/training_reproductions.py
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/pytest -q tests/test_candidate_loss_masks.py tests/test_candidate_gold_exclusion.py tests/test_identity_pipeline.py tests/test_semantic_contract_provenance.py --basetemp reports/semantic_audit_2026-09-16/training_pytest
```

Reproduction assertions passed; structured results are in `training_reproductions.json`. Focused existing tests: **30 passed in 7.92 seconds**, with three dependency deprecation warnings. No optimizer was run by the diagnostic script.

The first multiprocessing ordering reproduction attempted PyG tensor IPC and hit the sandbox's socket restriction; that process was interrupted. The successful version uses the actual `ShardedGraphStreamDataset` and PyTorch two-worker loader but collates global indices into ordinary Python integer lists. This preserves worker/batch ordering while avoiding tensor-sharing sockets. No permissions were escalated.

Corpus action counts above come from the previously completed `reports/identity_dataset_statistics.json`, not a new full-corpus semantic rescan. The symmetric fixture reuses the existing identity bridge only to construct encoded evidence; expected outcomes follow directly from the stated two-item fact set. The chooser collision and paired-candidate absence are verified independently of any validator implementation.
