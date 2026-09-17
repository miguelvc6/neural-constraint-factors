# Evaluation and evidence-state audit

**Historical pre-fix evidence.** Runtime registry binding, requested-split propagation, and reranker row ordering are now corrected and tested. See [runtime fix verification](runtime_fixes.md) and [all semantic and pipeline changes](../symbolic_validator_semantics_changes.md). The reproductions below document the original defects.

Audited commit: `59144beac342ec41e1729087e9552b5aa3968967`. This is a read-only production-code audit; only diagnostic scripts, fixtures and results under this audit directory were written. No dataset, model checkpoint, production source, original repository, or training run was changed.

## Confirmed findings

### E1. Runtime constraint definitions are not bound to the dataset's semantic contract

**Impact: high integrity risk across dataset labels, candidate losses, final metrics and replay; actual current registry drift was not observed.**

The generated identity contract pins `registry_sha256`, but `CandidateConstraintEvaluator.__init__` accepts any registry path and loads it without comparing this fingerprint (`src/modules/reranker_eval.py:391-429`). Evaluation can explicitly select a different registry with `--registry-dataset`; its candidate precedence is `src/09_eval.py:400-414`. Candidate training uses the same unchecked constructor in `src/07_train.py:3432-3440`, `3504-3512`, and `src/08_train_reranker.py:949-965`.

Prediction artifact creation copies the dataset identity contract after checking only the semantic interner (`src/modules/evaluation_artifacts.py:209-217`, `244-264`). It records no actual runtime registry identity. Replay validates the copied contract against the dataset (`301-302`) but likewise never compares a registry. Consequently the manifest can attest to the expected registry while metric evaluation used different constraint definitions.

The production reproduction uses a two-node graph with one statement `A P7 B` and an inverse-property constraint whose `P2306` is `P8`. Its historical/output action is `ADD(B, P8, A)`. The original registry yields pre-violated → post-satisfied and PFR `1/1`. A second registry preserves the exact constraint ID and family but changes `P2306` to `P7`; the same dataset, graph and raw prediction then yield pre-violated → post-violated and PFR `0/1`. Original predictions pass the existing replay gate, and the second output manifest still copies the original registry fingerprint. The reproduction uses actual identity encoding, graph construction, `09_eval._run_and_save`, symbolic metrics, and Parquet replay; it does not mock the checker or metric functions.

The deployed runtime registry currently hashes to `f263b5a33d9d49af971692e2d180bfd7b89d678625f0547682cee035af81ae4b`, matching the real generated contract. This finding therefore establishes an unenforced semantic boundary, not evidence that current labels were generated with a wrong registry. Fix direction: validate the actual runtime registry against the generation contract before constructing training/evaluation support, and persist/validate the actual registry identity in prediction manifests.

### E2. Every non-test evaluation split is recorded as `test`

**Impact: medium provenance and replay interoperability defect; the inspected metric computation still uses the requested rows.**

The CLI loads `args.split` for both graphs and symbolic rows (`src/09_eval.py:1761-1772`, `1906-1913`), but omits it from artifact context and artifact writing (`2054-2064`, `967-977`, baseline path `2213-2222`). Both artifact helpers default to `split='test'` (`src/modules/evaluation_artifacts.py:229`, `281`). Normal and H2 replay omit the argument too (`src/09_eval.py:2010-2017`, `1959-1966`). Reranker prediction persistence has the same omission (`src/08_train_reranker.py:605-618`).

A production `_run_and_save` fixture with `df_val.parquet` records `test` in both manifest split fields, even when its artifact context explicitly contains `split='val'`. Its raw slots, PFR `1/1`, and fidelity `1.0` remain correct for the validation row. Replaying with the correct explicit split rejects it; replaying with the same erroneous default succeeds. Conversely, an artifact correctly written with `split='val'` is rejected by the default replay call used by `09_eval.py`.

Dataset checksum and row/source identity checks remain active, so this does **not** establish silent substitution of test rows for validation rows. It establishes false cohort labeling and failure to interoperate with correctly split-tagged artifacts. The same omission affects `val`, `val_verified`, `test_verified`, `val_unexpressible`, and `test_unexpressible`. Fix direction: thread the requested split through every persistence and replay call.

## Checks that passed

The diagnostic command completed with exit status 0. Eight independently specified two-node inverse-property cases passed assertions through the production evaluator and paper-metric path:

- Correct historical reverse addition: definite fix with base preservation.
- No-op: known violation.
- Complete base deletion: vacuous primary fix, separately counted as base removal.
- Partial base deletion: unknown primary and unknown preservation; still in the fixed PFR denominator.
- Missing role binding: unresolved addition, unknown primary, no fidelity credit.
- Input UNK used as an output: unresolved addition, unknown primary, no fidelity credit.
- Wrong inverse property: known violation.
- Delete then reinsert the base: known violation with definite base preservation.

An additional role-versus-constant deletion check produced identical semantic operations and fidelity counts. The original six raw prediction slots survived persistence/replay unchanged. Unknown outcomes in these fixtures never became proven primary fixes and did not leave their pre-violated eligibility denominator.

Secondary improvement/regression denominators are conditioned on common pre/post checkability in `repair_eval.py`, and the identity report records changes in coverage. This matches the explicit decision in §8.3 of `reports/bounded_validator_identity_and_dataset_decisions.md`; it is not reported here as a defect. Local uniqueness, fixed-cutoff hierarchy, closed-world represented subjects, existing secondary aggregation and conservative unknowns remain declared bounded semantics, not claims of unrestricted Wikibase equivalence.

## Reproduce and inspect

Run from the repository root:

```bash
TMPDIR="$PWD/reports/semantic_audit_2026-09-16/evaluation_fixtures" \
MPLCONFIGDIR="$PWD/reports/semantic_audit_2026-09-16/evaluation_fixtures/matplotlib" \
PYTHONPATH=src .venv/bin/python reports/semantic_audit_2026-09-16/evaluation_counterexamples.py
```

- [Production reproduction](evaluation_counterexamples.py)
- [Structured results](evaluation_counterexamples.json)
- [Successful command log](evaluation_run.log)
- Small generated fixtures: `evaluation_fixtures/`.

The fixture uses no external hierarchy because inverse-property checks do not require it. It exercises the actual evaluator and artifact paths, not a complete model training run or full-dataset recomputation. No fix was applied as part of this audit.
