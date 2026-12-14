# Supplementary release preparation

The current manuscript is [Learning Repair Consequences by Combining Neural Constraint
Factors and Symbolic Verification](../paper_latex/main.tex). Appendix A–D is
part of the manuscript PDF. The supplementary bundle pairs that PDF with the
exact source and preserved A30 evidence for the reported studies.

## Verified candidate

The current bundle is `release/zenodo/v2.0.0-rc.3/` in the canonical A30
repository and uses the manuscript’s supplementary DOI
`10.5281/zenodo.22013512`. Its manifest identifies the exact source commit,
paper source tree, and frozen experiment commits. The standalone paper is the
30-page PDF from that source tree.

Upload the ten top-level files from the same directory.

| File | Contents |
| --- | --- |
| `v2.0.0-rc.3-source.tar.gz` | Manuscript, implementation and frozen experiment source |
| `v2.0.0-rc.3-benchmark-inputs.tar.gz` | Benchmark and graph inputs |
| `v2.0.0-rc.3-checkpoints.tar.gz` | Selected trained models and configurations |
| `v2.0.0-rc.3-results.tar.gz` | Predictions, evaluations and audit records |
| `manuscript-with-appendix.pdf` | Compiled paper including the appendices |
| `README.md` | Bundle contents and verification instructions |
| `LICENSE.txt`, `LICENSE_SCOPE.md` | License and coverage |
| `ARTIFACT_MANIFEST.json` | Provenance, archive inventories and member SHA-256 digests |
| `SHA256SUMS` | SHA-256 digests for the other nine files |

## Contents

- **Source:** the current manuscript and implementation, tracked experiment
  templates, the frozen ordinary training and evaluator source, the frozen
  grouped source, and the runtime source bound by the verification plan.
- **Benchmark inputs:** corrected ordinary train, validation, test and broader
  verified test Parquet files, grouped training and development inputs,
  vocabularies, registries, the fixed 2018 hierarchy, and graph metadata.
- **Checkpoints:** selected ordinary B0/A1 models, grouped parents and pressure
  controls, consequence and joint heads, and verification heads. The archive
  includes their run-specific configurations.
- **Results:** ordinary model and baseline predictions for both test
  populations, grouped replays and summaries for seeds 42–44, and verification
  scores, per-row expectations, timing measurements, and audit receipts.

Generated graph and feature caches, unselected checkpoints, and the sealed
grouped confirmation rows are outside the bundle. The original research and
the historical v1.0.0 bundles are retained.

## Evidence locations on A30

Paths are relative to the canonical A30 repository. The
[consolidation record](23_a30_consolidation.md) describes the preserved copies
and frozen commits.

| Study | Preserved evidence |
| --- | --- |
| RQ1 · Ordinary B0/A1 | Full-data checkpoints under `.runtime/stability-full-worktree/models/` and the BF16 audit at `.runtime/stability-precision-worktree/.runtime/bf16-deterministic-b32-v1/final-audit/audit-result.json`. |
| RQ1 · Four deterministic baselines | Core and broader results, row-level predictions, and receipts in the [baseline execution record](22_non_neural_baselines.md). |
| RQ2 · Grouped consequence and no-message comparisons | Per-seed replays and model receipts under `.runtime/grouped-training-worktree/.runtime/factor-consequence-20260928/`. See the [grouped execution record](19_factor_consequence_pilot.md). |
| RQ3 · Budgeted verification | The `verification_efficiency_v1/` directory in that grouped runtime contains the frozen plan, per-row expectations, timing measurements, figures, and completion audit. See the [verification record](20_verification_efficiency.md). |

## Build and verify on A30

Use the primary A30 checkout and compile
[the manuscript](../paper_latex/main.tex) from the same clean commit. Pass
the resulting PDF to the packager. From `paper_latex/`,
`latexmk -pdf -halt-on-error -Werror main.tex` builds the figures, appendix,
and bibliography and checks for unresolved references. Use a new release-candidate version for
each new build.

```bash
python3 scripts/prepare_zenodo_release.py \
  --release-version v2.0.0-rc.3 \
  --doi 10.5281/zenodo.22013512 \
  --manuscript-pdf paper_latex/main.pdf
```

### Verify the existing candidate

```bash
python3 scripts/prepare_zenodo_release.py \
  --release-version v2.0.0-rc.3 --verify-only
```

The default output is `release/zenodo/<release-version>/`. The script
checks the frozen worktree commits, documented result hashes, and verification
plan before packaging. It verifies the top-level files and every member of each
archive before exposing the output directory. Existing bundles are retained.
The archives preserve repository-relative paths. Original absolute paths in
the preserved plans record provenance and may need rebasing for local replay.

For a Zenodo deposit, assign the version DOI, verify that the release tag
points to the recorded source commit, and confirm the deposit URL and access
terms for the manuscript.
