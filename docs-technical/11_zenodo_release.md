# Supplementary release preparation

The current manuscript is [Learning Repair Consequences with Neural Constraint
Factors and Symbolic Verification](../paper_latex/main.tex). Appendix A–D is
part of the manuscript PDF. The supplementary bundle pairs that PDF with the
exact source and preserved A30 evidence for the reported studies.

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
- **Standalone files:** the compiled manuscript with appendix, licence scope,
  and checksums. The manifest records the Git commit and the SHA-256 and size
  of each archive member.

Generated graph and feature caches, unselected checkpoints, and the sealed
grouped confirmation rows are outside the bundle. The original research and
the historical v1.0.0 bundles are retained.

## Build and verify on A30

Use the primary A30 checkout and compile
[the manuscript](../paper_latex/main.tex) from the same clean commit. Pass
the resulting PDF to the packager. Use a new release-candidate version for
each new build.

```bash
python3 scripts/prepare_zenodo_release.py \
  --release-version v2.0.0-rc.1 \
  --manuscript-pdf /path/to/compiled/main.pdf

python3 scripts/prepare_zenodo_release.py \
  --release-version v2.0.0-rc.1 --verify-only
```

The default output is `release/zenodo/<release-version>/`. The script
checks the frozen worktree commits, documented result hashes, and verification
plan before packaging. It verifies the top-level files and every member of each
archive before exposing the output directory. Existing bundles are retained.
The archives preserve repository-relative paths. Original absolute paths in
the preserved plans record provenance and may need rebasing for local replay.

The output is a local release candidate. Before a Zenodo deposit, assign the
correct DOI, ensure the release tag points to the recorded commit, and verify
the deposit URL and access terms for the manuscript.
