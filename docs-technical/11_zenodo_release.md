# Supplementary release preparation

## Zenodo upload

Upload **`wikidata-repair-artifacts-v2.0.0-rc.4.zip`** as one file to the
supplementary record cited in the manuscript, DOI `10.5281/zenodo.22013512`.
The verified upload is under `release/zenodo/v2.0.0-rc.4/` in the workspace
and in the canonical A30 repository. Select the ZIP itself in the upload form.

| Archive inside the ZIP | Members | Contents |
| --- | ---: | --- |
| `benchmark-inputs.tar.gz` | 10 | Ordinary and grouped benchmark tables, constraint registries and semantic ID encoders |
| `checkpoints.tar.gz` | 72 | Trained weights, training statistics and associated row-level validation records |
| `results.tar.gz` | 58 | Predictions, candidate replays, verification expectations and timing measurements |

## GitHub companion files

The [release tag](https://github.com/miguelvc6/neural-constraint-factors/tree/v2.0.0-rc.4)
provides the [manuscript PDF](../paper_latex/main.pdf), source code and
[license terms](../LICENSES/README.md). The original research used three frozen
experiment revisions. The [inventory](../supplementary/zenodo/inventory.json)
maps each source file to its exact Git commit and path and records the original
archive path, byte count and SHA-256 digest. For example, `git cat-file blob
<commit>:<git_path>` retrieves the exact bytes for a file listed in
`git_files`.

The [experiment metadata](../supplementary/zenodo/experiment-metadata.tar.gz)
contains the remaining audit scripts, run configurations, vocabularies,
class hierarchy, receipts, figures and summary tables. The inventory accounts
for all 1,162 files from the verified full bundle. Its 731 Git entries, 291
GitHub metadata entries and 140 Zenodo entries preserve the original bytes
and repository-relative paths. Sealed grouped confirmation rows remain outside
the release.

## Verify and extract

From a full clone at tag `v2.0.0-rc.4`, run the following command using
Python 3.11 or later. It checks the distributed ZIP against the
[release checksum](../supplementary/zenodo/SHA256SUMS), hashes every member of
its three archives, and verifies the metadata archive and the referenced
Git objects.

```bash
python3 scripts/prepare_zenodo_upload.py --verify-only \
  --zip /path/to/wikidata-repair-artifacts-v2.0.0-rc.4.zip
```

To reconstruct the artifact paths, extract the download and the GitHub metadata
into a new directory.

```bash
mkdir -p downloaded-archives recovered-artifacts
unzip /path/to/wikidata-repair-artifacts-v2.0.0-rc.4.zip -d downloaded-archives
for archive in downloaded-archives/*.tar.gz; do
  tar -xzf "$archive" -C recovered-artifacts
done
tar -xzf supplementary/zenodo/experiment-metadata.tar.gz -C recovered-artifacts
```

## Rebuild on A30

From a clean checkout of the release tag, run the packager against the A30
repository that holds the preserved research artifacts. The script writes the
ZIP under `release/zenodo/v2.0.0-rc.4/` in the checkout running the script
after verifying the new archive. A new build requires that output directory
to be absent.

```bash
python3 scripts/prepare_zenodo_upload.py \
  --evidence-root /home/mvazquez/fidelity-safety-gap-validator-work
```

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
