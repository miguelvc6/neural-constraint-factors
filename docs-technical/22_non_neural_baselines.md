# Full corrected non-neural baseline execution

All four non-neural manuscript baselines completed full corrected evaluation on 9 October 2026: Delete Base (`DFB` in the implementation), Add Mirror (`AMB`), Constraint-Type Majority (`CFM`) and Definition Majority (`CDM`). Both cohorts were evaluated: 183,214 core test rows on A30 and 198,757 broader verified test rows on H100. The majority models fit six independent slot modes from the 854,576 core training rows only. These are full results, superseding the earlier smoke-only status for this particular suite.

The [result report](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/report.md) gives the tables and interpretation alongside the completed deterministic BF16 B0/A1 comparison. The [numerical summary](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/summary.json) retains values, numerators, denominators, row identities and artifact bindings. This document records execution and collection rather than duplicating the result tables.

## Frozen inputs and commands

Both VMs used the unchanged `.runtime/stability-precision-worktree` at commit `0d3d09339fe0a6d1f897677ea0ae157275bb7ef1`, the production evaluator used in the ordinary B0/A1 comparison. Full source, evidence and training-file hashes match across VMs. The held-out dataset and row identity hashes match the existing neural comparison. No grouping, vocabulary, output language or validator protocol was changed for these runs.

Each VM ran the same command with its assigned split:

```bash
.venv/bin/python -u src/09_eval.py \
  --run-baselines \
  --dataset bounded_identity_v2_minocc100 \
  --registry-dataset bounded_identity_v2_minocc100 \
  --split test \
  --strict-global-metrics --per-constraint-csv --batch-size 256
```

H100 used `--split test_verified`. Baseline predictions are discrete; the neural BF16 inference protocol does not apply to them. Definition/family modes use a global training-mode fallback for unseen keys and select the smallest class when counts tie. Rules retain the common frozen no-copy output language; Add Mirror abstains when the inverse cannot be represented.

The [runner](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/run_baselines.py) ran in detached VM-resident tmux sessions. It refused to overwrite existing full baseline outputs, recorded input/source hashes, and rechecked unchanged inputs and source after completion. The evaluations started at 10:07:41 UTC. A30 completed at 11:35:29; H100 completed at 12:15:58. Audits completed at 11:37:18 and 12:19:10, respectively. Cohorts differ, so these durations are not a comparison of GPU training speed.

## Completed verification

The [audit script](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/audit_baselines.py) reused the production artifact-readiness checks and independently reconstructed all four baseline policies. Each [A30 audit](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/a30/audit.json) and [H100 audit](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/h100/audit.json) passed 6,824 checks. Verification covered:

- Complete row coverage, row ordering, semantic fidelity recomputation and all saved metric aggregates.
- Prediction, dataset, registry and hierarchy identities and the per-family and historical-stratum tables.
- Every majority prediction against independently computed training-only modes, and every rule prediction against its intended grounded action.
- Exact Delete Base invariants: base removal and delete-base action rates equal one; base-preserving fixing equals zero.
- Live bounded-validator replay on 80 source-key-hash-selected rows per baseline per cohort: eight rows from each of ten families. All stored metric events and grounding matched.

There were eight full production evaluations and 640 additional sampled row/action replays. The audit rechecked saved aggregates on the full populations; its additional validator replay was sampled, not a second exhaustive validator evaluation. No new model optimization or grouped confirmation occurred.

## Artifact collection

Each cohort has 20 baseline artifacts: four metric JSON files, four prediction Parquet files, four prediction manifests, four per-family CSVs and four historical-stratum CSVs. Nine control files per VM retain plans, completion/audit receipts and logs. Local imports verified all 58 exported files and their archive hashes before accepting them.

H100's broader artifacts and controls were copied onto A30 and rehashed against its bundle manifest. The [integration receipt](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/integration-audit.json) verifies 29 imported files, matching A30 source/data/evidence bytes and registry identity. It preserves the core aggregate: the broader root-level `baselines_all.json` was not imported over A30's core file. Split-specific individual JSONs and prediction artifacts are the authoritative result sources.

On A30, outputs reside under:

```text
/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/stability-precision-worktree/
  models/baselines/bounded_identity_v2_minocc100/parquet/
    baseline-<name>.json
    baseline-<name>/
    splits/test_verified/baseline-<name>.json
    splits/test_verified/baseline-<name>/
```

Control records are in `/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/non-neural-baselines-20261009/`, with both host subdirectories retained. Locally, all source artifacts, logs and controls are under [the result directory](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/report.md), with each VM's imported prediction files in its `artifacts/` subdirectory. The [report builder](/Users/miguel/Documents/Codex/2026-09-17/se/outputs/non-neural-baselines-20261009/build_report.py) requires both verified audits and the verified integration receipt.

The 3 October comparison remains a dated snapshot and was not rewritten. Candidate-C/DP/SR full corrected results are still outside this completed non-neural-baseline task. The original grouped gate and its sealed confirmation remain unchanged.
