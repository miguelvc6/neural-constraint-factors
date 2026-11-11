# Earlier five-model training and evaluation plan

The earlier five-model suite uses `bounded_identity_v2_minocc100`, validator version
4, identity representation 2, and the frozen training-only V1 output vocabulary.
The [generation guide](14_identity_generation.md) covers rebuilding and accepting
the datasets. This guide covers execution after those artifacts exist.

For the studies reported in the [current manuscript](../paper_latex/main.tex),
start with the [supplementary release guide](11_zenodo_release.md).

## Prepare and inspect

Use the repository's Python environment. On the current host, `.venv/bin/python`
has PyTorch `2.10.0+cu128` and can use the NVIDIA A30 (24 GiB, compute capability
8.0, BF16). Run GPU commands with access to `/dev/nvidia*`. The Codex filesystem
sandbox hides these devices; its approved host execution path exposes them.
A CPU-only sandbox probe does not imply that CUDA packages or drivers are missing.

```bash
PYTHONPATH=src .venv/bin/python scripts/make_experiment_configs.py \
  --variant bounded_identity_v2_minocc100 --encoding node_id
.venv/bin/python src/10_scheduler.py --paper-suite --dry-run
.venv/bin/python src/10_scheduler.py --paper-suite --preflight-only
```

Generate configurations before training. The configuration generator can replace
existing canonical configs, so retain the configs written by completed runs.
The scheduler's dry run prints every planned command without creating logs or
initializing CUDA. Preflight authenticates the encoder, vocabulary, registry,
hierarchy, completed generation audits, all eleven core acceptance conditions,
row files, graph contracts, five configs, existing checkpoints and CUDA compute.
It performs no training. CUDA is required by default; `--allow-cpu` explicitly
permits CPU diagnostics.

Core split sizes are read from the dataset manifest: currently 854,576 training,
183,149 validation and 183,214 test rows. Broader verified test contains 198,757
rows, including 15,543 edits outside V1. Every learned model uses full core
validation (`validation_subset_size: null`). No held-out row is discarded because
its historical edit is unexpressible.

## Complete suite

```bash
.venv/bin/python src/10_scheduler.py --paper-suite
```

The scheduler trains Direct--Passive, Direct--Factor, Candidate--C,
Candidate--DP, then Candidate--SR. All five need corrected-generation training.
An existing compatible checkpoint skips its training step; subsequent prediction,
evaluation and diagnostics are refreshed. Candidate--SR uses the corrected
Direct--Factor checkpoint as its proposal. Archived passive weights are not
restored into this suite.

Every learned model and all four baselines are evaluated on both `test` and
`test_verified`. Baseline majority tables are fitted on core training rows.
Candidate--SR predictions are regenerated separately for each split and replayed
from authenticated Parquet artifacts. Core results live in `<run>/evaluations/`;
broader results live in `<run>/evaluations/splits/test_verified/`.

Evaluation defaults to batches of 32; `--batch-size` adjusts evaluation only.
Training uses the configured batches (256 for the four GNN systems, 64 for SR).
The A30 integration checks retain these configurations; sampled checks do not
certify peak memory for every graph batch in the full dataset.

After evaluation, the scheduler runs H2 and candidate oracles for Direct--Factor,
Candidate--C and Candidate--DP; SR candidate-membership and deletion diagnostics;
full core label reconstruction; benchmark statistics; readiness; and final
artifact acceptance. Generation-wide diagnostics are stored under
`models/paper_diagnostics/bounded_identity_v2_minocc100/`. A failed command stops
the run by default. `--keep-going` still returns failure and withholds final
certification after any failed step. `--only` cannot restrict `--paper-suite`.

## Individual runs and prediction replay

```bash
.venv/bin/python src/07_train.py --experiment-config models/<run>/config.json
.venv/bin/python src/09_eval.py --run-directory models/<run> \
  --split test_verified --strict-global-metrics --per-constraint-csv --batch-size 32
```

Use `--use-chooser` when evaluating Candidate--C. For Candidate--SR:

```bash
.venv/bin/python src/08_train_reranker.py --experiment-config models/<sr-run>/config.json
.venv/bin/python src/08_train_reranker.py --experiment-config models/<sr-run>/config.json \
  --predict-only --prediction-split test_verified
.venv/bin/python src/09_eval.py --run-directory models/<sr-run> --split test_verified \
  --predictions models/<sr-run>/reranker_predictions/test_verified/predictions.parquet \
  --strict-global-metrics --per-constraint-csv --batch-size 32
```

The current suite does not import legacy prediction JSON. Prediction replay
checks split, row order, semantic identities, graph provenance, registry,
hierarchy and checksums. Readiness reaggregates fidelity through semantic
grounding, including role aliases, partial requests and unexpressible history;
it also checks core and unexpressible strata separately.

## CUDA integration checks

```bash
.venv/bin/python scripts/smoke_paper_suite.py --variant cuda_smoke_<unique-name>_minocc100
```

This creates isolated samples (256 train, 64 validation, 20 core test, and ten
rows in each held-out unexpressible stratum), covering all available families.
It retains the full interner, V1 masks, architectures, objectives and configured
batch sizes, trains one epoch, reloads checkpoints through evaluation, runs both
test cohorts and all baselines, and exercises the diagnostics and artifact checks.
`--resume` continues a failed smoke run; `--check-outputs-only` reruns its artifact
validation. Smoke artifacts cannot pass the production full-population gate.
See the [readiness report](../reports/training_readiness_2026-09-17.md).

## Historical manuscript acceptance

Readiness of code and inputs is separate from completed scientific results.
After full training and evaluation, update paper values from the generated
artifacts, then run:

```bash
.venv/bin/python scripts/check_corrected_paper_readiness.py \
  --paper latex_paper/main.tex --verify-graph-checksums
.venv/bin/python scripts/validate_regenerated_suite.py --require-paper
.venv/bin/python -m pytest -q
```

These commands record the acceptance workflow for the five-model draft. Run
the optional table comparison only with the historical manuscript at
[`c5d2544`](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/c5d2544558aa10fdc962915f5b4839c7ef310a47/latex_paper/main.tex),
which has the expected table labels. The gate binds both test cohorts, configs,
checkpoints, histories, predictions, evaluation reports, and diagnostics to
their checksums.
