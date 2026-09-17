# Constraint Factors

Executable constraint factors for neuro-symbolic knowledge-graph repair.

This repository accompanies *The Fidelity--Safety Gap in Neural Wikidata
Constraint Repair*. It studies whether explicitly representing local constraints
helps a repair model reproduce curator edits, and whether that historical
fidelity translates into safe symbolic outcomes.

## Paper systems

The reported learned systems are:

| Paper name | Internal run prefix | Role |
| --- | --- | --- |
| Direct--Passive GNN | `b0_eswc_reproduction` | neural GNN with passive constraint context |
| Direct--Factor GNN | `a1_factorized_imitation_compact_grouped` | direct prediction with executable factors |
| Candidate--C | `m1c_safe_factor_chooser_compact_grouped` | learned candidate chooser |
| Candidate--DP | `m1d_safe_factor_direct_compact_grouped` | direct candidate scoring with safety losses |
| Candidate--SR | `g0_globalfix_reference_v2` | learned satisfaction reranker |

The paper also evaluates four deterministic baselines. The internal prefixes
are kept for artifact compatibility; the paper uses only the reader-facing
names above.

## Installation

Requirements are Python 3.12 and [uv](https://docs.astral.sh/uv/). The paper-suite
runner requires CUDA by default. The current environment supports the NVIDIA
A30 through its installed CUDA-enabled PyTorch; GPU processes need access to
the host's NVIDIA devices.

```bash
uv sync --group dev --python 3.12
```

## Symbolic pipeline smoke run

The self-contained smoke fixture exercises label generation and factorized
graph construction without consulting live Wikidata:

```bash
uv run python tests/smoke_validator_v2_pipeline.py
```

## Corrected dataset and experiment suite

The corrected generation is `bounded_identity_v2_minocc100`, with lossless
semantic identity, validator semantics version 4, `node_id` graph features,
and a fixed Wikidata class hierarchy cut off at 2018-07-01. Its core contains
verified historical fixes whose complete edits are expressible by the frozen
six-slot decoder. Use the entire eligible training split without further sampling.
Large generated inputs and checkpoints are intentionally not stored in Git.

Follow the [identity generation guide](docs-technical/14_identity_generation.md)
to rebuild authenticated sources, fit the training-only output vocabulary,
generate rows and both graph representations, and run exhaustive acceptance
checks. Then prepare the five comparison configurations:

```bash
PYTHONPATH=src uv run python scripts/make_experiment_configs.py --variant bounded_identity_v2_minocc100 --encoding node_id
.venv/bin/python src/10_scheduler.py --paper-suite --dry-run
.venv/bin/python src/10_scheduler.py --paper-suite --preflight-only
.venv/bin/python src/10_scheduler.py --paper-suite
```

All five comparisons require fresh training, including Direct--Passive, whose
input topology changed with the identity correction. The current templates use
seed 42; full corrected model experiments remain pending. Short CUDA integration
checks are documented in the [readiness report](reports/training_readiness_2026-09-17.md).
Table 1 and the methods
describe the corrected contract, while existing empirical values are explicitly
marked as predating it. See the [semantic changes](reports/symbolic_validator_semantics_changes.md)
and [generation results](reports/identity_generation_summary.md).

For individual training, evaluation, replay, and diagnostic commands, see the
[execution guide](docs-technical/00_training_and_evaluation_execution_plan.md)
and [evaluation artifact guide](docs-technical/09_corrected_evaluation.md).

## Repository layout

- `src/`: pipeline, model training, and evaluation entry points
- `src/modules/`: reusable graph, model, and symbolic-evaluation components
- `scripts/`: configuration, audit, and readiness utilities
- `tests/`: unit, regression, and paper-surface checks
- `latex_paper/`: submission source and rendered paper
- `models/`: allowlisted configurations and evaluation results
- `docs-conceptual/`: research framing and evaluation rationale
- `docs-technical/`: implementation and operating procedures

Raw/interim data, processed graphs, checkpoints, logs, notebooks, and local run
commands are ignored by Git.

## Validation

```bash
uv run pytest -q
uv run python -m compileall -q src scripts
```

The readiness gate additionally reaggregates reported metrics from prediction
artifacts, checks provenance, and verifies that the LaTeX result tables match
the allowlisted outputs.

## Paper and citation

The paper source is [latex_paper/main.tex](latex_paper/main.tex). The corrected
source has not yet been rendered to PDF. Citation metadata is provided in
[CITATION.cff](CITATION.cff).

## Licensing

Software is licensed under the MIT License. Author-created paper text and
figures, evaluation results, processed annotations, prediction artifacts, and
model weights are licensed under CC BY 4.0. Upstream data and third-party files
retain their own terms. See [LICENSES/README.md](LICENSES/README.md).
