# Corrected paper-suite execution readiness — 2026-09-17

The repository is ready to launch the corrected full training/evaluation suite
on the available NVIDIA A30. Full paper experiments have **not** been run.
The execution evidence below comes from isolated one-epoch integration runs;
existing manuscript measurements still require replacement after full training.

The numbered CUDA smoke logs are archived at pre-cleanup commit `bcd54288`.

## Fixes

- The scheduler now selects the five `bounded_identity_v2_minocc100` configs,
  trains Direct--Passive along with the other models, and uses the corrected
  Direct--Factor proposal for Candidate--SR. It no longer restores an archived
  passive checkpoint or imports legacy SR prediction JSON.
- Every learned system and all four baselines run on both core `test` and
  broader `test_verified`. SR predictions are regenerated and authenticated
  separately for each split. Required diagnostics and final acceptance are
  part of the same ordered plan.
- Preflight reads population sizes from the authenticated manifest, requires
  full core validation, and checks row/shard bytes, generation source hashes,
  encoder, output masks, registry, hierarchy, graph contracts and all eleven
  exhaustive core acceptance conditions. Training-cohort graph bindings also
  reject sample checkpoints that happen to share the full frozen vocabulary.
- Readiness now uses semantic grounding for fidelity, including role/constant
  aliases, malformed requests and unexpressible historical targets. It checks
  core and unexpressible strata, and binds both cohorts' configs, checkpoints,
  histories, predictions, metrics and diagnostic reports to current files.
- Label reconstruction uses raw historical edits with the identity evaluator.
  Benchmark diagnostics consume the completed generation audits instead of
  archived population constants. Candidate-membership auditing loads the
  identity encoder and authenticates source/order/registry/graph provenance.
- The deletion-degeneracy diagnostic now passes output role references for
  Delete-Focus. Previously it passed semantic IDs as decoder classes, which
  could incorrectly make the reference deletion unresolved. Its metrics must
  now match the independently evaluated Delete-Focus baseline.

These are execution, provenance and reporting fixes. Validator semantics, V1,
and the final full dataset did not change; no dataset regeneration was needed.
The ignored ranks/qualifiers/multiplicity/snak issue remains outside scope.

## CUDA and integration evidence

The installed environment uses PyTorch **2.10.0+cu128**. The
[hardware record](training_readiness_2026-09-17/gpu.csv) reports an **NVIDIA A30,
24,576 MiB, compute capability 8.0**, driver **595.71.05**. A CUDA matrix multiply,
BF16 support and the CUDA-specific regression tests passed. GPU execution uses
the host device-access path: the Codex filesystem sandbox hides `/dev/nvidia*`.
No replacement driver or PyTorch installation was necessary. The scheduler now
requires a CUDA compute probe unless `--allow-cpu` is explicitly requested.

[Full-data preflight](training_readiness_2026-09-17/preflight.log) passed for all
five configs and both test cohorts. It authenticated the unchanged full
population: **854,576 train, 183,149 validation, 183,214 core test, 198,757 broader
test**, and all **2,450 stored graph shards**. The exhaustive 100% historical-edit
study remains in [Section 14](bounded_validator_identity_and_dataset_decisions.md#14-approved-implementation-amendment-and-exhaustive-acceptance-study).

The reusable [integration script](../scripts/smoke_paper_suite.py) created the
separate `cuda_smoke_20260917_minocc100` generation with **256 train, 64 validation,
20 core test**, and **10 unexpressible rows in each held-out split**. It covered
all ten core constraint families and retained the complete frozen interner,
output vocabulary, model architectures, objectives and configured batch sizes.
All five systems trained one epoch and reloaded their saved checkpoints through
the production evaluation CLI. Both test cohorts and all four baselines completed.

| System | Training | Checkpoint reload + both evaluations | Sampled peak allocated GPU memory |
|---|---|---|---:|
| Direct--Passive | Passed | Passed | 0.85 GiB |
| Direct--Factor | Passed | Passed | 4.42 GiB |
| Candidate--C | Passed | Passed | 4.95 GiB |
| Candidate--DP | Passed | Passed | 4.47 GiB |
| Candidate--SR | Passed | Passed | Not logged by its trainer |

The [command ledger](training_readiness_2026-09-17/cuda_integration.json) records
**29 successful CLI steps** and their logs, taking approximately 20.6 minutes
excluding initial sample preparation and final artifact verification. Training
retained configured batches of 256 for the four GNNs and 64 for SR; streaming
workers can receive smaller final batches in this sample. These memory figures
do not certify worst-case full-population batch memory or training throughput.

The [artifact validation](training_readiness_2026-09-17/cuda_artifact_validation.json)
passed for **all 18 system/cohort evaluations** using the production readiness
checks, with only the explicitly sampled cohort and one-epoch expectations.
All eleven core acceptance conditions were independently rechecked on the
**340 sampled core rows**, with zero failures. The historical label audit had
zero mismatches on those same rows. SR candidate membership was **20/20** with
no gold injection, and its Delete-Focus diagnostic reproduced the baseline's
metrics exactly. H2 pressure interventions and candidate oracles completed for
all three applicable models. H2 still explicitly reports its unsupported
post-gold diagnostic as `partial`; the four required pressure variants passed.

## Regression evidence and remaining execution

[Regression tests with GPU access](training_readiness_2026-09-17/pytest_cuda.log):
**335 passed, 3 skipped**. The three skipped tests are opt-in full-population
acceptance scans, already executed in the preceding exhaustive study. The CUDA
and multiprocessing checks ran. New tests cover complete suite planning,
per-split SR replay, every-row acceptance gates, stale data/shards/checkpoints,
training-cohort isolation, semantic fidelity/strata, and identity-aware deletion
diagnostics. Compilation and `git diff --check` also passed.

The complete [scheduler plan](training_readiness_2026-09-17/scheduler_plan.tsv)
and [execution guide](../docs-technical/00_training_and_evaluation_execution_plan.md)
are current. Launch the full suite with host NVIDIA device access:

```bash
.venv/bin/python src/10_scheduler.py --paper-suite
```

Full convergence, final model quality, full-population candidate coverage,
worst-case resource use and corrected paper numbers remain to be measured by
that run. Smoke checkpoints and metrics are isolated from the canonical paper
runs and do not satisfy the full-population acceptance gate.
