# Corrected experiments on A30 and H100

This procedure prepares and runs the corrected `bounded_identity_v2_minocc100`
five-model suite with one GPU queue on each host. The procedure is a historical
execution record. Preparation checks used separate `cuda_smoke_*` datasets and
run directories. For the completed manuscript studies, see the
[supplementary release guide](11_zenodo_release.md).

The historical launcher `scripts/launch_two_vm_campaign.sh` is available at
pre-cleanup commit `bcd54288`.

## Locations and frozen inputs

| Host | Checkout | Ownership |
| --- | --- | --- |
| `gpu-wu-a30` | `/home/mvazquez/fidelity-safety-gap-validator-work` | Source, final archive, B0/M1D/M1C, baselines and shared diagnostics |
| `gpu-wu-h100` | `/home/wucloud/fidelity-safety-gap-validator-work` | A1/G0 |

Use the same execution commit and `uv.lock` on both machines. The five canonical
v2 configs are now tracked through a narrow `.gitignore` exception. All model
outputs, credentials, `.runtime/`, and `incoming/` remain ignored. Install the
H100 environment with `uv sync --locked --group dev --python /usr/bin/python3`;
do not copy the A30 virtual environment.

The input allowlist is `input_paths` in `campaigns/corrected-v2.json`. It contains
the v2 processed graphs, complete v2 interim directory, its registry, hierarchy,
and the `identity_v1` provenance directory required by this generation. The
historical directory name is intentional. Raw source dumps, previous models,
and old graphs are not needed. Input manifests and hash-bound semantics code
must not be rewritten to accommodate a transfer.

The H100 exposes 64 CPUs but has an eight-core cgroup quota and a 128 GiB memory
limit. Its `/dev/shm` is only 64 MiB. Both hosts therefore use `num_workers=0`
and `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`. This preserves the same loader
ordering across hosts and avoids multiprocessing shared-memory queues. The
canonical batch sizes, seed 42, full validation, and ten-epoch cap are unchanged.

The H100 filesystem can refuse new files while `df` still reports free bytes.
During preparation, removing reconstructible uv cache entries restored file
creation and the input copy then completed. Keep package caches pruned, avoid
duplicating environments, and check actual file creation as well as free bytes.
Do not remove unrelated research data to solve a quota problem.

## Transfer channel

H100 initiates transfers using `.runtime/ssh/config` and the
`a30-experiments` alias. Its dedicated key is authorized on A30 with:

```text
restrict,command="/usr/bin/rrsync -no-del /home/mvazquez/fidelity-safety-gap-validator-work"
```

This grants rsync access inside this repository, with deletion disabled, and
does not grant an interactive shell. The A30 host key is pinned. The private key
stays on H100. Its SSH daemon uses a root-managed authorized-key file, so the
reverse direction is not used. A project-local rsync wrapper at
`.runtime/tools/rsync` uses Ubuntu's extracted rsync/libpopt binaries installed
under `/home/wucloud/.local/lib/fidelity-transfer` without sudo.

Pull generated inputs from the H100 checkout:

```bash
.runtime/tools/rsync -rlt --partial-dir=.rsync-partial \
  --files-from=.runtime/setup/input-paths.txt \
  -e 'ssh -F .runtime/ssh/config' a30-experiments: ./
```

Check exit status and compare SHA-256 inventories; a progress display reaching
100% does not establish success. Keep source deployment separate: use Git and
a bundle of the execution commit when GitHub has not yet received the branch.

## Durable queue

`campaigns/corrected-v2.json` contains all 33 jobs, dependencies, owners,
commands, and expected outputs, including collection and the SR S3 report.
Training runs first: A30 executes B0 → M1D → M1C, while H100 executes A1 → G0.
G0 waits for authenticated A1 completion. The measured candidate-model pilot
was CPU dominated and slower on the H100 VM, so the A30 receives two of the
three candidate models. The H100 retains the local frozen-proposal dependency.
Evaluation and model-specific sidecars stay with the host that owns the model.
A30 performs collection and the final cross-system gates.

Freeze the campaign **once on A30**, after committing and deploying the final
source and checking the production inputs:

```bash
.venv/bin/python scripts/two_vm_campaign.py prepare
```

It records the execution commit, tracked source hashes, all input hashes,
initial config hashes, environment policy, and exact job definitions in
`.runtime/campaigns/corrected-v2-20260917/manifest.json`. Copy this exact file to
the same relative location on H100 through the restricted transfer channel.
Never prepare independent manifests on the two machines. Preparation does not
launch an experiment. Review the queues with:

```bash
.venv/bin/python scripts/two_vm_campaign.py dry-run --host a30
.venv/bin/python scripts/two_vm_campaign.py dry-run --host h100
```

Start each queue from its own checkout when the experiment run is authorized:

```bash
# A30
bash scripts/launch_two_vm_campaign.sh a30
# H100
bash scripts/launch_two_vm_campaign.sh h100
```

The launcher verifies the GPU name and creates `fidelity-corrected-a30` or
`fidelity-corrected-h100` under tmux. SSH disconnection does not stop the queue.
It records the launcher exit status under the campaign's `launcher/` directory.
Do not run the old full sequential scheduler concurrently against these runs.

Inspect progress:

```bash
.venv/bin/python scripts/two_vm_campaign.py status
tmux attach -t fidelity-corrected-a30   # or fidelity-corrected-h100
```

The local ledger is `<host>.json`; H100 publishes its status to
`incoming/<campaign>/h100-status/h100.json` on A30, including a heartbeat during
long jobs. Each attempt has distinct stdout/stderr and telemetry logs under
`logs/<host>/` within the campaign. Telemetry samples process RSS/CPU, GPU
utilization and memory, cgroup counters, and shared memory. Cgroup peak counters
can include earlier unrelated work; use per-process samples and trainer memory
reports when interpreting the pilot.

GPU and per-run advisory locks prevent duplicate workers. The child process
inherits those locks, so a worker crash cannot release a still-running trainer.
The runner checks successful exit and expected output identities, and records
their hashes. An existing `checkpoint.pth` alone never completes a job.
Failures block dependent work. A30 waits for the verified H100 bundle and stops
if a failed peer status arrives.

## Training recovery

Both trainers support `--resume`. After each complete epoch they atomically save
`checkpoint.recovery.pth`, containing the current model, optimizer, scheduler,
Python/NumPy/Torch/CUDA random state, training history, selected best weights,
and stopping state. The GNN also preserves dynamic constraint weights.
`checkpoint.recovery.json` identifies its checksum and progress. Recovery
files are separate from the selected scientific `checkpoint.pth`.

Recovery validates code, effective config, data/proposal provenance, and runtime
identity. Resume on the original host and GPU type with the same environment;
moving unfinished optimizer state between GPU types is intentionally rejected.
The supported reproducible loader policy uses zero workers. A crash during an
epoch repeats that epoch from its last completed boundary. If no recovery file
exists, the job starts from its original seed. Completed runs additionally have
`training_complete.json`, bound to their effective config, checkpoint and history.

After fixing the cause of a failed job, relaunch the same host queue. It verifies
completed output hashes, skips completed jobs, and adds `--resume` to interrupted
training with a recovery checkpoint. Never delete recovery files merely to get
past a mismatch: changed scientific inputs require a new campaign/run namespace.
`--stop-after-epoch N` deliberately saves and exits 75 for integration tests.

## Result collection and acceptance

When H100 finishes its jobs, it creates a stable bundle of both complete
run directories and the host ledger/logs. The bundle includes selected and
recovery checkpoints, resolved configs, histories, predictions/manifests, both
cohort evaluations, H2/oracle files, membership and deletion reports. Files are
hashed before transfer. Rsync publishes `bundle.json` last, after the contents
arrive in `incoming/<campaign>/h100-bundle/` on A30.

A30 verifies every byte and the source/campaign identity, refuses a destination
containing earlier results, archives its initial config-only directory, and
promotes each run by a same-filesystem rename. A progress journal makes this
restartable. The collection receipt is `collection.json`. H100 retains its
copy; do not delete it until archive acceptance and a separate durable backup.
No weights are averaged and no full model is retrained merely to collect it.

The S3 reporting step authenticates G0's frozen A1 proposal against the A1 oracle
and G0 membership audit. It verifies population, candidate policy and event
identities, then applies the same safe/non-vacuous predicates to G0's selected
per-row events. Output: `evaluations/oracle/sr_selection_summary.json` in G0.

Final artifact gates run on A30 after all producers and collection:

```bash
.venv/bin/python scripts/check_corrected_paper_readiness.py \
  --variant bounded_identity_v2_minocc100 --verify-graph-checksums
.venv/bin/python scripts/validate_regenerated_suite.py \
  --variant bounded_identity_v2_minocc100
```

These gates were designed to authenticate 18 system/cohort evaluations and
required diagnostics. The optional manuscript checks used
`--paper latex_paper/main.tex` and `--require-paper` with the
[earlier draft](https://github.com/miguelvc6/fidelity-safety-gap-validator-work/blob/c5d2544558aa10fdc962915f5b4839c7ef310a47/latex_paper/main.tex)
and its CTM and factor-message table labels. The H2 post-gold probe remained
partial.

## Preparation checks

```bash
.venv/bin/python src/10_scheduler.py --paper-suite --preflight-only
.venv/bin/pytest -q tests
.venv/bin/python scripts/smoke_paper_suite.py \
  --variant cuda_smoke_<host>_<date>_minocc100 \
  --train-rows 1024 --val-rows 256 --tail-count 8 --output .runtime/pilot-<host>
.venv/bin/python scripts/check_training_recovery.py
```

The larger smoke sample retains frozen vocabulary and full architecture/batches,
all available families, random rows, and the largest factor sets/neighborhoods.
Its results test integration and memory, not statistical quality or full-suite
runtime. `check_training_recovery.py` runs real 07/08 CLIs on a separate tiny CPU
sample, compares uninterrupted versus stopped/resumed three-epoch training,
and checks both selected and last weights. The CPU test permits exact equality;
GPU smoke checks separately exercise production CUDA training and artifacts.
