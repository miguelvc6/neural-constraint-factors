#!/usr/bin/env python3
"""Collect H100 derangement heads and replay all three on A30 after completion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


RECEIPT_FILES = {"summary_sha256": "summary.json",
                 "best_checkpoint_sha256": "best.pt",
                 "validation_rows_sha256": "validation_rows.jsonl"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def completion(path: Path) -> dict | None:
    receipt = path / "status.json"
    if not receipt.exists():
        return None
    status = json.loads(receipt.read_text())
    if status.get("status") == "failed":
        raise RuntimeError(f"Training failed at {path}: {status}")
    if status.get("status") != "complete":
        return None
    for field, name in RECEIPT_FILES.items():
        file = path / name
        if not file.exists() or sha256(file) != status.get(field):
            return None
    for name in ("config.json", "training_statistics.pt", "learning_curve.json"):
        if not (path / name).exists():
            return None
    return status


def wait_for(paths: list[Path], deadline: float, poll_seconds: int) -> list[dict]:
    while True:
        results = [completion(path) for path in paths]
        if all(result is not None for result in results):
            return results
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for completed ablation seeds: {paths}")
        print(json.dumps({"status": "waiting", "ready": sum(result is not None for result in results),
                          "total": len(paths), "at": datetime.now(timezone.utc).isoformat()}), flush=True)
        time.sleep(poll_seconds)


def export(study: Path, repo: Path, deadline: float, poll_seconds: int) -> dict:
    seed_paths = [study / "derangement_ablation_v1" / f"a1-seed{seed}" for seed in (43, 44)]
    statuses = wait_for(seed_paths, deadline, poll_seconds)
    rsync = repo / ".runtime/tools/rsync"
    ssh_config = repo / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted H100-to-A30 rsync channel is absent")
    destination_root = ".runtime/factor-consequence-20260928/derangement_ablation_v1"
    for seed, path in zip((43, 44), seed_paths):
        source = str(path) + "/"
        target = f"a30-experiments:{destination_root}/a1-seed{seed}/"
        common = [str(rsync), "-rlt", "--partial-dir=.rsync-partial",
                  "-e", f"ssh -F {ssh_config}"]
        subprocess.run([*common, "--exclude=status.json", source, target], cwd=repo, check=True)
        subprocess.run([*common, str(path / "status.json"), target], cwd=repo, check=True)
        print(json.dumps({"exported_seed": seed, "target": target}), flush=True)
    return {"exported_seeds": [43, 44],
            "best_checkpoint_sha256": {str(seed): status["best_checkpoint_sha256"]
                                       for seed, status in zip((43, 44), statuses)},
            "destination": destination_root}


def evaluate(study: Path, repo: Path, deadline: float, poll_seconds: int) -> dict:
    seed_paths = [study / "derangement_ablation_v1" / f"a1-seed{seed}" for seed in (42, 43, 44)]
    statuses = wait_for(seed_paths, deadline, poll_seconds)
    output = study / "derangement_ablation_v1" / "common_device_repairability_v1"
    script = study / "evaluate_factor_state_derangement_ablation_v1.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    command = [sys.executable, str(script), "--study-root", str(study),
               "--baseline-dir", "conflictwith_repairability_heads96_v1",
               "--repairability-script", "probe_conflictwith_repairability_v1.py",
               "--ablation-wrapper", "train_factor_state_derangement_ablation_v1.py",
               "--output-dir", str(output)]
    subprocess.run(command, cwd=repo, check=True)
    result = completion_evaluation(output)
    return {"evaluated_seeds": [42, 43, 44],
            "head_best_sha256": {str(seed): status["best_checkpoint_sha256"]
                                 for seed, status in zip((42, 43, 44), statuses)},
            "result_dir": str(output), "result_summary_sha256": result["summary_sha256"]}


def completion_evaluation(path: Path) -> dict:
    status = json.loads((path / "status.json").read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"Common-device evaluation failed: {status}")
    for field, name in (("summary_sha256", "summary.json"),
                        ("rows_sha256", "rows.jsonl")):
        if sha256(path / name) != status[field]:
            raise ValueError(f"Common-device evaluation hash mismatch: {name}")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("export", "evaluate"), required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=14400)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.timeout_seconds < 60 or not 5 <= args.poll_seconds <= 300:
        raise ValueError("Invalid coordinator timeout or polling interval")
    study = args.study_root.resolve()
    repo = study.parents[1]
    if repo.name != "fidelity-safety-gap-validator-work":
        raise ValueError(f"Unexpected repository root: {repo}")
    receipt = study / "derangement_ablation_v1" / f"{args.mode}_coordinator_status.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    write_json(receipt, {"status": "running", "mode": args.mode,
                         "started_at": datetime.now(timezone.utc).isoformat(),
                         "source_sha256": sha256(Path(__file__).resolve())})
    deadline = time.monotonic() + args.timeout_seconds
    try:
        details = (export(study, repo, deadline, args.poll_seconds)
                   if args.mode == "export" else evaluate(study, repo, deadline, args.poll_seconds))
        write_json(receipt, {"status": "complete", "mode": args.mode,
                             "completed_at": datetime.now(timezone.utc).isoformat(),
                             "source_sha256": sha256(Path(__file__).resolve()), **details})
        print(json.dumps({"status": "complete", "mode": args.mode, **details}), flush=True)
    except Exception as error:
        write_json(receipt, {"status": "failed", "mode": args.mode,
                             "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
