#!/usr/bin/env python3
"""Audit seed-44 repair support as soon as its frozen caches are complete.

This CPU-only watcher overlaps the audit with the primary/pressure-off GPU
campaign. The later action-replication queue verifies and reuses its output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


REPOSITORY = Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
AUDIT_SHA256 = "27b2ab40fa4756a928b55a8a048f258343c94ed13124ead00e7aa418ebfe164b"
RUNTIME = Path(".runtime/factor-consequence-20260928")
STUDY = RUNTIME / "grouped_full_consequence_v1"
AUDIT_SOURCE = RUNTIME / "audit_grouped_conditional_repair_support_v1.py"
OUTPUT = RUNTIME / "grouped_conditional_repair_support_seed44_v1.json"
WATCH = RUNTIME / "grouped_support_seed44_early_v1"
SEED43_AUDIT = RUNTIME / "grouped_conditional_repair_support_seed43_v1.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def verify_source(repository: Path) -> None:
    if repository != REPOSITORY:
        raise ValueError("Seed-44 audit watcher requires the H100 isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repository / AUDIT_SOURCE) != AUDIT_SHA256:
        raise ValueError("Seed-44 audit source or frozen checkout differs")


def cache_ready(repository: Path) -> bool:
    seed = repository / STUDY / "seed44"
    for split, expected in (("train", 10_000), ("val", 15_659)):
        directory = seed / f"cache_{split}" / split
        summary_path = directory / "summary.json"
        manifest_path = directory / "manifest.json"
        if not summary_path.exists() or not manifest_path.exists():
            return False
        summary = read_json(summary_path)
        if (summary.get("status") != "complete" or
                summary.get("rows") != expected or
                summary.get("manifest_sha256") != sha256(manifest_path)):
            raise ValueError(f"Seed-44 {split} cache completion differs")
    return True


def verify_output(repository: Path) -> dict:
    path = repository / OUTPUT
    value = read_json(path)
    seed = repository / STUDY / "seed44"
    if (value.get("status") != "complete" or
            value.get("source_commit") != SOURCE_COMMIT or
            value.get("analysis_source_sha256") != AUDIT_SHA256 or
            value.get("train_manifest_sha256") !=
            sha256(seed / "cache_train/train/manifest.json") or
            value.get("val_manifest_sha256") !=
            sha256(seed / "cache_val/val/manifest.json") or
            value.get("cohorts", {}).get("train_all", {}).get("rows") != 10_000 or
            value.get("cohorts", {}).get("val_all", {}).get("rows") != 15_659 or
            value.get("cohorts", {}).get("training_conflictWith", {}).get("rows") != 1000 or
            value.get("cohorts", {}).get("selection_event", {}).get("rows") != 7510):
        raise ValueError("Seed-44 support audit receipt or population differs")
    return {"sha256": sha256(path),
            "training_conflictWith": value["cohorts"]["training_conflictWith"]}


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    verify_source(repository)
    ready = cache_ready(repository)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "seed": 44,
                          "cache_ready": ready,
                          "existing_output": (repository / OUTPUT).exists()},
                         sort_keys=True), flush=True)
        return
    watch = repository / WATCH
    watch.mkdir(parents=True, exist_ok=True)
    lock = (watch / "watch.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = watch / "status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    state = {"status": "waiting_for_cache", "seed": 44,
             "source_commit": SOURCE_COMMIT,
             "watcher_source_sha256": sha256(Path(__file__).resolve()),
             "audit_source_sha256": AUDIT_SHA256,
             "started_at": now(), "updated_at": now()}
    write_json(status_path, state)
    began = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - began > args.wait_timeout_seconds:
                raise TimeoutError("Seed-44 frozen cache did not complete")
            primary = read_json(repository / STUDY / "release_h100_status_v1.json")
            if primary.get("status") == "failed":
                raise RuntimeError("Primary H100 release failed")
            if (primary.get("status") != "complete" and
                    not session_alive("grouped-full-h100-release")):
                raise RuntimeError("Primary H100 release session disappeared")
            time.sleep(args.poll_seconds)
            verify_source(repository)
            ready = cache_ready(repository)
            state.update(updated_at=now())
            write_json(status_path, state)
        while (not (repository / SEED43_AUDIT).exists() and
               session_alive("grouped-support-seed43")):
            if time.monotonic() - began > args.wait_timeout_seconds:
                raise TimeoutError("Seed-43 support audit did not finish")
            state.update(status="waiting_for_seed43_audit", updated_at=now())
            write_json(status_path, state)
            time.sleep(args.poll_seconds)
        if not (repository / OUTPUT).exists():
            state.update(status="running", updated_at=now())
            write_json(status_path, state)
            environment = os.environ.copy()
            environment.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                               OPENBLAS_NUM_THREADS="2")
            command = ["nice", "-n", "10", "taskset", "-c", "0,1",
                       str(repository / ".venv/bin/python"), "-u",
                       str(repository / AUDIT_SOURCE),
                       "--repository-root", str(repository),
                       "--study-root", str(repository / STUDY),
                       "--seed", "44", "--output", str(repository / OUTPUT)]
            with (watch / "audit.log").open("x") as stream:
                result = subprocess.run(command, cwd=repository, env=environment,
                                        stdout=stream, stderr=subprocess.STDOUT)
            (watch / "audit.exit").write_text(str(result.returncode) + "\n")
            if result.returncode:
                raise RuntimeError(f"Seed-44 audit exited {result.returncode}")
        receipt = verify_output(repository)
        state.update(status="complete", output_receipt=receipt,
                     completed_at=now(), updated_at=now())
        write_json(status_path, state)
        print(json.dumps({"status": "complete", "seed": 44,
                          "output_sha256": receipt["sha256"]}), flush=True)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(status_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--wait-timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.poll_seconds < 1 or arguments.wait_timeout_seconds < 1:
        parser.error("Poll interval and deadline must be positive")
    run(arguments)
