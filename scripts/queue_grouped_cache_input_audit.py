#!/usr/bin/env python3
"""Run the receipt-bound seed-42 cache collision audit after GPU work ends."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
AUDIT_SHA256 = "7299155245c42e220acfe7f5c56d12f9d96f5b2d4c04eca87db6a322e6b83df9"
JOBS = ("cache_train", "cache_val", "head_a1", "head_b0",
        "joint_a1", "joint_b0", "replay_all", "compare")
EXPECTED_ROWS = {"train": 10000, "val": 15659}
REPO = Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
STUDY = Path(".runtime/factor-consequence-20260928")
FULL = STUDY / "grouped_full_consequence_v1"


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
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def runner_complete(repo: Path) -> bool:
    ledger_path = repo / FULL / "runner/a30-seed42.json"
    if not ledger_path.is_file():
        return False
    ledger = read_json(ledger_path)
    if (ledger.get("source_commit") != SOURCE_COMMIT or
            ledger.get("host") != "a30-seed42"):
        raise ValueError("Unexpected seed-42 runner provenance")
    if ledger.get("status") == "failed":
        raise RuntimeError(f"Seed-42 full runner failed: {ledger.get('error')}")
    if ledger.get("status") != "complete":
        if subprocess.run(["tmux", "has-session", "-t", "grouped-full-a30-release"],
                          capture_output=True).returncode:
            raise RuntimeError("A30 full-release session disappeared while runner is incomplete")
        return False
    plan = repo / FULL / "plans/a30_seed42.json"
    if (ledger.get("plan_sha256") != sha256(plan) or
            set(ledger.get("jobs", {})) != set(JOBS) or
            any(ledger["jobs"][name].get("status") != "complete" for name in JOBS)):
        raise ValueError("Completed seed-42 runner lacks the frozen eight-job receipt")
    return True


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if repo != REPO:
        raise ValueError("This watcher is bound to the isolated A30 checkout")
    audit = repo / STUDY / "audit_grouped_cache_input_collisions_v1.py"
    if sha256(audit) != AUDIT_SHA256:
        raise ValueError("Grouped collision audit source differs")
    done = runner_complete(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "runner_complete": done},
                         sort_keys=True), flush=True)
        return
    root = repo / FULL / "seed42"
    status_path = root / "cache_collision_audit_queue_status_v1.json"
    output = root / "cache_collision_audit_v1.json"
    lock = (root / "cache_collision_audit_queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if status_path.exists() or output.exists():
        raise FileExistsError("Seed-42 collision audit has already been queued")
    status = {"status": "waiting_for_runner", "source_commit": SOURCE_COMMIT,
              "audit_sha256": AUDIT_SHA256, "updated_at": now()}
    write_json(status_path, status)
    started = time.monotonic()
    try:
        while not done:
            if time.monotonic() - started > args.timeout_seconds:
                raise TimeoutError("Seed-42 runner did not finish")
            time.sleep(args.poll_seconds)
            done = runner_complete(repo)
            status["updated_at"] = now()
            write_json(status_path, status)
        status.update(status="running", updated_at=now())
        write_json(status_path, status)
        cache = root / "cache_train"
        # Both roots must have exactly the same extraction contract.
        if read_json(cache / "manifest.json") != read_json(root / "cache_val/manifest.json"):
            raise ValueError("Train/validation cache contracts differ")
        # The runner puts train and val in separate roots. A read-only symlink
        # view lets the shared audit verify both without copying large caches.
        view = root / "cache_collision_audit_view_v1"
        view.mkdir(exist_ok=False)
        (view / "train").symlink_to(cache / "train", target_is_directory=True)
        (view / "val").symlink_to(root / "cache_val/val", target_is_directory=True)
        (view / "manifest.json").symlink_to(cache / "manifest.json")
        command = [str(repo / ".venv/bin/python"), str(audit),
                   "--repository-root", str(repo),
                   "--cache-directory", str(view), "--output", str(output)]
        log = root / "cache_collision_audit_queue_v1.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=repo, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Collision audit returned {result.returncode}: {log}")
        artifact = read_json(output)
        if (artifact.get("status") != "complete" or
                artifact.get("source_sha256") != AUDIT_SHA256 or
                artifact.get("rows_by_split") != EXPECTED_ROWS):
            raise ValueError("Completed collision audit differs from the seed-42 contract")
        status.update(status="complete", output_sha256=sha256(output),
                      completed_at=now(), updated_at=now())
        write_json(status_path, status)
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__,
                      error=str(error), updated_at=now())
        write_json(status_path, status)
        raise


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=1209600)
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Wait times must be positive")
    return args


if __name__ == "__main__":
    run(parser())
