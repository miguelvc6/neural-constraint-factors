#!/usr/bin/env python3
"""Run explicitly selected, fresh diagnostic arms sequentially on one host."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_training_stability import ARMS

ENV = {"PYTHONPATH": "src", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
       "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def inside_root(relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a repository-relative path: {relative}")
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Path escapes this worktree: {relative}")
    return resolved


def source_commit():
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    if dirty.strip():
        raise ValueError("Commit tracked source changes before starting diagnostic trials")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def fresh_arm(plan, name):
    entry = plan["arms"][name]
    config_path = inside_root(entry["config"]["path"])
    if config_path.name != "config.json" or config_path.parent.parent != ROOT / "models":
        raise ValueError(f"Unexpected model directory for {name}: {config_path}")
    if digest(config_path) != entry["config"]["sha256"]:
        raise ValueError(f"Study configuration changed: {name}")
    if sorted(path.name for path in config_path.parent.iterdir()) != ["config.json"]:
        raise FileExistsError(f"Refusing existing training artifacts: {config_path.parent}")
    config = json.loads(config_path.read_text())
    if (config.get("diagnostic_study", {}).get("arm") != name
            or config["model_config"]["dataset_variant"] != plan["variant"]
            or config["training_config"].get("initialization_checkpoint") is not None):
        raise ValueError(f"Configuration is not a fresh arm of this diagnostic study: {name}")
    expected = [".venv/bin/python", "src/07_train.py", "--experiment-config", entry["config"]["path"]]
    if entry.get("train_command") != expected:
        raise ValueError(f"Unexpected training command in study plan: {name}")
    return config_path, [expected[0], "-u", *expected[1:]]


def completed_run(directory):
    marker = json.loads((directory / "training_complete.json").read_text())
    if marker.get("status") != "complete":
        raise ValueError("Trainer exited without a successful completion marker")
    for name in ("config.json", "checkpoint.pth", "training_history.json"):
        expected = marker["artifacts"][name]
        path = directory / name
        if path.stat().st_size != expected["size_bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Completed training artifact failed verification: {path}")
    return {key: marker[key] for key in ("best_epoch", "completed_epochs")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=".runtime/stability-20260918/study_plan.json")
    parser.add_argument("--host", required=True, help="Host label used for its exclusive worker lock and ledger")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), required=True,
                        help="Fresh arms to run, in exactly this order")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.host):
        parser.error("--host must be a simple label")
    if len(args.arms) != len(set(args.arms)):
        parser.error("--arms must not repeat an arm")
    os.chdir(ROOT)
    plan_path = inside_root(args.plan)
    plan = json.loads(plan_path.read_text())
    if (plan.get("schema_version") != 1 or plan.get("paper_result") is not False
            or plan.get("fresh_initialization") is not True):
        raise ValueError("Expected a freshly prepared diagnostic study plan")
    for name in args.arms:
        if name not in plan["arms"]:
            raise ValueError(f"Arm is absent from the study plan: {name}")
        fresh_arm(plan, name)
    sample = plan["sample_manifest"]
    if digest(inside_root(sample["path"])) != sample["sha256"]:
        raise ValueError("Study sample manifest changed")
    commit = source_commit()
    plan_hash = digest(plan_path)
    directory = plan_path.parent
    ledger_path = directory / f"{args.host}.json"
    logs = directory / "logs" / args.host
    logs.mkdir(parents=True, exist_ok=True)
    ledger = {"schema_version": 1, "host": args.host, "runner_pid": os.getpid(),
              "source_commit": commit, "plan_sha256": plan_hash, "arms": args.arms,
              "environment": ENV, "paper_result": False, "started_at": now(),
              "status": "starting", "jobs": {}}

    def heartbeat():
        ledger["updated_at"] = now()
        write(ledger_path, ledger)

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    with (directory / f"{args.host}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in [ledger_path, *(logs / f"{name}.log" for name in args.arms)]:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing existing diagnostic evidence: {path}")
        # Exclusive creation prevents implicit resume or overwriting prior evidence.
        with ledger_path.open("x") as handle:
            json.dump(ledger, handle)
        child = None
        job = None
        try:
            for name in args.arms:
                if source_commit() != commit or digest(plan_path) != plan_hash:
                    raise ValueError("Study plan or source commit changed during the queue")
                config_path, command = fresh_arm(plan, name)
                log_path = logs / f"{name}.log"
                job = {"status": "starting", "source_commit": commit,
                       "config_sha256": digest(config_path), "argv": command,
                       "log": str(log_path.relative_to(ROOT)), "started_at": now()}
                ledger["jobs"][name] = job
                ledger["status"] = "running"
                heartbeat()
                with log_path.open("x") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **ENV},
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True, pass_fds=(lock.fileno(),))
                    job.update(status="running", child_pid=child.pid)
                    heartbeat()
                    print(f"Started {name}, pid={child.pid}, log={job['log']}", flush=True)
                    while True:
                        try:
                            code = child.wait(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            heartbeat()
                    job.update(returncode=code, child_exited_at=now(), status="verifying" if code == 0 else "failed")
                    heartbeat()
                if code:
                    raise RuntimeError(f"{name} exited with code {code}; inspect {log_path}")
                if source_commit() != commit or digest(plan_path) != plan_hash:
                    raise ValueError("Study plan or source changed while the trainer was running")
                job.update(completed_run(config_path.parent))
                job.update(status="complete", completed_at=now())
                heartbeat()
                print(f"Completed {name}", flush=True)
                child = None
            ledger.update(status="complete", completed_at=now())
            heartbeat()
        except BaseException as exc:
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
            if job is not None and job["status"] != "complete":
                job.update(status="failed", error=str(exc), ended_at=now())
                if child is not None:
                    job.update(returncode=child.returncode, child_exited_at=now())
            ledger.update(status="failed", error=str(exc), ended_at=now())
            heartbeat()
            raise


if __name__ == "__main__":
    main()
