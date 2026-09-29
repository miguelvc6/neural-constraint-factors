#!/usr/bin/env python3
"""Continue the frozen grouped B0 or A1 seed roster on one VM."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_commit(repo: Path, expected: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                     text=True).strip()
    if actual != expected:
        raise ValueError(f"Training checkout moved: {actual} != {expected}")


def verify_completion(repo: Path, config_path: Path, identity: dict) -> dict:
    run_dir = config_path.parent
    receipt = json.loads((run_dir / "training_complete.json").read_text())
    if (receipt.get("status") != "complete" or receipt.get("schema_version") != 1
            or receipt.get("completed_epochs", 0) < 1):
        raise ValueError(f"Training did not finish with a valid receipt: {run_dir}")
    required = {"checkpoint.pth", "config.json", "training_history.json"}
    if set(receipt["artifacts"]) != required:
        raise ValueError(f"Training receipt artifact list differs: {run_dir}")
    for name, item in receipt["artifacts"].items():
        path = run_dir / name
        if path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Training receipt artifact differs: {path}")
    config = json.loads(config_path.read_text())
    if config.get("identity_contract") != identity:
        raise ValueError(f"Completed config lost grouped semantic identity: {config_path}")
    return receipt


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    study = repo / ".runtime/factor-consequence-20260928/grouped_parent_plan_v1"
    system = args.system.upper()
    if system not in {"B0", "A1"}:
        raise ValueError("System must be B0 or A1")
    host = args.host.lower()
    if host not in {"a30", "h100"}:
        raise ValueError("Host must be a30 or h100")
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if not seeds or len(seeds) != len(set(seeds)) or seeds[0] != 42:
        raise ValueError("Queue must start with frozen seed 42 and contain distinct seeds")
    status_path = study / f"queue_{system.lower()}_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "verifying",
                             "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        checked_commit(repo, args.expected_commit)
        plan_path = study / "plan.json"
        plan = json.loads(plan_path.read_text())
        prepared = json.loads((study / "prepared_manifest.json").read_text())
        if prepared["plan_sha256"] != sha256(plan_path):
            raise ValueError("Prepared config snapshots belong to another plan")
        if tuple(plan["seeds"]) != seeds or plan["confirmation_rows_used"] != 0:
            raise ValueError("Queue seeds or confirmation scope differ from frozen plan")
        identity = json.loads((repo / "data/interim" / plan["variant"]
                               / "identity_contract.json").read_text())
        if sha256(repo / "data/interim" / plan["variant"] / "identity_contract.json") != (
                plan["identity_contract_sha256"]):
            raise ValueError("Grouped identity contract changed")
        for seed in seeds:
            key = f"{system}:{seed}"
            item = plan["runs"][key]
            if item["host_initial_assignment"] != host:
                raise ValueError(f"Unexpected host assignment for {key}")
            snapshot = prepared["configs"][key]
            path = repo / snapshot["snapshot"]
            if snapshot["sha256"] != item["sha256"] or sha256(path) != item["sha256"]:
                raise ValueError(f"Prepared config snapshot changed for {key}")
        deadline = time.monotonic() + args.timeout_seconds
        receipts = {}
        for seed in seeds:
            checked_commit(repo, args.expected_commit)
            key = f"{system}:{seed}"
            config_path = repo / plan["runs"][key]["config"]
            log_path = study / f"{system.lower()}_seed{seed}.log"
            exit_path = study / f"{system.lower()}_seed{seed}.exit"
            if seed == 42:
                write_json(status_path, {"status": "waiting_for_existing_seed42",
                                         "system": system, "host": host,
                                         "updated_at": datetime.now(timezone.utc).isoformat()})
                while not exit_path.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Existing seed-42 run exceeded queue wait deadline")
                    session = subprocess.run(["tmux", "has-session", "-t", args.initial_session],
                                             capture_output=True)
                    if session.returncode:
                        time.sleep(2)
                        if not exit_path.exists():
                            raise RuntimeError("Seed-42 tmux session vanished without an exit receipt")
                    time.sleep(60)
            else:
                if any(path.exists() for path in (log_path, exit_path,
                                                   config_path.parent / "checkpoint.pth")):
                    raise FileExistsError(f"Unfinished or existing seed run: {key}")
                if sha256(config_path) != plan["runs"][key]["sha256"]:
                    raise ValueError(f"Frozen config changed before launch: {key}")
                write_json(status_path, {"status": "running", "system": system,
                                         "seed": seed, "host": host,
                                         "updated_at": datetime.now(timezone.utc).isoformat()})
                command = [str(repo / ".venv/bin/python"), "src/07_train.py",
                           "--experiment-config", str(config_path.relative_to(repo))]
                environment = os.environ.copy()
                environment["PYTHONPATH"] = "src"
                with log_path.open("x") as log:
                    result = subprocess.run(command, cwd=repo, env=environment,
                                            stdout=log, stderr=subprocess.STDOUT)
                exit_path.write_text(str(result.returncode) + "\n")
            code = int(exit_path.read_text().strip())
            if code:
                raise RuntimeError(f"{key} returned exit code {code}; inspect {log_path}")
            receipt = verify_completion(repo, config_path, identity)
            receipts[key] = {"completed_epochs": receipt["completed_epochs"],
                             "best_epoch": receipt["best_epoch"],
                             "checkpoint_sha256": receipt["artifacts"]["checkpoint.pth"]["sha256"]}
            write_json(status_path, {"status": "seed_complete", "system": system,
                                     "seed": seed, "host": host, "receipts": receipts,
                                     "updated_at": datetime.now(timezone.utc).isoformat()})
        write_json(status_path, {"status": "complete", "system": system,
                                 "host": host, "receipts": receipts,
                                 "completed_at": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"status": "complete", "system": system,
                          "seeds": list(seeds)}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "system": system,
                                 "host": host, "error_type": type(error).__name__,
                                 "error": str(error),
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--system", required=True)
    result.add_argument("--host", required=True)
    result.add_argument("--initial-session", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--seeds", default="42,43,44")
    result.add_argument("--timeout-seconds", type=int, default=604800)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
