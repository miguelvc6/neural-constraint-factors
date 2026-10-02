#!/usr/bin/env python3
"""Resume the pressure control after its descriptive-metadata comparison error.

Running scientific jobs are never changed. Once the original queue stops at
the known comparison error, preserve its plan and ledger, verify all completed
artifacts, and bind a comparison-only source correction. The unchanged runner
skips authenticated training/replay jobs and records a new comparison attempt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


RUNTIME = Path(".runtime/factor-consequence-20260928")
OFF = RUNTIME / "grouped_pressure_off_consequence_v1"
QUEUE_SOURCE = RUNTIME / "queue_grouped_pressure_off_consequence_v1.py"
QUEUE_SHA256 = "b376c304baa95f478a3b626237197c151858ddaf303c1c36cabf717c20b2ff32"
OLD_COMPARISON = RUNTIME / "compare_grouped_pressure_control_v1.py"
NEW_COMPARISON = RUNTIME / "compare_grouped_pressure_control_v2.py"
NEW_SHA256 = "4d10273cfdb65fc92872a1904598b6c0eccae4aadb755bfb8a3f97394a54d0c9"
RUNNER = Path("scripts/run_factor_consequence_pilot.py")
RUNNER_SHA256 = "a51c9572bffb328686977034d5e04472c8f6f315b5cb304eec0562b3040d26e8"
KNOWN_ERROR = "Pressure parents differ beyond the residual pathway"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def repaired_plan(plan: dict) -> dict:
    result = deepcopy(plan)
    compare = [job for job in result["jobs"] if job["id"] == "compare"]
    if len(compare) != 1 or compare[0]["argv"][1] != str(OLD_COMPARISON):
        raise ValueError("Recovery requires the original comparison command")
    compare[0]["argv"][1] = str(NEW_COMPARISON)
    result["source_files"][str(NEW_COMPARISON)] = NEW_SHA256
    return result


def verify_plan_sources(repo: Path, plan: dict, runner) -> None:
    for relative, expected in plan["source_files"].items():
        if runner.sha256(runner.safe_path(repo, relative)) != expected:
            raise ValueError(f"Original plan source differs: {relative}")


def recover_seed(repo: Path, host: str, seed: int, queue, runner) -> Path:
    plan_path = repo / OFF / "plans" / f"{host}_seed{seed}.json"
    ledger_path = repo / OFF / "runner" / f"{host}-seed{seed}.json"
    archive = repo / OFF / "comparison_recovery_v2" / f"seed{seed}"
    if archive.exists():
        raise FileExistsError("Recovery was already attempted; inspect its receipts")
    plan = queue.read_json(plan_path) if plan_path.exists() else queue.build_plan(repo, host, seed)
    verify_plan_sources(repo, plan, runner)
    revised = repaired_plan(plan)
    ledger = None
    if ledger_path.exists():
        ledger = queue.read_json(ledger_path)
        if (ledger.get("status") != "failed" or ledger.get("active_job") != "compare" or
                ledger.get("plan_sha256") != runner.sha256(plan_path) or
                set(ledger["jobs"]) != set(queue.JOB_NAMES) or
                ledger["jobs"]["compare"].get("status") != "failed"):
            raise ValueError("Runner did not stop at the known final comparison")
        failed_log = repo / ledger["jobs"]["compare"]["log"]
        if KNOWN_ERROR not in failed_log.read_text():
            raise ValueError("Comparison failed for a different reason")
        for job in plan["jobs"]:
            record = ledger["jobs"][job["id"]]
            if runner.process_may_be_alive(record):
                raise RuntimeError("An original child is still alive")
            if record.get("specification") != job:
                raise ValueError("Original job specification differs")
            if job["id"] != "compare":
                if record.get("status") != "complete":
                    raise ValueError("An earlier scientific job did not complete")
                runner.verify_receipts(repo, record["artifacts"])
    elif plan_path.exists():
        raise ValueError("An existing seed plan has no runner ledger")
    archive.mkdir(parents=True)
    queue.write_json(archive / "original_plan.json", plan)
    if ledger is not None:
        shutil.copy2(ledger_path, archive / "failed_ledger.json")
        shutil.copy2(failed_log, archive / "failed_comparison.log")
    queue.write_json(archive / "manifest.json", {
        "stage": "pressure_comparison_descriptive_metadata_recovery",
        "created_at": queue.now(), "seed": seed,
        "original_plan_sha256": runner.sha256(archive / "original_plan.json"),
        "original_ledger_sha256": runner.sha256(archive / "failed_ledger.json") if ledger else None,
        "comparison_source_sha256": NEW_SHA256,
        "controller_source_sha256": runner.sha256(Path(__file__).resolve()),
        "scientific_training_and_replay_jobs_changed": False,
        "allowed_difference": "name, role and interpretation_limit prose only; model, training, identity and remaining protocol metadata stay strict",
    })
    queue.write_json(plan_path, revised)
    if ledger is not None:
        ledger.update(plan_sha256=runner.sha256(plan_path), source_files=revised["source_files"],
                      comparison_recovery_manifest_sha256=runner.sha256(archive / "manifest.json"))
        queue.write_json(ledger_path, ledger)
    return plan_path


def run(args) -> None:
    repo = Path(args.repository_root).resolve()
    queue = load_module("pressure_recovery_original_queue", repo / QUEUE_SOURCE)
    runner = load_module("pressure_recovery_original_runner", repo / RUNNER)
    queue.check_sources(repo, args.host)
    for relative, expected in ((QUEUE_SOURCE, QUEUE_SHA256), (RUNNER, RUNNER_SHA256),
                               (NEW_COMPARISON, NEW_SHA256)):
        if runner.sha256(repo / relative) != expected:
            raise ValueError(f"Recovery source differs: {relative}")
    status_path = repo / OFF / f"queue_{args.host}_status_v1.json"
    state = queue.read_json(status_path)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": args.host,
                          "queue_status": state["status"]}), flush=True)
        return
    began = time.monotonic()
    while state.get("status") != "failed":
        if state.get("status") == "complete":
            print("Original queue completed; no recovery required", flush=True)
            return
        if time.monotonic() - began > args.timeout_seconds:
            raise TimeoutError("Original pressure queue has not reached its final comparison")
        # Observation never implies failure and never starts duplicate training.
        time.sleep(args.poll_seconds)
        state = queue.read_json(status_path)
    root = repo / OFF / "comparison_recovery_v2"
    root.mkdir(parents=True, exist_ok=True)
    queue_lock = (repo / OFF / f"queue_{args.host}.lock").open("a+")
    fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if root.joinpath("failed_queue_status.json").exists():
        raise FileExistsError("Recovery already started; inspect before another attempt")
    shutil.copy2(status_path, root / "failed_queue_status.json")
    pane = os.environ.get("TMUX_PANE")
    canonical = f"grouped-pressure-off-consequence-{args.host}"
    if pane:
        current = subprocess.check_output(["tmux", "display-message", "-p", "-t", pane,
                                           "#{session_name}"], text=True).strip()
        if current != canonical:
            for _ in range(50):
                if subprocess.run(["tmux", "has-session", "-t", "=" + canonical],
                                  capture_output=True).returncode:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Original queue session has not retired")
            subprocess.run(["tmux", "rename-session", "-t", "=" + current, canonical], check=True)
    state.update(status="recovering", recovery_source_sha256=runner.sha256(Path(__file__).resolve()),
                 recovery_started_at=queue.now(), updated_at=queue.now())
    state.pop("error", None)
    state.pop("error_type", None)
    queue.write_json(status_path, state)
    try:
        for seed in queue.SEEDS[args.host]:
            if str(seed) in state.get("completed_seeds", {}):
                raise ValueError("Unexpected completed seed in metadata-failure recovery")
            ledger_lock = (repo / OFF / "runner" / f"{args.host}-seed{seed}.lock")
            ledger_lock.parent.mkdir(parents=True, exist_ok=True)
            with ledger_lock.open("a+") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                plan_path = recover_seed(repo, args.host, seed, queue, runner)
            state.update(status="recovering", seed=seed,
                         plan_sha256=runner.sha256(plan_path), updated_at=queue.now())
            queue.write_json(status_path, state)
            log = repo / OFF / f"queue_{args.host}_seed{seed}_recovery_v2.log"
            with log.open("x") as stream:
                result = subprocess.run([str(repo / ".venv/bin/python"), str(RUNNER),
                                         "--root", str(repo), "--plan", str(plan_path)],
                                        cwd=repo, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Recovered seed {seed} failed; inspect {log}")
            state["completed_seeds"][str(seed)] = queue.verify_seed_result(repo, args.host, seed, plan_path)
            queue.write_json(status_path, state)
        state.update(status="complete", completed_at=queue.now(), updated_at=queue.now())
        queue.write_json(status_path, state)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error), updated_at=queue.now())
        queue.write_json(status_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--host", choices=("a30", "h100"), required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    arguments = parser.parse_args()
    if arguments.poll_seconds < 1 or arguments.timeout_seconds < 1:
        parser.error("Recovery polling and timeout must be positive")
    run(arguments)
