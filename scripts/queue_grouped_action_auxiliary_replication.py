#!/usr/bin/env python3
"""Run fixed A1/B0 action-supervision replications after H100 controls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
TRAIN_SOURCE_SHA256 = "bf2978f8b47867540ef921860bc9aeffc62019772ac540074fa269c61acb7f07"
AUDIT_SOURCE_SHA256 = "27b2ab40fa4756a928b55a8a048f258343c94ed13124ead00e7aa418ebfe164b"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SEEDS = (43, 44)
VARIANTS = ("graph_only", "graph_plus_action")
ARMS = ("a1", "b0")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def verify_completed_arm(directory: Path, *, seed: int,
                         variant: str, arm: str) -> dict:
    status_path = directory / "status.json"
    status = read_json(status_path)
    config_path = directory / "config.json"
    config = read_json(config_path)
    if (status.get("status") != "complete" or
            config.get("source_commit") != SOURCE_COMMIT or
            config.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
            config.get("seed") != seed or config.get("variant") != variant or
            config.get("model") != arm or config.get("epochs") != 2 or
            config.get("auxiliary_weight") != 0.5 or
            config.get("preservation_weight") !=
            (0.5 if variant == "graph_plus_action" else 0.0) or
            sha256(config_path) != status["config_sha256"] or
            sha256(directory / "training_curve.json") !=
            status["training_curve_sha256"] or
            sha256(directory / "final.pt") !=
            status["final_checkpoint_sha256"]):
        raise ValueError(f"Completed arm receipt differs: {directory}")
    return {
        "status_sha256": sha256(status_path),
        "config_sha256": status["config_sha256"],
        "training_curve_sha256": status["training_curve_sha256"],
        "final_checkpoint_sha256": status["final_checkpoint_sha256"],
    }


def run_command(repository: Path, argv: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        stream.write(json.dumps({"argv": argv}) + "\n")
        stream.flush()
        result = subprocess.run(argv, cwd=repository, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}: {log}")


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_directory).resolve()
    train_source = Path(args.training_source).resolve()
    audit_source = Path(args.audit_source).resolve()
    event_source = Path(args.event_probe_source).resolve()
    if (output.exists() or args.timeout_seconds < 1 or args.poll_seconds < 1 or
            any(not path.is_relative_to(repository) for path in
                (study, output, train_source, audit_source, event_source))):
        raise ValueError("Expected fresh in-repository queue and positive waits")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (commit != SOURCE_COMMIT or
            sha256(train_source) != TRAIN_SOURCE_SHA256 or
            sha256(audit_source) != AUDIT_SOURCE_SHA256 or
            sha256(event_source) != EVENT_SOURCE_SHA256):
        raise ValueError("Frozen checkout or replication sources differ")
    if args.preflight_only:
        print(json.dumps({
            "status": "preflight_ok", "source_commit": commit,
            "seeds": list(SEEDS), "variants": list(VARIANTS),
            "primary_status": read_json(study / "queue_h100_status.json")["status"],
            "pressure_off_status": read_json(
                repository / ".runtime/factor-consequence-20260928"
                / "grouped_pressure_off_consequence_v1/queue_h100_status_v1.json"
            )["status"],
            "primary_session_alive": session_alive("grouped-full-h100-release"),
            "pressure_session_alive": session_alive(
                "grouped-pressure-off-consequence-h100"),
        }, sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    status_path = output / "status.json"
    completed: dict[str, dict] = {}
    state = {"status": "waiting_for_primary_and_pressure_off",
             "started_at": now(), "updated_at": now(),
             "source_commit": commit,
             "training_source_sha256": TRAIN_SOURCE_SHA256,
             "audit_source_sha256": AUDIT_SOURCE_SHA256,
             "event_source_sha256": EVENT_SOURCE_SHA256,
             "seeds": list(SEEDS), "variants": list(VARIANTS),
             "completed_jobs": completed}
    write_json(status_path, state)
    try:
        primary_path = study / "queue_h100_status.json"
        pressure_path = (repository / ".runtime/factor-consequence-20260928"
                         / "grouped_pressure_off_consequence_v1/queue_h100_status_v1.json")
        began = time.monotonic()
        while True:
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("Primary/pressure-off prerequisite deadline")
            primary = read_json(primary_path)
            pressure = read_json(pressure_path)
            if primary.get("status") == "failed" or pressure.get("status") == "failed":
                raise RuntimeError("Primary or pressure-off campaign failed")
            if (primary.get("status") == "complete" and
                    pressure.get("status") == "complete"):
                break
            if (primary.get("status") != "complete" and not
                    session_alive("grouped-full-h100-release")):
                raise RuntimeError("Primary H100 release session disappeared")
            if (pressure.get("status") != "complete" and not
                    session_alive("grouped-pressure-off-consequence-h100")):
                raise RuntimeError("Pressure-off H100 session disappeared")
            state.update(updated_at=now(), primary_status=primary.get("status"),
                         pressure_off_status=pressure.get("status"))
            write_json(status_path, state)
            time.sleep(args.poll_seconds)
        state.update(status="waiting_for_free_gpu", updated_at=now(),
                     primary_status_sha256=sha256(primary_path),
                     pressure_off_status_sha256=sha256(pressure_path))
        write_json(status_path, state)
        while True:
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("H100 GPU did not become free")
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid",
                 "--format=csv,noheader"], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError("Cannot verify H100 compute-app occupancy")
            if not result.stdout.strip():
                break
            time.sleep(args.poll_seconds)
        state.update(status="running", updated_at=now())
        write_json(status_path, state)
        for seed in SEEDS:
            audit_output = (repository / ".runtime/factor-consequence-20260928"
                            / f"grouped_conditional_repair_support_seed{seed}_v1.json")
            audit_log = output / f"seed{seed}_support.log"
            if not audit_output.exists():
                argv = [str(repository / ".venv/bin/python"), "-u",
                        str(audit_source), "--repository-root", str(repository),
                        "--study-root", str(study), "--seed", str(seed),
                        "--output", str(audit_output)]
                run_command(repository, argv, audit_log)
            support = read_json(audit_output)
            if (support.get("status") != "complete" or
                    support.get("source_commit") != SOURCE_COMMIT or
                    support.get("analysis_source_sha256") != AUDIT_SOURCE_SHA256 or
                    support["cohorts"]["training_conflictWith"]["rows"] != 1000):
                raise ValueError(f"Seed {seed} support audit differs")
            state.setdefault("support_audits", {})[str(seed)] = {
                "sha256": sha256(audit_output),
                "training_conflictWith": support["cohorts"]["training_conflictWith"]}
            state["updated_at"] = now()
            write_json(status_path, state)
            for variant in VARIANTS:
                for arm in ARMS:
                    key = f"seed{seed}:{variant}:{arm}"
                    directory = output / f"seed{seed}" / variant / arm
                    log = output / f"seed{seed}_{variant}_{arm}.log"
                    state.update(current_job=key, updated_at=now())
                    write_json(status_path, state)
                    argv = [str(repository / ".venv/bin/python"), "-u",
                            str(train_source), "--repository-root", str(repository),
                            "--study-root", str(study),
                            "--event-probe-source", str(event_source),
                            "--support-audit", str(audit_output),
                            "--output-directory", str(directory),
                            "--model", arm, "--variant", variant,
                            "--seed", str(seed), "--device", "cuda",
                            "--epochs", "2", "--batch-rows", "16",
                            "--learning-rate", "1e-4", "--weight-decay", "1e-4",
                            "--auxiliary-weight", "0.5", "--cpu-threads", "2"]
                    run_command(repository, argv, log)
                    completed[key] = {**verify_completed_arm(
                        directory, seed=seed, variant=variant, arm=arm),
                        "log_sha256": sha256(log)}
                    state.update(completed_jobs=completed, updated_at=now())
                    write_json(status_path, state)
        state.update(status="complete", completed_at=now(), updated_at=now())
        state.pop("current_job", None)
        write_json(status_path, state)
        print(json.dumps({"status": "complete", "jobs": list(completed)}),
              flush=True)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(status_path, state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--training-source", required=True)
    parser.add_argument("--audit-source", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
