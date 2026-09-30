#!/usr/bin/env python3
"""Train matched pressure-off A1 action heads after GPU-owning campaigns."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


REPOSITORIES = {
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
SEEDS = {"a30": (42,), "h100": (43, 44)}
VARIANTS = ("graph_only", "graph_plus_action")
RUNTIME = Path(".runtime/factor-consequence-20260928")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
TRAIN_SOURCE_SHA256 = "ee34516cb168343143d5b031c1dad3551ac22913d6d74572bd3a350f7d94fc55"
ACTION_SOURCE_SHA256 = "bf2978f8b47867540ef921860bc9aeffc62019772ac540074fa269c61acb7f07"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"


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


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def full_action_ready(repository: Path, host: str) -> tuple[bool, str]:
    if host == "h100":
        status = read_json(repository / RUNTIME /
                           "grouped_action_aux_replication_v1/status.json")
        if status.get("status") == "failed":
            raise RuntimeError(f"Full A1/B0 action replication failed: {status}")
        if status.get("status") != "complete":
            if not session_alive("grouped-action-aux-replication"):
                raise RuntimeError("Full A1/B0 action queue disappeared")
            return False, status.get("status", "unknown")
        expected = {f"seed{seed}:{variant}:{arm}"
                    for seed in SEEDS[host] for variant in VARIANTS
                    for arm in ("a1", "b0")}
        if set(status.get("completed_jobs", {})) != expected:
            raise ValueError("Full H100 action replication job receipts differ")
        return True, "complete"
    for variant, directory in (
            ("graph_only", "grouped_safe_existence_aux_seed42_v1"),
            ("graph_plus_action", "grouped_repair_preservation_aux_seed42_v1")):
        root = repository / RUNTIME / directory / "a1"
        status = read_json(root / "status.json")
        config = read_json(root / "config.json")
        if (status.get("status") != "complete" or
                config.get("source_commit") != SOURCE_COMMIT or
                config.get("model") != "a1" or config.get("seed") != 42 or
                config.get("epochs") != 2 or config.get("batch_rows") != 16 or
                config.get("learning_rate") != 1e-4 or
                config.get("weight_decay") != 1e-4 or
                config.get("auxiliary_weight") != 0.5 or
                (variant == "graph_plus_action" and
                 config.get("preservation_weight") != 0.5) or
                sha256(root / "config.json") != status["config_sha256"] or
                sha256(root / "final.pt") != status["final_checkpoint_sha256"]):
            raise ValueError("Full seed-42 A1 action head receipt differs")
    return True, "complete"


def prerequisites(repository: Path, host: str) -> tuple[bool, dict]:
    control = read_json(repository / RUNTIME /
                        "grouped_pressure_off_consequence_v1" /
                        f"queue_{host}_status_v1.json")
    if control.get("status") == "failed":
        raise RuntimeError(f"Pressure-off primary control failed: {control}")
    if control.get("status") != "complete" and not session_alive(
            f"grouped-pressure-off-consequence-{host}"):
        raise RuntimeError("Pressure-off control queue disappeared")
    full_ready, full_status = full_action_ready(repository, host)
    return control.get("status") == "complete" and full_ready, {
        "pressure_off_status": control.get("status"),
        "full_action_status": full_status,
    }


def verify_job(directory: Path, seed: int, variant: str) -> dict:
    status_path = directory / "status.json"
    status = read_json(status_path)
    config_path = directory / "config.json"
    config = read_json(config_path)
    if (status.get("status") != "complete" or
            config.get("source_commit") != SOURCE_COMMIT or
            config.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
            config.get("model") != "a1" or
            config.get("pressure_mode") != "off" or
            config.get("seed") != seed or config.get("variant") != variant or
            config.get("epochs") != 2 or
            config.get("preservation_weight") !=
            (0.5 if variant == "graph_plus_action" else 0.0) or
            sha256(config_path) != status["config_sha256"] or
            sha256(directory / "training_curve.json") !=
            status["training_curve_sha256"] or
            sha256(directory / "final.pt") !=
            status["final_checkpoint_sha256"]):
        raise ValueError(f"Pressure-off action head differs: {directory}")
    return {"status_sha256": sha256(status_path),
            "config_sha256": status["config_sha256"],
            "final_checkpoint_sha256": status["final_checkpoint_sha256"]}


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    if repository != REPOSITORIES[args.host] or args.poll_seconds < 1 or args.timeout_seconds < 1:
        raise ValueError("Wrong host repository or non-positive poll/deadline")
    output = Path(args.output_directory).resolve()
    train_source = Path(args.training_source).resolve()
    action_source = Path(args.action_trainer_source).resolve()
    event_source = Path(args.event_probe_source).resolve()
    if output.exists() or any(not path.is_relative_to(repository) for path in
                              (output, train_source, action_source, event_source)):
        raise ValueError("Expected fresh in-repository output and sources")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (commit != SOURCE_COMMIT or
            sha256(train_source) != TRAIN_SOURCE_SHA256 or
            sha256(action_source) != ACTION_SOURCE_SHA256 or
            sha256(event_source) != EVENT_SOURCE_SHA256):
        raise ValueError("Frozen checkout or pressure-off sources differ")
    ready, state = prerequisites(repository, args.host)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": args.host,
                          "ready": ready, **state}, sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    status_path = output / f"queue_{args.host}_status.json"
    completed: dict[str, dict] = {}
    state = {**state, "status": "waiting_for_prerequisites",
             "host": args.host, "source_commit": commit,
             "training_source_sha256": TRAIN_SOURCE_SHA256,
             "started_at": now(), "updated_at": now(),
             "seeds": list(SEEDS[args.host]), "variants": list(VARIANTS),
             "completed_jobs": completed}
    write_json(status_path, state)
    began = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("Pressure-off action prerequisites did not finish")
            time.sleep(args.poll_seconds)
            ready, current = prerequisites(repository, args.host)
            state.update(current, updated_at=now())
            write_json(status_path, state)
        state.update(status="waiting_for_free_gpu", updated_at=now())
        write_json(status_path, state)
        while True:
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("GPU did not become free")
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                                     "--format=csv,noheader"],
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError("Cannot verify GPU compute-app occupancy")
            if not result.stdout.strip():
                break
            time.sleep(args.poll_seconds)
        state.update(status="running", updated_at=now())
        write_json(status_path, state)
        for seed in SEEDS[args.host]:
            for variant in VARIANTS:
                key = f"seed{seed}:{variant}:a1_off"
                destination = output / f"seed{seed}" / variant / "a1_off"
                log = output / f"seed{seed}_{variant}_a1_off.log"
                destination.parent.mkdir(parents=True, exist_ok=True)
                state.update(current_job=key, updated_at=now())
                write_json(status_path, state)
                command = [str(repository / ".venv/bin/python"), "-u",
                           str(train_source), "--repository-root", str(repository),
                           "--seed", str(seed), "--variant", variant,
                           "--action-trainer-source", str(action_source),
                           "--event-probe-source", str(event_source),
                           "--output-directory", str(destination)]
                with log.open("w") as stream:
                    stream.write(json.dumps({"argv": command}) + "\n")
                    stream.flush()
                    result = subprocess.run(command, cwd=repository,
                                            stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f"Pressure-off action job exited {result.returncode}: {log}")
                completed[key] = {**verify_job(destination, seed, variant),
                                  "log_sha256": sha256(log)}
                state.update(completed_jobs=completed, updated_at=now())
                write_json(status_path, state)
        state.update(status="complete", completed_at=now(), updated_at=now())
        state.pop("current_job", None)
        write_json(status_path, state)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(status_path, state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--host", choices=("a30", "h100"), required=True)
    parser.add_argument("--training-source", required=True)
    parser.add_argument("--action-trainer-source", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
