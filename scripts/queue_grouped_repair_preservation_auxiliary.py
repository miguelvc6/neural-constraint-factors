#!/usr/bin/env python3
"""Run matched A1/B0 repair-preservation pilots sequentially on A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
TRAIN_SOURCE_SHA256 = "6569560ce012f90833dfc19a8d95fd16f6b0667738f5be8d8bc176ccd380244a"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"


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


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    train_source = Path(args.training_source).resolve()
    event_source = Path(args.event_probe_source).resolve()
    output = Path(args.output_directory).resolve()
    if (output.exists() or any(not path.is_relative_to(repository)
                               for path in (study, train_source, event_source, output))):
        raise ValueError("Inputs and fresh output must remain inside repository")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (commit != SOURCE_COMMIT or
            sha256(train_source) != TRAIN_SOURCE_SHA256 or
            sha256(event_source) != EVENT_SOURCE_SHA256):
        raise ValueError("Frozen grouped checkout or repair-preservation source differs")
    output.mkdir(parents=True)
    completed = {}
    write_json(output / "status.json", {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_arms": completed,
        "source_commit": commit,
        "training_source_sha256": TRAIN_SOURCE_SHA256,
    })
    try:
        for arm in ("a1", "b0"):
            arm_output = output / arm
            log_path = output / f"{arm}.log"
            argv = [str(repository / ".venv/bin/python"), "-u", str(train_source),
                    "--repository-root", str(repository),
                    "--study-root", str(study),
                    "--event-probe-source", str(event_source),
                    "--output-directory", str(arm_output),
                    "--model", arm, "--seed", "42", "--device", "cuda",
                    "--epochs", "2", "--batch-rows", "16",
                    "--learning-rate", "1e-4", "--weight-decay", "1e-4",
                    "--auxiliary-weight", "0.5", "--preservation-weight", "0.5",
                    "--cpu-threads", "2"]
            write_json(output / "status.json", {
                "status": "running", "current_arm": arm,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "completed_arms": completed,
                "source_commit": commit,
                "training_source_sha256": TRAIN_SOURCE_SHA256,
            })
            with log_path.open("w") as stream:
                stream.write(json.dumps({"argv": argv}) + "\n")
                stream.flush()
                result = subprocess.run(argv, cwd=repository, stdout=stream,
                                        stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"{arm} training exited {result.returncode}: {log_path}")
            status_path = arm_output / "status.json"
            status = read_json(status_path)
            if (status.get("status") != "complete" or
                    sha256(arm_output / "config.json") != status["config_sha256"] or
                    sha256(arm_output / "training_curve.json") !=
                    status["training_curve_sha256"] or
                    sha256(arm_output / "final.pt") !=
                    status["final_checkpoint_sha256"]):
                raise ValueError(f"{arm} completion receipt differs")
            completed[arm] = {
                "status_sha256": sha256(status_path),
                "config_sha256": status["config_sha256"],
                "training_curve_sha256": status["training_curve_sha256"],
                "final_checkpoint_sha256": status["final_checkpoint_sha256"],
                "log_sha256": sha256(log_path),
            }
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_arms": completed,
            "source_commit": commit,
            "training_source_sha256": TRAIN_SOURCE_SHA256,
        })
        print(json.dumps({"status": "complete", "arms": list(completed)}),
              flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error), "completed_arms": completed,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--training-source", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
