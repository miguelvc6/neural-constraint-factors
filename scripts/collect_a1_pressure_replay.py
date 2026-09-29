#!/usr/bin/env python3
"""Export the completed H100 pressure replay and verify its A30 collection."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


DATA_FILES = (
    "comparison.json", "provenance.json", "on_metrics.json", "off_metrics.json",
    "on_rows.jsonl", "off_rows.jsonl",
)
BUNDLE_FILES = (*DATA_FILES, "status.json", "log.txt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_run(run: Path, script: Path) -> dict:
    status = json.loads((run / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError("Pressure remainder replay is not complete")
    for name in DATA_FILES:
        key = name.replace(".", "_") + "_sha256"
        if sha256(run / name) != status.get(key):
            raise ValueError(f"Replay completion hash mismatch: {name}")
    provenance = json.loads((run / "provenance.json").read_text())
    comparison = json.loads((run / "comparison.json").read_text())
    if (provenance.get("stage") != "common_device_a1_pressure_remainder_replay"
            or provenance.get("rows_per_mode") != 960
            or comparison.get("rows") != 960
            or comparison.get("provenance_sha256") != sha256(run / "provenance.json")
            or sha256(script) != provenance.get("source_sha256")):
        raise ValueError("Pressure replay identity or source differs")
    return provenance


def wait_for_replay(run: Path, session: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status_path = run / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get("status") == "complete":
            return
        if status.get("status") == "failed":
            raise RuntimeError(f"Pressure replay failed: {status.get('error_type')}: {status.get('error')}")
        if subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode != 0:
            raise RuntimeError("Pressure replay tmux session ended before completion")
        time.sleep(30)
    raise TimeoutError("Pressure replay did not finish before export deadline")


def export_h100(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    run = study / "joint_v1" / args.run_name
    export = study / "joint_v1" / f"export-{args.run_name}.json"
    if export.exists():
        raise FileExistsError(export)
    atomic_json(export, {"status": "waiting", "started_at": now()})
    try:
        wait_for_replay(run, args.session, args.timeout_seconds)
        provenance = verify_run(run, study / "replay_a1_pressure_pilot_v1.py")
        log = study / "joint_v1" / f"{args.run_name}.outer.log"
        if not log.is_file() or (run / "log.txt").exists():
            raise ValueError("Replay log is missing or already collected")
        shutil.copy2(log, run / "log.txt")
        if {path.name for path in run.iterdir()} != set(BUNDLE_FILES):
            raise ValueError("Replay run has missing or unexpected files")
        bundle = {
            "schema_version": 1, "run_name": args.run_name,
            "created_at": now(), "source_sha256": provenance["source_sha256"],
            "files": [{"path": name, "sha256": sha256(run / name),
                       "size": (run / name).stat().st_size} for name in BUNDLE_FILES],
        }
        atomic_json(run / "bundle.json", bundle)
        rsync = study.parents[1] / ".runtime/tools/rsync"
        ssh_config = study.parents[1] / ".runtime/ssh/config"
        if not rsync.is_file() or not ssh_config.is_file():
            raise FileNotFoundError("H100 restricted transfer tooling is unavailable")
        remote = f"a30-experiments:.runtime/factor-consequence-20260928/incoming_h100_joint_v1/{args.run_name}/"
        shell = f"ssh -F {ssh_config}"
        subprocess.run([str(rsync), "-rlt", "--partial-dir=.rsync-partial",
                        "--exclude=bundle.json", "-e", shell, str(run) + "/", remote], check=True)
        subprocess.run([str(rsync), "-rlt", "-e", shell, str(run / "bundle.json"), remote], check=True)
        atomic_json(export, {"status": "exported", "completed_at": now(),
                             "bundle_sha256": sha256(run / "bundle.json"), "remote": remote})
    except Exception as error:
        atomic_json(export, {"status": "failed", "error_type": type(error).__name__,
                             "error": str(error), "updated_at": now()})
        raise


def verify_bundle(run: Path, *, run_name: str, script: Path) -> dict:
    bundle = json.loads((run / "bundle.json").read_text())
    if bundle.get("schema_version") != 1 or bundle.get("run_name") != run_name:
        raise ValueError("Pressure replay bundle identity differs")
    entries = bundle.get("files")
    if not isinstance(entries, list) or {entry.get("path") for entry in entries} != set(BUNDLE_FILES):
        raise ValueError("Pressure replay bundle file list differs")
    if {path.name for path in run.iterdir()} != set(BUNDLE_FILES) | {"bundle.json"}:
        raise ValueError("Pressure replay import has missing or unexpected files")
    for entry in entries:
        path = run / entry["path"]
        if (path.is_symlink() or not path.is_file()
                or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]):
            raise ValueError(f"Imported replay file checksum mismatch: {path}")
    provenance = verify_run(run, script)
    if provenance["source_sha256"] != bundle["source_sha256"]:
        raise ValueError("Bundle source hash differs from replay provenance")
    return provenance


def verify_a30(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    incoming = study / "incoming_h100_joint_v1" / args.run_name
    receipt = study / "joint_v1" / f"collection-{args.run_name}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    try:
        deadline = time.monotonic() + args.timeout_seconds
        while time.monotonic() < deadline:
            if (incoming / "bundle.json").is_file():
                break
            time.sleep(30)
        else:
            raise TimeoutError("H100 pressure replay bundle did not arrive")
        provenance = verify_bundle(incoming, run_name=args.run_name,
                                   script=study / "replay_a1_pressure_pilot_v1.py")
        off_receipt = study / "joint_v1/collection-a1-pressureoff-100x32-seed91427-v1.json"
        off = json.loads(off_receipt.read_text())
        if off.get("status") != "complete":
            raise ValueError("Pressure-off checkpoint collection is incomplete")
        if (provenance["best_checkpoint_sha256"]["on"] != off["on_checkpoint_sha256"]
                or provenance["best_checkpoint_sha256"]["off"] != off["off_checkpoint_sha256"]):
            raise ValueError("Replayed checkpoints differ from A30 collected run")
        atomic_json(receipt, {"status": "complete", "verified_at": now(),
                              "bundle_sha256": sha256(incoming / "bundle.json"),
                              "comparison_sha256": sha256(incoming / "comparison.json"),
                              "off_run_receipt_sha256": sha256(off_receipt),
                              "rows_per_mode": provenance["rows_per_mode"]})
    except Exception as error:
        atomic_json(receipt, {"status": "failed", "error_type": type(error).__name__,
                              "error": str(error), "updated_at": now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export-h100", "verify-a30"))
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--run-name", default="pressure-remainder-replay-960-seed91427-v1")
    parser.add_argument("--session", default="joint-pressure-remainder960-v1")
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    options = parser.parse_args()
    if options.mode == "export-h100":
        export_h100(options)
    else:
        verify_a30(options)
