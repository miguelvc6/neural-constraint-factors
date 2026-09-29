#!/usr/bin/env python3
"""Wait for the H100 joint pilot, export it, and verify its A30 collection."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


RUN_FILES = (
    "baseline_validation.json",
    "best.pt",
    "best_validation_rows.jsonl",
    "config.json",
    "first_graph_gradients.json",
    "last.pt",
    "learning_curve.json",
    "log.txt",
    "status.json",
)
STATUS_HASHES = {
    "config.json": "config_sha256",
    "best.pt": "best_checkpoint_sha256",
    "last.pt": "last_checkpoint_sha256",
    "learning_curve.json": "learning_curve_sha256",
    "best_validation_rows.jsonl": "best_validation_rows_sha256",
}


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


def verify_run(run_dir: Path, *, model: str) -> dict:
    status = json.loads((run_dir / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError("Joint pilot is not complete")
    for name, key in STATUS_HASHES.items():
        path = run_dir / name
        if not path.is_file() or sha256(path) != status.get(key):
            raise ValueError(f"Joint pilot completion hash mismatch: {name}")
    config = json.loads((run_dir / "config.json").read_text())
    if config.get("stage") != "warm_start_joint_consequence_development_pilot":
        raise ValueError("Unexpected joint pilot stage")
    if config.get("args", {}).get("model") != model:
        raise ValueError(f"Unexpected joint pilot arm: expected {model}")
    if not (run_dir / "baseline_validation.json").is_file() or not (run_dir / "first_graph_gradients.json").is_file():
        raise ValueError("Missing baseline or gradient audit")
    return config


def make_bundle(run_dir: Path, *, run_name: str) -> dict:
    config = verify_run(run_dir, model="a1")
    actual_files = {p.name for p in run_dir.iterdir() if p.is_file() and p.name != "bundle.json"}
    if actual_files != set(RUN_FILES):
        raise ValueError(f"Unexpected joint pilot file set: {sorted(actual_files ^ set(RUN_FILES))}")
    entries = [
        {"path": name, "sha256": sha256(run_dir / name), "size": (run_dir / name).stat().st_size}
        for name in RUN_FILES
    ]
    bundle = {"schema_version": 1, "run_name": run_name, "created_at": now(),
              "source_sha256": config["source_sha256"], "files": entries}
    target = run_dir / "bundle.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous["run_name"] != run_name or previous["source_sha256"] != bundle["source_sha256"] or previous["files"] != entries:
            raise ValueError("Existing bundle differs from completed run")
        return previous
    atomic_json(target, bundle)
    return bundle


def verify_bundle(run_dir: Path, *, run_name: str) -> dict:
    bundle = json.loads((run_dir / "bundle.json").read_text())
    if bundle.get("schema_version") != 1 or bundle.get("run_name") != run_name:
        raise ValueError("Imported bundle identity mismatch")
    entries = bundle.get("files")
    if not isinstance(entries, list) or {entry.get("path") for entry in entries} != set(RUN_FILES):
        raise ValueError("Imported bundle file list mismatch")
    actual_files = {p.name for p in run_dir.iterdir() if p.is_file()}
    if actual_files != set(RUN_FILES) | {"bundle.json"}:
        raise ValueError("Imported bundle contains unexpected or missing files")
    for entry in entries:
        path = run_dir / entry["path"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Imported bundle checksum mismatch: {path}")
    config = verify_run(run_dir, model="a1")
    if config["source_sha256"] != bundle["source_sha256"]:
        raise ValueError("Imported script hash differs from bundle")
    return bundle


def paired_config_check(a1_dir: Path, b0_dir: Path) -> dict:
    a1 = json.loads((a1_dir / "config.json").read_text())
    b0 = json.loads((b0_dir / "config.json").read_text())
    for key in ("train_selection", "val_selection", "cache_provenance", "source_sha256"):
        if a1[key] != b0[key]:
            raise ValueError(f"Imported A1 and local B0 differ in {key}")
    # The heads use architecture-specific, train-only normalizers. Their hashes
    # must be recorded but cannot match across A1 and B0 by design.
    for name, config in (("a1", a1), ("b0", b0)):
        digest = config["head"].get("training_statistics_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"{name} is missing a bound training normalizer")
    common_args = ("train_per_family", "val_per_family", "seed", "epochs", "batch_graphs",
                   "backbone_lr", "head_lr", "weight_decay", "imitation_weight",
                   "consequence_only_epochs", "batchnorm_mode", "mask_std_at_or_below")
    for key in common_args:
        if a1["args"][key] != b0["args"][key]:
            raise ValueError(f"A1/B0 pilot settings differ in {key}")
    return {"train_source_keys_sha256": a1["train_selection"]["source_keys_sha256"],
            "val_source_keys_sha256": a1["val_selection"]["source_keys_sha256"],
            "source_sha256": a1["source_sha256"]}


def wait_for_run(run_dir: Path, session: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get("status") == "complete":
            verify_run(run_dir, model="a1")
            return
        if status.get("status") == "failed":
            raise RuntimeError(f"Joint pilot failed: {status.get('error_type')}: {status.get('error')}")
        alive = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
        if not alive:
            raise RuntimeError("Joint pilot tmux handle disappeared before completion")
        time.sleep(30)
    raise TimeoutError("Joint pilot did not finish before collection deadline")


def export_h100(args) -> None:
    study = Path(args.study_root).resolve()
    run_dir = study / "joint_v1" / args.run_name
    status_path = study / "joint_v1" / f"export-{args.run_name}.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    atomic_json(status_path, {"status": "waiting", "started_at": now()})
    try:
        wait_for_run(run_dir, args.session, args.timeout_seconds)
        log = study / "joint_v1" / f"{args.run_name}.log"
        log_copy = run_dir / "log.txt"
        if log_copy.exists():
            raise FileExistsError(log_copy)
        shutil.copy2(log, log_copy)
        bundle = make_bundle(run_dir, run_name=args.run_name)
        rsync = study.parents[1] / ".runtime/tools/rsync"
        ssh_config = study.parents[1] / ".runtime/ssh/config"
        if not rsync.is_file() or not ssh_config.is_file():
            raise FileNotFoundError("H100 restricted transfer tooling is unavailable")
        remote = f"a30-experiments:.runtime/factor-consequence-20260928/incoming_h100_joint_v1/{args.run_name}/"
        shell = f"ssh -F {ssh_config}"
        subprocess.run([str(rsync), "-rlt", "--partial-dir=.rsync-partial",
                        "--exclude=bundle.json", "-e", shell, str(run_dir) + "/", remote], check=True)
        subprocess.run([str(rsync), "-rlt", "-e", shell, str(run_dir / "bundle.json"), remote], check=True)
        atomic_json(status_path, {"status": "exported", "completed_at": now(),
                                  "bundle_sha256": sha256(run_dir / "bundle.json"),
                                  "files": len(bundle["files"]), "remote": remote})
    except Exception as error:
        atomic_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                  "error": str(error), "updated_at": now()})
        raise


def verify_a30(args) -> None:
    study = Path(args.study_root).resolve()
    incoming = study / "incoming_h100_joint_v1" / args.run_name
    local_b0 = study / "joint_v1" / args.b0_run_name
    receipt = study / "joint_v1" / f"collection-{args.run_name}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    try:
        deadline = time.monotonic() + args.timeout_seconds
        while time.monotonic() < deadline:
            if (local_b0 / "status.json").exists():
                b0_status = json.loads((local_b0 / "status.json").read_text())
                if b0_status.get("status") == "failed":
                    raise RuntimeError("Local B0 pilot failed")
                if b0_status.get("status") != "complete" and subprocess.run(
                    ["tmux", "has-session", "-t", args.b0_session], capture_output=True
                ).returncode != 0:
                    raise RuntimeError("Local B0 pilot tmux handle disappeared before completion")
                if b0_status.get("status") == "complete" and (incoming / "bundle.json").exists():
                    break
            time.sleep(30)
        else:
            raise TimeoutError("A1 bundle or local B0 completion did not arrive")
        bundle = verify_bundle(incoming, run_name=args.run_name)
        verify_run(local_b0, model="b0")
        pair = paired_config_check(incoming, local_b0)
        atomic_json(receipt, {"status": "complete", "verified_at": now(),
                              "bundle_sha256": sha256(incoming / "bundle.json"),
                              "a1_checkpoint_sha256": sha256(incoming / "best.pt"),
                              "b0_checkpoint_sha256": sha256(local_b0 / "best.pt"),
                              "file_count": len(bundle["files"]), "paired": pair})
    except Exception as error:
        atomic_json(receipt, {"status": "failed", "error_type": type(error).__name__,
                              "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("export-h100", "verify-a30"))
    p.add_argument("--study-root", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--session", default="joint-a1-pilot100-v1")
    p.add_argument("--b0-run-name", default="b0-100x32-seed91427")
    p.add_argument("--b0-session", default="joint-b0-pilot100-v1")
    p.add_argument("--timeout-seconds", type=int, default=21600)
    return p


if __name__ == "__main__":
    options = parser().parse_args()
    if options.mode == "export-h100":
        export_h100(options)
    else:
        verify_a30(options)
