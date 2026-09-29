#!/usr/bin/env python3
"""Export completed training-only structural audits from H100 to A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

DIRECTORIES = (
    "training_scope_index_v1",
    "grouped_closure_conflictwith_type_any_v1",
    "grouped_closure_conflictwith_type_focus_v1",
    "grouped_closure_conflictwith_type_primary_focus_v1",
    "grouped_closure_conflictwith_itemrequiresstatement_any_v1",
    "grouped_closure_conflictwith_itemrequiresstatement_focus_v1",
    "grouped_closure_conflictwith_itemrequiresstatement_primary_focus_v1",
    "grouped_closure_coordinator_v1",
    "training_scoped_feasibility_v1",
)
TOP_LEVEL_FILES = (
    "index_training_scoped_interactions_v1.py",
    "audit_grouped_split_closure_v1.py",
    "coordinate_grouped_split_closure_v1.py",
    "audit_training_scoped_feasibility_v1.py",
    "training_scope_index_v1.log",
    "grouped_closure_coordinator_v1.log",
    "training_scoped_feasibility_v1.log",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def completion(path: Path) -> dict | None:
    status_path = path / "status.json"
    if not status_path.exists():
        return None
    status = json.loads(status_path.read_text())
    if status.get("status") == "failed":
        raise RuntimeError(f"Audit failed: {status_path}: {status}")
    if status.get("status") != "complete":
        return None
    summary = path / "summary.json"
    if sha256(summary) != status.get("summary_sha256"):
        raise ValueError(f"Completion checksum differs: {summary}")
    return status


def validate_audits(study: Path) -> dict:
    summaries = {name: json.loads((study / name / "summary.json").read_text())
                 for name in DIRECTORIES}
    index = summaries["training_scope_index_v1"]
    if index["rows"] != 854576 or index["shards_verified"] != 835:
        raise ValueError("Unexpected corrected training index dimensions")
    for name, entry in index["bitmaps"].items():
        if sha256(study / "training_scope_index_v1" / name) != entry["sha256"]:
            raise ValueError(f"Structural bitmap checksum differs: {name}")
    index_sha = sha256(study / "training_scope_index_v1" / "summary.json")
    coordinator = summaries["grouped_closure_coordinator_v1"]
    if coordinator["index_summary_sha256"] != index_sha or len(coordinator["cases"]) != 6:
        raise ValueError("Grouped-closure coordinator does not bind this index")
    for case in coordinator["cases"]:
        path = study / case["result_path"] / "summary.json"
        if sha256(path) != case["summary_sha256"]:
            raise ValueError(f"Grouped-closure case checksum differs: {path}")
    feasibility = summaries["training_scoped_feasibility_v1"]
    if feasibility["index_summary_sha256"] != index_sha or feasibility["sample_rows"] != 10000:
        raise ValueError("Feasibility result does not bind the expected index/sample")
    return {name: sha256(study / name / "summary.json") for name in DIRECTORIES}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repo_root).resolve()
    study = Path(args.study_root).resolve()
    output = study / "training_structural_export_v1"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    write_json(output / "status.json", {
        "status": "waiting", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        deadline = time.monotonic() + args.timeout_seconds
        while True:
            complete = {name: completion(study / name) for name in DIRECTORIES}
            if all(value is not None for value in complete.values()):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for training structural audits")
            write_json(output / "status.json", {
                "status": "waiting", "ready": sum(value is not None for value in complete.values()),
                "total": len(DIRECTORIES), "updated_at": datetime.now(timezone.utc).isoformat()
            })
            time.sleep(args.poll_seconds)
        summary_hashes = validate_audits(study)
        files = [path for name in DIRECTORIES for path in sorted((study / name).rglob("*"))
                 if path.is_file()]
        files += [study / name for name in TOP_LEVEL_FILES]
        if any(not path.is_file() for path in files):
            raise FileNotFoundError("Expected export file is absent")
        manifest = {
            "stage": "h100_to_a30_training_structural_audits",
            "summary_sha256": summary_hashes,
            "files": {str(path.relative_to(study)): {
                "sha256": sha256(path), "bytes": path.stat().st_size
            } for path in files},
        }
        write_json(output / "manifest.json", manifest)
        write_json(output / "status.json", {
            "status": "transferring", "files": len(files),
            "manifest_sha256": sha256(output / "manifest.json"),
            "updated_at": datetime.now(timezone.utc).isoformat()
        })
        rsync = repo / ".runtime/tools/rsync"
        ssh_config = repo / ".runtime/ssh/config"
        if not rsync.is_file() or not ssh_config.is_file():
            raise FileNotFoundError("Restricted rsync transport is absent")
        target = "a30-experiments:.runtime/factor-consequence-20260928/incoming_h100_training_structural_v1/"
        common = [str(rsync), "-rlt", "--partial-dir=.rsync-partial",
                  "-e", f"ssh -F {ssh_config}"]
        for name in DIRECTORIES:
            subprocess.run([*common, str(study / name), target], cwd=repo, check=True)
        for name in TOP_LEVEL_FILES:
            subprocess.run([*common, str(study / name), target], cwd=repo, check=True)
        subprocess.run([*common, str(output / "manifest.json"), target], cwd=repo, check=True)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "files": len(files), "manifest_sha256": sha256(output / "manifest.json"),
            "destination": target,
        })
        print(json.dumps({"status": "complete", "files": len(files),
                          "destination": target}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repo-root", required=True)
    result.add_argument("--study-root", required=True)
    result.add_argument("--timeout-seconds", type=int, default=7200)
    result.add_argument("--poll-seconds", type=int, default=30)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
