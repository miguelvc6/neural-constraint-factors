#!/usr/bin/env python3
"""Audit the completed grouped profile's event/ordinary candidate support on A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
CACHE = Path(".runtime/factor-consequence-20260928/grouped_profile_seed42_v1")
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
AUDITOR_SHA256 = "a06d9b820dbe2608f4c2ac4bfb0b0a5c5c27baae8aad9b1e738c4997f7aefbdd"
PROFILE_QUEUE_SHA256 = "c9b3cbae30e13ec6e711ae4e69cf7172c0c876cc563fb2a74669f2af73d72f7e"
PROFILE_QUEUE = Path(".runtime/factor-consequence-20260928/queue_grouped_consequence_profile_v2.py")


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


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def preflight(repo: Path, expected_commit: str) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != expected_commit:
        raise ValueError("Grouped profile audit checkout changed")
    for path, digest in ((repo / STUDY / "plan.json", PLAN_SHA256),
                         (repo / ".runtime/factor-consequence-20260928/audit_grouped_consequence_profile.py",
                          AUDITOR_SHA256),
                         (repo / PROFILE_QUEUE,
                          PROFILE_QUEUE_SHA256)):
        if sha256(path) != digest:
            raise ValueError(f"Grouped profile audit source/plan changed: {path}")


def completed_profile(repo: Path) -> tuple[bool, dict]:
    study = repo / STUDY
    status = read_json(study / "grouped_profile_status.json")
    if status.get("status") == "failed":
        raise RuntimeError(f"Grouped candidate profile failed: {status.get('error')}")
    if status.get("status") != "complete":
        if subprocess.run(["tmux", "has-session", "-t", "grouped-consequence-profile"],
                          capture_output=True).returncode:
            raise RuntimeError("Grouped profile tmux session vanished before completion")
        return False, status
    for split in ("train", "val"):
        summary_path = repo / CACHE / split / "summary.json"
        if sha256(summary_path) != status["completed"][split]["summary_sha256"]:
            raise ValueError(f"Grouped {split} profile summary differs from queue receipt")
        if read_json(summary_path).get("status") != "complete":
            raise ValueError(f"Grouped {split} profile summary is incomplete")
    gate_path = study / "grouped_profile_train_gate.json"
    if (sha256(gate_path) != status["gate_sha256"] or
            read_json(gate_path).get("status") != "passed_for_exploratory_probe"):
        raise ValueError("Grouped training profile support gate differs")
    manifest = read_json(repo / CACHE / "manifest.json")
    for model in ("a1", "b0"):
        if manifest["parents"][model]["checkpoint_sha256"] != (
                status["parents"][model + "_checkpoint_sha256"]):
            raise ValueError(f"Grouped {model} profile parent differs")
    return True, status


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    preflight(repo, args.expected_commit)
    ready, profile = completed_profile(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "ready": ready,
                          "profile_status": profile.get("status")}, sort_keys=True),
              flush=True)
        return
    status_path = repo / STUDY / "grouped_profile_audit_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_profile", "started_at": now()})
    started = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped candidate profile did not finish")
            time.sleep(args.poll_seconds)
            preflight(repo, args.expected_commit)
            ready, profile = completed_profile(repo)
            write_json(status_path, {"status": "ready" if ready else "waiting_for_profile",
                                     "updated_at": now()})
        output = repo / CACHE / "selection_support_audit.json"
        if output.exists():
            raise FileExistsError(output)
        write_json(status_path, {"status": "auditing", "updated_at": now()})
        subprocess.run([str(repo / ".venv/bin/python"),
                        str(repo / ".runtime/factor-consequence-20260928/audit_grouped_consequence_profile.py"),
                        "--source-root", str(repo),
                        "--train-cache-directory", str(repo / CACHE),
                        "--val-cache-directory", str(repo / CACHE),
                        "--output", str(output)], cwd=repo, check=True)
        result = read_json(output)
        if (result.get("status") != "complete" or
                result.get("val_summary_sha256") !=
                profile["completed"]["val"]["summary_sha256"] or
                result.get("rows") != profile["completed"]["val"]["rows"]):
            raise ValueError("Grouped selection audit disagrees with profile receipts")
        write_json(status_path, {"status": "complete", "audit_sha256": sha256(output),
                                 "rows": result["rows"],
                                 "role_counts": result["role_counts"],
                                 "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid polling interval")
    return args


if __name__ == "__main__":
    run(parser())
