#!/usr/bin/env python3
"""Audit grouped full-run readiness as soon as the A30 engineering pilot ends."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


RUNTIME = Path(".runtime/factor-consequence-20260928")
STUDY = RUNTIME / "grouped_parent_plan_v1"
PILOT = RUNTIME / "grouped_profile_pilot_seed42_v1/status.json"
AUDITOR = RUNTIME / "audit_grouped_full_readiness_v1.py"
STATUS = RUNTIME / "grouped_full_readiness_queue_status_v1.json"
OUTPUT = RUNTIME / "grouped_full_readiness_v1.json"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
AUDITOR_SHA256 = "5d40f024ba104dac874429f713be91bf0e458a86ee9a96ca10d61b35b0f860af"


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


def check_sources(repo: Path) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Grouped readiness checkout moved")
    for relative, expected in ((STUDY / "plan.json", PARENT_PLAN_SHA256),
                               (AUDITOR, AUDITOR_SHA256)):
        if sha256(repo / relative) != expected:
            raise ValueError(f"Grouped readiness source differs: {relative}")


def pilot_ready(repo: Path) -> bool:
    pilot = read_json(repo / PILOT)
    state = pilot.get("status")
    if state == "failed":
        raise RuntimeError(f"Grouped engineering pilot failed: {pilot}")
    if state == "complete":
        return True
    session = subprocess.run(["tmux", "has-session", "-t", "grouped-profile-pilot"],
                             capture_output=True)
    if session.returncode:
        raise RuntimeError("Grouped engineering pilot has no live tmux session")
    return False


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    check_sources(repo)
    ready = pilot_ready(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "pilot_ready": ready,
                          "auditor_sha256": AUDITOR_SHA256}, sort_keys=True),
              flush=True)
        return
    status_path = repo / STATUS
    output = repo / OUTPUT
    if status_path.exists() or output.exists():
        raise FileExistsError("Grouped readiness queue or output already exists")
    started = time.monotonic()
    write_json(status_path, {"status": "waiting_for_pilot", "started_at": now()})
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped engineering pilot did not finish")
            time.sleep(args.poll_seconds)
            check_sources(repo)
            ready = pilot_ready(repo)
            write_json(status_path, {"status": "auditing" if ready else
                                     "waiting_for_pilot", "updated_at": now()})
        check_sources(repo)
        write_json(status_path, {"status": "auditing", "updated_at": now()})
        subprocess.run([str(repo / ".venv/bin/python"), str(repo / AUDITOR),
                        "--repository-root", str(repo), "--output", str(output)],
                       cwd=repo, check=True)
        result = read_json(output)
        if result.get("status") not in {"ready_for_recipe",
                                        "needs_training_stability_review"}:
            raise ValueError("Grouped readiness auditor did not finish")
        write_json(status_path, {"status": result["status"],
                                 "audit_sha256": sha256(output),
                                 "auditor_sha256": AUDITOR_SHA256,
                                 "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed",
                                 "error_type": type(error).__name__,
                                 "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid polling interval")
    return args


if __name__ == "__main__":
    run(parser())
