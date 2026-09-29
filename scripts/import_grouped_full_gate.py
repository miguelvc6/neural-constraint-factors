#!/usr/bin/env python3
"""Pull A30's frozen grouped pilot, readiness audit and recipe onto H100."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from prepare_grouped_full_seed_plan import (
    FULL, PARENT_PLAN_SHA256, PILOT, READINESS, RUNTIME, SOURCE_COMMIT,
    SOURCES, STUDY, check_gate, check_recipe, read_json, sha256,
)


REPO = Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
REMOTE_WORKTREE = Path(".runtime/grouped-training-worktree")
QUEUE_STATUS = RUNTIME / "grouped_full_readiness_queue_status_v1.json"
RECIPE = FULL / "recipe_v1.json"
IMPORT_STATUS = FULL / "gate_import_status_v1.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def pull(transfer_root: Path, relative: Path, destination: Path) -> None:
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted A30 pull tools are absent")
    destination.parent.mkdir(parents=True, exist_ok=True)
    remote = "a30-experiments:./" + str(REMOTE_WORKTREE / relative)
    subprocess.run([str(rsync), "-rlt", "-e", "ssh -F .runtime/ssh/config",
                    remote, str(destination)], cwd=transfer_root, check=True)


def verify_staged(repo: Path, staging: Path, queue: dict) -> dict:
    pilot_path = staging / "pilot_status.json"
    audit_path = staging / "readiness_audit.json"
    recipe_path = staging / "recipe.json"
    plan_path = staging / "parent_plan.json"
    if sha256(plan_path) != PARENT_PLAN_SHA256 or sha256(repo / STUDY / "plan.json") != PARENT_PLAN_SHA256:
        raise ValueError("A30 and H100 grouped parent plans differ")
    pilot = read_json(pilot_path)
    audit = read_json(audit_path)
    recipe = read_json(recipe_path)
    check_recipe(recipe)
    if (queue.get("status") != "ready_for_recipe" or
            queue.get("audit_sha256") != sha256(audit_path) or
            pilot.get("status") != "complete" or
            audit.get("status") != "ready_for_recipe" or
            audit.get("pilot_status_sha256") != sha256(pilot_path) or
            audit.get("parent_plan_sha256") != PARENT_PLAN_SHA256 or
            recipe.get("pilot_status_sha256") != sha256(pilot_path) or
            recipe.get("readiness_audit_sha256") != sha256(audit_path) or
            recipe.get("profile_audit_sha256") != audit.get("profile_audit_sha256") or
            recipe.get("source_commit") != SOURCE_COMMIT):
        raise ValueError("A30 grouped full gate receipts disagree")
    for name, relative in SOURCES.items():
        if sha256(repo / relative) != recipe["source_sha256"][name]:
            raise ValueError(f"H100 grouped full source differs: {name}")
    return {"pilot_sha256": sha256(pilot_path),
            "readiness_audit_sha256": sha256(audit_path),
            "recipe_sha256": sha256(recipe_path),
            "parent_plan_sha256": PARENT_PLAN_SHA256}


def publish(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError(f"H100 grouped gate file already differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if repo != REPO:
        raise ValueError("Grouped full gate import requires H100 isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("H100 grouped checkout moved")
    transfer_root = repo.parents[1]
    staging = repo / FULL / "incoming_a30_gate_v1"
    staging.mkdir(parents=True, exist_ok=True)
    queue_path = staging / "readiness_queue_status.json"
    pull(transfer_root, QUEUE_STATUS, queue_path)
    queue = read_json(queue_path)
    if queue.get("status") == "failed":
        raise RuntimeError(f"A30 grouped readiness failed: {queue}")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "a30_readiness": queue.get("status"),
                          "local_recipe_exists": (repo / RECIPE).is_file()},
                         sort_keys=True), flush=True)
        return
    if queue.get("status") != "ready_for_recipe":
        raise RuntimeError("A30 grouped readiness has not passed")
    for relative, name in ((STUDY / "plan.json", "parent_plan.json"),
                           (PILOT, "pilot_status.json"),
                           (READINESS, "readiness_audit.json"),
                           (RECIPE, "recipe.json")):
        pull(transfer_root, relative, staging / name)
    hashes = verify_staged(repo, staging, queue)
    receipt_path = repo / IMPORT_STATUS
    if receipt_path.exists():
        previous = read_json(receipt_path)
        if previous.get("status") != "verified" or any(
                previous.get(key) != value for key, value in hashes.items()):
            raise ValueError("Existing H100 grouped gate import differs")
    for name, relative in (("pilot_status.json", PILOT),
                           ("readiness_audit.json", READINESS),
                           ("recipe.json", RECIPE)):
        publish(staging / name, repo / relative)
    check_gate(repo, read_json(repo / RECIPE))
    if not receipt_path.exists():
        write_json(receipt_path, {"status": "verified", **hashes,
                                  "source_commit": SOURCE_COMMIT,
                                  "verified_at": now()})
    print(json.dumps({"status": "verified", **hashes}, sort_keys=True), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
