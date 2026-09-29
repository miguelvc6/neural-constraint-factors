#!/usr/bin/env python3
"""Recover the H100 full queue after its completed-transfer watcher race.

This controller keeps the original failure immutable under recovery_h100_v1,
then resumes the same frozen recipe with a coordinator-only wait fix. It does
not change the parent checkpoints, cache builder, training, or evaluation jobs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


REPO = Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
RUNTIME = Path(".runtime/factor-consequence-20260928")
FULL = RUNTIME / "grouped_full_consequence_v1"
RELEASE = FULL / "release_h100_status_v1.json"
QUEUE = FULL / "queue_h100_status.json"
RECIPE = FULL / "recipe_v1.json"
GATE = FULL / "gate_import_status_v1.json"
ORIGINAL_QUEUE_SOURCE = RUNTIME / "queue_grouped_full_seeds_v1.py"
REPAIRED_QUEUE_SOURCE = RUNTIME / "queue_grouped_full_seeds_recovery_v2.py"
RECOVERY = FULL / "recovery_h100_v1"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RECIPE_SHA256 = "5d34e57dfc5e496da45dfa0604f57ccec929f3481a6a0d1485d49f9099a6fbcb"
ORIGINAL_RELEASE_SHA256 = "40fbdcaf648288ce32c6048eaced80b47f50b6dec1aa780c495b5d23904fdd64"
ORIGINAL_QUEUE_SHA256 = "cf312700ed013f30ecfadf2f3d946bdbbaea5b0d16b9d9743ac3cdfb4cf90d41"
REPAIRED_QUEUE_SHA256 = "3a58e4b4de933e444500e5f7c29bbc5ed9dea139509e9ab758142e3e1de5da69"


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def inspect(repo: Path) -> tuple[dict, dict]:
    if repo != REPO or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != SOURCE_COMMIT:
        raise ValueError("Recovery requires the unchanged H100 source checkout")
    for relative, expected in ((RECIPE, RECIPE_SHA256),
                               (ORIGINAL_QUEUE_SOURCE, ORIGINAL_QUEUE_SHA256),
                               (REPAIRED_QUEUE_SOURCE, REPAIRED_QUEUE_SHA256)):
        if sha256(repo / relative) != expected:
            raise ValueError(f"Recovery source differs: {relative}")
    gate = read_json(repo / GATE)
    if gate.get("status") != "verified" or gate.get("recipe_sha256") != RECIPE_SHA256:
        raise ValueError("H100 received gate is not verified")
    release = read_json(repo / RELEASE)
    queue = read_json(repo / QUEUE)
    if (release.get("status") != "failed" or
            release.get("source_sha256") != ORIGINAL_RELEASE_SHA256 or
            release.get("recipe_sha256") != RECIPE_SHA256 or
            release.get("host") != "h100" or release.get("seeds") != [43, 44] or
            queue.get("status") != "failed" or
            queue.get("recipe_sha256") != RECIPE_SHA256 or
            queue.get("host") != "h100" or queue.get("seeds") != [43, 44] or
            queue.get("completed_seeds") != {} or
            "['a1 parent']" not in queue.get("error", "") or
            "grouped-parent-b0-import-v3 is absent" not in queue.get("error", "")):
        raise ValueError("H100 release did not fail at the known coordinator race")
    for seed in (43, 44):
        if (repo / FULL / "plans" / f"h100_seed{seed}.json").exists():
            raise ValueError("A H100 full seed already had a plan before recovery")
    return release, queue


def snapshot_failure(repo: Path, release: dict, queue: dict) -> dict:
    directory = repo / RECOVERY
    directory.mkdir(parents=True, exist_ok=False)
    files = {"failed_release_status.json": repo / RELEASE,
             "failed_queue_status.json": repo / QUEUE,
             "failed_release_queue.log": repo / FULL / "release_h100_queue.log"}
    hashes = {}
    for name, origin in files.items():
        destination = directory / name
        shutil.copy2(origin, destination)
        if sha256(destination) != sha256(origin):
            raise ValueError(f"Recovery failed to preserve {name}")
        hashes[name] = sha256(destination)
    manifest = {"stage": "grouped_h100_release_coordinator_recovery_v1",
                "created_at": now(), "source_commit": SOURCE_COMMIT,
                "recipe_sha256": RECIPE_SHA256,
                "original_release_source_sha256": ORIGINAL_RELEASE_SHA256,
                "original_queue_source_sha256": ORIGINAL_QUEUE_SHA256,
                "repaired_queue_source_sha256": REPAIRED_QUEUE_SHA256,
                "controller_source_sha256": sha256(Path(__file__).resolve()),
                "failed_artifact_sha256": hashes,
                "failure": queue["error"],
                "research_jobs_changed": False}
    write_json(directory / "manifest.json", manifest)
    return manifest


def completed_queue(repo: Path) -> dict:
    queue = read_json(repo / QUEUE)
    if (queue.get("status") != "complete" or
            queue.get("recipe_sha256") != RECIPE_SHA256 or
            set(queue.get("completed_seeds", {})) != {"43", "44"}):
        raise ValueError("Recovered H100 queue is incomplete")
    for seed in (43, 44):
        plan = repo / FULL / "plans" / f"h100_seed{seed}.json"
        ledger = repo / FULL / "runner" / f"h100-seed{seed}.json"
        manifest = repo / FULL / f"export_h100_seed{seed}_v1/manifest.json"
        item = queue["completed_seeds"][str(seed)]
        if (item.get("plan_sha256") != sha256(plan) or
                item.get("ledger_sha256") != sha256(ledger) or
                item.get("export_manifest_sha256") != sha256(manifest) or
                item.get("transfer_status") != "sent_unverified" or
                read_json(ledger).get("status") != "complete"):
            raise ValueError(f"Recovered H100 seed {seed} artifacts differ")
    return queue


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    release, queue = inspect(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "recipe_sha256": RECIPE_SHA256,
                          "known_failure": queue["error"],
                          "repair_source_sha256": REPAIRED_QUEUE_SHA256}), flush=True)
        return
    lock_path = repo / FULL / "recovery_h100.lock"
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = snapshot_failure(repo, release, queue)
    manifest_hash = sha256(repo / RECOVERY / "manifest.json")
    recovery = {"manifest_sha256": manifest_hash,
                "controller_source_sha256": manifest["controller_source_sha256"],
                "repaired_queue_source_sha256": REPAIRED_QUEUE_SHA256,
                "failed_release_status_sha256":
                    manifest["failed_artifact_sha256"]["failed_release_status.json"],
                "failed_queue_status_sha256":
                    manifest["failed_artifact_sha256"]["failed_queue_status.json"]}
    state = {**release, "status": "recovering", "recovery": recovery,
             "updated_at": now()}
    write_json(repo / RELEASE, state)
    write_json(repo / RECOVERY / "controller_status.json",
               {"status": "running", "started_at": now(), **recovery})
    try:
        command = [str(repo / ".venv/bin/python"),
                   str(repo / REPAIRED_QUEUE_SOURCE),
                   "--repository-root", str(repo), "--host", "h100",
                   "--seeds", "43,44", "--recipe", str(repo / RECIPE),
                   "--resume"]
        with (repo / RECOVERY / "queue.log").open("x") as stream:
            result = subprocess.run(command, cwd=repo, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Repaired H100 queue exited {result.returncode}")
        completed_queue(repo)
        state.update(status="complete", completed_at=now(), updated_at=now())
        state.pop("error", None)
        state.pop("error_type", None)
        write_json(repo / RELEASE, state)
        write_json(repo / RECOVERY / "controller_status.json",
                   {"status": "complete", "completed_at": now(), **recovery,
                    "queue_status_sha256": sha256(repo / QUEUE)})
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(repo / RELEASE, state)
        write_json(repo / RECOVERY / "controller_status.json",
                   {"status": "failed", "error_type": type(error).__name__,
                    "error": str(error), "updated_at": now(), **recovery})
        raise


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--preflight-only", action="store_true")
    return result.parse_args()


if __name__ == "__main__":
    run(parser())
