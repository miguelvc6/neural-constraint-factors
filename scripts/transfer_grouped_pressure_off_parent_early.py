#!/usr/bin/env python3
"""Transfer the verified seed-42 pressure-off parent as soon as it completes.

This changes only scheduling. The H100 parent queue continues training seeds
43/44, while the A30 uses the unchanged seed-42 pressure-off consequence plan.
The manifest is sent last and every imported byte is checked before publishing
the existing A30 dependency receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


REPOS = {
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PLAN_SHA256 = "8e161b8788582ea8aa0926d410d1262fa02123d41872ea037ba66c5bce17bae9"
AUDIT_SHA256 = "840f385122eccc1732cf1f8453d6eef9233581a1422a04eb0088a45e77f0a792"
V1_SOURCE_SHA256 = "931d48d0e59665fd0805740bab44718b6d62dc2ad4807ca5b79ecb84a5a1fad4"
RUNTIME = Path(".runtime/factor-consequence-20260928")
PLAN = RUNTIME / "grouped_pressure_off_parent_plan_v2/plan.json"
AUDIT = RUNTIME / "grouped_pressure_initialization_effective_audit_v2.json"
QUEUE = RUNTIME / "grouped_pressure_off_parent_plan_v2/pressure_off_queue_status_v1.json"
V1_SOURCE = RUNTIME / "transfer_grouped_pressure_off_parent_v1.py"
TRANSFER = RUNTIME / "grouped_pressure_off_parent_transfer_v1"
MANIFEST = TRANSFER / "manifest_early_v3.json"
SNAPSHOT = TRANSFER / "seed42_queue_snapshot_early_v3.json"
PARENT_FILES = ("config.json", "checkpoint.pth", "training_history.json",
                "training_complete.json")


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


def digest_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def preflight(repo: Path, host: str) -> dict:
    if repo != REPOS[host]:
        raise ValueError("Early transfer is on the wrong isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / V1_SOURCE) != V1_SOURCE_SHA256:
        raise ValueError("Frozen checkout or original transfer source differs")
    prepared = (RUNTIME / "incoming_h100_pressure_off_prep_v2" if host == "a30"
                else None)
    plan_path = repo / (prepared / "plan.json" if prepared else PLAN)
    audit_path = repo / (prepared / "audit.json" if prepared else AUDIT)
    if sha256(plan_path) != PLAN_SHA256 or sha256(audit_path) != AUDIT_SHA256:
        raise ValueError("Prepared pressure-off plan or audit differs")
    plan = read_json(plan_path)
    if (plan.get("source_commit") != SOURCE_COMMIT or
            plan.get("trainer_effective_audit_sha256") != AUDIT_SHA256 or
            plan.get("seeds") != [42, 43, 44] or
            plan.get("confirmation_rows_used") != 0):
        raise ValueError("Pressure-off research contract differs")
    return plan


def parent_paths(repo: Path, plan: dict, record: dict) -> list[Path]:
    item = plan["runs"]["42"]
    directory = (repo / item["config"]).parent
    receipt_path = directory / "training_complete.json"
    receipt = read_json(receipt_path)
    if (receipt.get("status") != "complete" or
            record.get("completion_sha256") != sha256(receipt_path) or
            record.get("checkpoint_sha256") !=
            receipt.get("artifacts", {}).get("checkpoint.pth", {}).get("sha256")):
        raise ValueError("Seed-42 queue and completion receipt differ")
    for name in PARENT_FILES[:3]:
        path = directory / name
        artifact = receipt.get("artifacts", {}).get(name, {})
        if (path.is_symlink() or not path.is_file() or
                path.stat().st_size != artifact.get("size_bytes") or
                sha256(path) != artifact.get("sha256")):
            raise ValueError(f"Seed-42 parent artifact differs: {name}")
    config = read_json(directory / "config.json")
    if (config.get("model_config", {}).get("pressure_enabled") is not False or
            digest_json(config["model_config"]) !=
            item["trainer_effective_off_model_config_sha256"]):
        raise ValueError("Seed-42 pressure-off model configuration differs")
    log = repo / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.log"
    exit_path = repo / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.exit"
    if (not log.is_file() or log.is_symlink() or exit_path.is_symlink() or
            exit_path.read_text().strip() != "0"):
        raise ValueError("Seed-42 parent log or exit receipt differs")
    return [directory / name for name in PARENT_FILES] + [log, exit_path]


def seed42_record(repo: Path) -> tuple[dict, dict]:
    queue_path = repo / QUEUE
    queue = read_json(queue_path)
    if queue.get("status") == "failed":
        raise RuntimeError("Pressure-off parent queue failed")
    if queue.get("plan_sha256") != PLAN_SHA256:
        raise ValueError("Pressure-off parent queue plan differs")
    record = queue.get("completed_seeds", {}).get("42")
    return queue, record


def restricted_transfer(repo: Path, paths: list[Path], manifest: Path) -> None:
    transfer_root = repo.parents[1]
    rsync = transfer_root / ".runtime/tools/rsync"
    config = transfer_root / ".runtime/ssh/config"
    if (repo != transfer_root / ".runtime/grouped-training-worktree" or
            not rsync.is_file() or not config.is_file()):
        raise ValueError("Restricted H100-to-A30 transfer route differs")
    base = [str(rsync), "-rltR", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config"]
    sources = ["./" + str(path.relative_to(transfer_root)) for path in paths]
    subprocess.run([*base, *sources, "a30-experiments:./"],
                   cwd=transfer_root, check=True)
    subprocess.run([*base, "./" + str(manifest.relative_to(transfer_root)),
                    "a30-experiments:./"], cwd=transfer_root, check=True)


def retire_waiter(repo: Path, session: str) -> None:
    """Stop only the original transfer waiter after its replacement succeeds."""
    # A bare tmux target may match the replacement's longer session name.
    # Exact matching prevents mistaking our own session for the old waiter.
    target = "=" + session
    result = subprocess.run(["tmux", "has-session", "-t", target],
                            capture_output=True)
    if result.returncode:
        return
    subprocess.run(["tmux", "kill-session", "-t", target], capture_output=True)
    if subprocess.run(["tmux", "has-session", "-t", target],
                      capture_output=True).returncode == 0:
        raise RuntimeError(f"Original transfer waiter remained live: {session}")


def publish_import_receipt(repo: Path, dependency: Path, early_status: Path,
                           receipt: dict) -> None:
    """Publish the valid dependency before retiring its old session.

    The consequence queue may start immediately after publication. Cleanup
    errors therefore belong only to the transfer controller's own status and
    must never revoke or rewrite the already verified dependency receipt.
    """
    write_json(dependency, receipt)
    try:
        retire_waiter(repo, "grouped-pressure-off-import")
    except Exception as error:
        write_json(early_status, {**receipt, "status": "verified_cleanup_pending",
            "cleanup_error": str(error), "updated_at": now()})
        raise
    write_json(early_status, {**receipt, "original_waiter_retired": True})


def export(repo: Path, plan: dict, args: argparse.Namespace) -> None:
    status_path = repo / TRANSFER / "early_export_status_v3.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_seed42", "started_at": now()})
    began = time.monotonic()
    try:
        while True:
            queue, record = seed42_record(repo)
            if record is not None:
                break
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("Pressure-off seed-42 parent did not complete")
            if subprocess.run(["tmux", "has-session", "-t",
                           "grouped-pressure-off-parents-v2"],
                          capture_output=True).returncode:
                raise RuntimeError("Pressure-off parent queue is not live")
            time.sleep(args.poll_seconds)
        paths = parent_paths(repo, plan, record)
        snapshot = repo / SNAPSHOT
        write_json(snapshot, {"status": "seed42_complete", "seed": 42,
            "plan_sha256": PLAN_SHA256, "queue_sha256": sha256(repo / QUEUE),
            "queue_status_at_snapshot": queue["status"],
            "seed42_record": record, "created_at": now()})
        paths = [repo / PLAN, repo / AUDIT, *paths, snapshot]
        files = {str(path.relative_to(repo)): {
            "sha256": sha256(path), "bytes": path.stat().st_size} for path in paths}
        manifest_path = repo / MANIFEST
        write_json(manifest_path, {"stage": "grouped_pressure_off_parent_seed42_early_v3",
            "source_commit": SOURCE_COMMIT, "source_sha256": sha256(Path(__file__).resolve()),
            "plan_sha256": PLAN_SHA256, "audit_sha256": AUDIT_SHA256,
            "seed": 42, "files": files, "created_at": now()})
        restricted_transfer(repo, paths, manifest_path)
        original = repo / TRANSFER / "export_status.json"
        if read_json(original).get("status") != "waiting_for_off_parent_queue":
            raise ValueError("Original H100 exporter left its waiting state")
        retire_waiter(repo, "grouped-pressure-off-export")
        write_json(original, {"status": "superseded_by_early_v3",
            "manifest_sha256": sha256(manifest_path), "updated_at": now()})
        write_json(status_path, {"status": "sent_unverified",
            "source_sha256": sha256(Path(__file__).resolve()),
            "manifest_sha256": sha256(manifest_path), "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": now()})
        raise


def import_parent(repo: Path, plan: dict, args: argparse.Namespace) -> None:
    early_status = repo / TRANSFER / "early_import_status_v3.json"
    dependency = repo / TRANSFER / "import_status.json"
    if early_status.exists() or read_json(dependency).get("status") != "waiting_for_manifest":
        raise ValueError("Original A30 transfer waiter is not in its expected state")
    write_json(early_status, {"status": "waiting_for_manifest", "started_at": now()})
    began = time.monotonic()
    try:
        manifest_path = repo / MANIFEST
        while not manifest_path.is_file():
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("Early seed-42 transfer manifest absent")
            time.sleep(args.poll_seconds)
        manifest = read_json(manifest_path)
        if (manifest.get("stage") != "grouped_pressure_off_parent_seed42_early_v3" or
                manifest.get("source_commit") != SOURCE_COMMIT or
                manifest.get("source_sha256") != sha256(Path(__file__).resolve()) or
                manifest.get("plan_sha256") != PLAN_SHA256 or
                manifest.get("audit_sha256") != AUDIT_SHA256 or
                manifest.get("seed") != 42):
            raise ValueError("Early transfer manifest identity differs")
        directory = Path(plan["runs"]["42"]["config"]).parent
        expected = {str(path) for path in (PLAN, AUDIT, SNAPSHOT,
                    RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.log",
                    RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.exit",
                    *(directory / name for name in PARENT_FILES))}
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != expected:
            raise ValueError("Early transfer file inventory differs")
        for name, item in files.items():
            relative = Path(name)
            path = repo / relative
            if (relative.is_absolute() or ".." in relative.parts or
                    path.is_symlink() or not path.is_file() or
                    path.stat().st_size != item.get("bytes") or
                    sha256(path) != item.get("sha256")):
                raise ValueError(f"Early transfer artifact differs: {name}")
        if sha256(repo / PLAN) != PLAN_SHA256 or sha256(repo / AUDIT) != AUDIT_SHA256:
            raise ValueError("Imported pressure-off plan or audit differs")
        snapshot = read_json(repo / SNAPSHOT)
        if (snapshot.get("status") != "seed42_complete" or
                snapshot.get("plan_sha256") != PLAN_SHA256 or
                snapshot.get("seed") != 42 or
                not isinstance(snapshot.get("queue_sha256"), str)):
            raise ValueError("Seed-42 queue snapshot differs")
        parent_paths(repo, plan, snapshot["seed42_record"])
        receipt = {"status": "verified", "seed": 42,
            "source_sha256": sha256(Path(__file__).resolve()),
            "manifest_sha256": sha256(manifest_path),
            "queue_snapshot_sha256": sha256(repo / SNAPSHOT),
            "seed42_checkpoint_sha256": files[str(directory / "checkpoint.pth")]["sha256"],
            "completed_at": now()}
        if read_json(dependency).get("status") != "waiting_for_manifest":
            raise ValueError("Original A30 importer left its waiting state")
    except Exception as error:
        failure = {"status": "failed", "error_type": type(error).__name__,
                   "error": str(error), "updated_at": now()}
        write_json(dependency, failure)
        write_json(early_status, failure)
        raise
    publish_import_receipt(repo, dependency, early_status, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "import"))
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=604800)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        parser.error("Early transfer wait intervals must be positive")
    repo = Path(args.repository_root).resolve()
    plan = preflight(repo, "h100" if args.mode == "export" else "a30")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "mode": args.mode,
            "seed": 42, "source_commit": SOURCE_COMMIT}, sort_keys=True), flush=True)
        return
    (export if args.mode == "export" else import_parent)(repo, plan, args)


if __name__ == "__main__":
    main()
