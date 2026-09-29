#!/usr/bin/env python3
"""Transfer the verified pressure-off seed-42 parent directly from H100 to A30.

Export waits for the H100 off-parent queue. A30 import waits for a manifest sent
last, checks every file independently, and publishes a separate receipt.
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
RUNTIME = Path(".runtime/factor-consequence-20260928")
PLAN = RUNTIME / "grouped_pressure_off_parent_plan_v2/plan.json"
AUDIT = RUNTIME / "grouped_pressure_initialization_effective_audit_v2.json"
QUEUE = RUNTIME / "grouped_pressure_off_parent_plan_v2/pressure_off_queue_status_v1.json"
TRANSFER = RUNTIME / "grouped_pressure_off_parent_transfer_v1"
FILES = ("config.json", "checkpoint.pth", "training_history.json", "training_complete.json")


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


def check_source(repo: Path, host: str) -> dict:
    if repo != REPOS[host]:
        raise ValueError("Pressure-off transfer is on the wrong isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Frozen pressure-off transfer checkout moved")
    plan_path = (repo / PLAN if host == "h100" else
                 repo / RUNTIME / "incoming_h100_pressure_off_prep_v2/plan.json")
    audit_path = (repo / AUDIT if host == "h100" else
                  repo / RUNTIME / "incoming_h100_pressure_off_prep_v2/audit.json")
    if sha256(plan_path) != PLAN_SHA256 or sha256(audit_path) != AUDIT_SHA256:
        raise ValueError("Pressure-off transfer plan or effective audit differs")
    plan = read_json(plan_path)
    if (plan.get("source_commit") != SOURCE_COMMIT or
            plan.get("trainer_effective_audit_sha256") != AUDIT_SHA256 or
            plan.get("seeds") != [42, 43, 44] or
            plan.get("confirmation_rows_used") != 0):
        raise ValueError("Pressure-off transfer research scope differs")
    return plan


def parent_files(repo: Path, plan: dict, queue: dict) -> list[Path]:
    item = plan["runs"]["42"]
    run = repo / item["config"]
    directory = run.parent
    receipt_path = directory / "training_complete.json"
    receipt = read_json(receipt_path)
    if (queue.get("status") != "complete" or
            queue.get("plan_sha256") != PLAN_SHA256 or
            queue.get("completed_seeds", {}).get("42", {}).get("completion_sha256") !=
            sha256(receipt_path) or receipt.get("status") != "complete"):
        raise ValueError("Pressure-off seed-42 parent queue/receipt differs")
    for name in FILES[:3]:
        path = directory / name
        artifact = receipt.get("artifacts", {}).get(name, {})
        if (path.is_symlink() or path.stat().st_size != artifact.get("size_bytes") or
                sha256(path) != artifact.get("sha256")):
            raise ValueError(f"Pressure-off seed-42 parent artifact differs: {name}")
    config = read_json(run)
    if (config.get("model_config", {}).get("pressure_enabled") is not False or
            digest_json(config["model_config"]) !=
            item["trainer_effective_off_model_config_sha256"]):
        raise ValueError("Transferred pressure-off seed-42 effective model differs")
    extra = [repo / PLAN, repo / AUDIT, repo / QUEUE,
             repo / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.log",
             repo / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.exit"]
    paths = [directory / name for name in FILES] + extra
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Pressure-off transfer has missing or symlinked input")
    return paths


def manifest_for(repo: Path, paths: list[Path]) -> dict:
    return {"stage": "grouped_pressure_off_parent_seed42_transfer_v1",
        "source_commit": SOURCE_COMMIT, "plan_sha256": PLAN_SHA256,
        "audit_sha256": AUDIT_SHA256, "seed": 42,
        "source_sha256": sha256(Path(__file__).resolve()),
        "files": {str(path.relative_to(repo)): {
            "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in paths}}


def transfer(repo: Path, paths: list[Path], manifest_path: Path) -> None:
    transfer_root = repo.parents[1]
    if repo != transfer_root / ".runtime/grouped-training-worktree":
        raise ValueError("Unexpected H100 transfer root")
    rsync = transfer_root / ".runtime/tools/rsync"
    config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not config.is_file():
        raise FileNotFoundError("Restricted H100-to-A30 rsync route is missing")
    base = [str(rsync), "-rltR", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config"]
    source_paths = ["./" + str(path.relative_to(transfer_root)) for path in paths]
    subprocess.run([*base, *source_paths, "a30-experiments:./"],
                   cwd=transfer_root, check=True)
    subprocess.run([*base, "./" + str(manifest_path.relative_to(transfer_root)),
                    "a30-experiments:./"], cwd=transfer_root, check=True)


def export(repo: Path, args: argparse.Namespace) -> None:
    plan = check_source(repo, "h100")
    transfer_root = repo.parents[1]
    if not (transfer_root / ".runtime/tools/rsync").is_file():
        raise FileNotFoundError("Restricted H100 rsync tool missing")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": "h100",
                          "queue_status": read_json(repo / QUEUE).get("status")}), flush=True)
        return
    root = repo / TRANSFER
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "export_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    state = {"status": "waiting_for_off_parent_queue", "started_at": datetime.now(timezone.utc).isoformat(),
             "source_sha256": sha256(Path(__file__).resolve())}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        while True:
            if time.monotonic() - started > args.timeout_seconds:
                raise TimeoutError("Pressure-off parent queue did not finish")
            queue = read_json(repo / QUEUE)
            if queue.get("status") == "failed":
                raise RuntimeError(f"Pressure-off parent queue failed: {queue}")
            if queue.get("status") == "complete":
                break
            if subprocess.run(["tmux", "has-session", "-t", "grouped-pressure-off-parents-v2"],
                              capture_output=True).returncode:
                raise RuntimeError("Pressure-off parent queue session disappeared")
            time.sleep(args.poll_seconds)
        paths = parent_files(repo, plan, queue)
        manifest = manifest_for(repo, paths)
        manifest_path = root / "manifest.json"
        write_json(manifest_path, manifest)
        transfer(repo, paths, manifest_path)
        write_json(status_path, {"status": "sent_unverified",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": sha256(manifest_path),
            "source_sha256": sha256(Path(__file__).resolve())})
        print(json.dumps({"status": "sent_unverified", "seed": 42}), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def import_parent(repo: Path, args: argparse.Namespace) -> None:
    plan = check_source(repo, "a30")
    if args.preflight_only:
        manifest = repo / TRANSFER / "manifest.json"
        print(json.dumps({"status": "preflight_ok", "host": "a30",
                          "manifest_present": manifest.is_file()}), flush=True)
        return
    root = repo / TRANSFER
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "import_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_manifest",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve())})
    started = time.monotonic()
    try:
        path = root / "manifest.json"
        while not path.is_file():
            if time.monotonic() - started > args.timeout_seconds:
                raise TimeoutError("Pressure-off seed-42 transfer manifest absent")
            time.sleep(args.poll_seconds)
        manifest = read_json(path)
        if (manifest.get("stage") != "grouped_pressure_off_parent_seed42_transfer_v1" or
                manifest.get("source_commit") != SOURCE_COMMIT or
                manifest.get("plan_sha256") != PLAN_SHA256 or
                manifest.get("audit_sha256") != AUDIT_SHA256 or
                manifest.get("source_sha256") != sha256(Path(__file__).resolve()) or
                manifest.get("seed") != 42 or not manifest.get("files")):
            raise ValueError("Pressure-off transfer manifest identity differs")
        files = manifest["files"]
        expected = set(str(item.relative_to(REPOS["h100"])) for item in
                       [REPOS["h100"] / PLAN, REPOS["h100"] / AUDIT,
                        REPOS["h100"] / QUEUE,
                        REPOS["h100"] / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.log",
                        REPOS["h100"] / RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.exit"])
        directory = Path(plan["runs"]["42"]["config"]).parent
        expected.update(str(directory / name) for name in FILES)
        if set(files) != expected:
            raise ValueError("Pressure-off transfer file inventory differs")
        for name, item in files.items():
            relative = Path(name)
            target = repo / relative
            if (relative.is_absolute() or ".." in relative.parts or
                    target.is_symlink() or not target.is_file() or
                    target.stat().st_size != item.get("bytes") or
                    sha256(target) != item.get("sha256")):
                raise ValueError(f"Pressure-off imported artifact differs: {name}")
        if (sha256(repo / PLAN) != PLAN_SHA256 or sha256(repo / AUDIT) != AUDIT_SHA256):
            raise ValueError("Pressure-off imported plan/audit differs")
        queue = read_json(repo / QUEUE)
        parent_files(repo, plan, queue)
        write_json(status_path, {"status": "verified",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": sha256(path),
            "seed42_checkpoint_sha256": files[str(directory / "checkpoint.pth")]["sha256"],
            "source_sha256": sha256(Path(__file__).resolve())})
        print(json.dumps({"status": "verified", "seed": 42}), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=("export", "import"))
    result.add_argument("--repository-root", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    command = parser()
    arguments = command.parse_args()
    if arguments.poll_seconds < 1 or arguments.timeout_seconds < 1:
        command.error("Invalid pressure-off transfer wait interval")
    root = Path(arguments.repository_root).resolve()
    (export if arguments.mode == "export" else import_parent)(root, arguments)
