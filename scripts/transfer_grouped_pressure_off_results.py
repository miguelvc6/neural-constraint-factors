#!/usr/bin/env python3
"""Send completed H100 pressure-off seeds 43/44 to A30, manifest last."""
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
OFF_PLAN_SHA256 = "8e161b8788582ea8aa0926d410d1262fa02123d41872ea037ba66c5bce17bae9"
RUNTIME = Path(".runtime/factor-consequence-20260928")
OFF = RUNTIME / "grouped_pressure_off_consequence_v1"
PARENTS = RUNTIME / "grouped_pressure_off_parent_plan_v2"
FULL = RUNTIME / "grouped_full_consequence_v1"
TRANSFER = OFF / "result_transfer_h100_v1"
SEEDS = (43, 44)
ORIGINAL_TRANSFER_SHA256 = "564afed8ae42c05549a04a4fff21ccbe54d8c7ba1f748c90e4f71f153caa7f4d"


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
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                   allow_nan=False) + "\n")
    temporary.replace(path)


def check_source(repo: Path, host: str) -> None:
    if repo != REPOS[host]:
        raise ValueError("Pressure-off result transfer is on the wrong isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    plan_path = (repo / PARENTS / "plan.json" if host == "h100" else
                 repo / RUNTIME / "incoming_h100_pressure_off_prep_v2/plan.json")
    if commit != SOURCE_COMMIT or sha256(plan_path) != OFF_PLAN_SHA256:
        raise ValueError("Pressure-off result transfer source or parent plan differs")


def source_roots(repo: Path) -> list[Path]:
    plan = read_json(repo / PARENTS / "plan.json")
    paths = [repo / OFF / "queue_h100_status_v1.json",
             repo / PARENTS / "pressure_off_queue_status_v1.json"]
    for seed in SEEDS:
        result = repo / OFF / f"seed{seed}"
        parent = (repo / plan["runs"][str(seed)]["config"]).parent
        paths.extend([parent, result / "head_a1", result / "joint_a1",
                      result / "replay_a1", result / "paired_pressure_analysis_v1.json",
                      repo / OFF / "plans" / f"h100_seed{seed}.json",
                      repo / OFF / "runner" / f"h100-seed{seed}.json",
                      repo / OFF / "runner/logs" / f"h100-seed{seed}",
                      repo / PARENTS / f"seed{seed}.log",
                      repo / PARENTS / f"seed{seed}.exit"])
        original_log = repo / OFF / f"queue_h100_seed{seed}.log"
        recovery = repo / OFF / "comparison_recovery_v2" / f"seed{seed}/manifest.json"
        if recovery.is_file():
            receipt = read_json(recovery)
            if (receipt.get("seed") != seed or
                    receipt.get("scientific_training_and_replay_jobs_changed") is not False):
                raise ValueError("Unexpected pressure comparison recovery receipt")
            # A seed first started by the recovery controller has no original
            # coordinator log. Preserve its real recovery log instead.
            if original_log.is_file():
                paths.append(original_log)
            elif receipt.get("original_ledger_sha256") is not None:
                raise ValueError("Missing original coordinator log for a recovered seed")
            paths.append(recovery.parent)
            paths.append(repo / OFF / f"queue_h100_seed{seed}_recovery_v2.log")
        else:
            paths.append(original_log)
    return paths


def begin_waiter(repo: Path, args: argparse.Namespace, host: str,
                 status_path: Path, state: dict) -> None:
    if status_path.exists():
        previous = read_json(status_path)
        waiting = "waiting_for_off_results" if host == "h100" else "waiting_for_manifest"
        if (not args.resume_waiter or previous.get("status") != waiting or
                previous.get("source_sha256") != ORIGINAL_TRANSFER_SHA256 or
                (repo / TRANSFER / "manifest.json").exists()):
            raise FileExistsError("Only an untouched original transfer waiter can be resumed")
        archive = repo / TRANSFER / "waiting_transfer_recovery_v2" / f"{host}_status_v1.json"
        if archive.exists():
            raise FileExistsError("Transfer waiter recovery already attempted")
        write_json(archive, previous)
        state["superseded_waiter_status_sha256"] = sha256(archive)
    elif args.resume_waiter:
        raise FileNotFoundError("No original transfer waiter to resume")
    write_json(status_path, state)


def inventory(repo: Path, roots: list[Path]) -> dict:
    files = {}
    for root in roots:
        if not root.exists() or root.is_symlink():
            raise ValueError(f"Missing or symlinked pressure-off result: {root}")
        candidates = sorted(root.rglob("*")) if root.is_dir() else [root]
        for path in candidates:
            if path.is_symlink():
                raise ValueError(f"Symlink in pressure-off result bundle: {path}")
            if path.is_dir():
                continue
            if (not path.is_file() or path.name.endswith(".tmp") or
                    ".pending." in path.name or ".rsync-partial" in path.parts):
                raise ValueError(f"Incomplete pressure-off result: {path}")
            relative = str(path.relative_to(repo))
            if relative in files:
                raise ValueError(f"Duplicate pressure-off result file: {relative}")
            files[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    if not files:
        raise ValueError("Empty pressure-off result transfer")
    return files


def verify_completed_h100(repo: Path) -> dict:
    status_path = repo / OFF / "queue_h100_status_v1.json"
    status = read_json(status_path)
    if (status.get("status") != "complete" or
            status.get("host") != "h100" or
            set(status.get("completed_seeds", {})) != {"43", "44"}):
        raise ValueError("H100 pressure-off consequence queue is incomplete")
    parent_queue = read_json(repo / PARENTS / "pressure_off_queue_status_v1.json")
    if parent_queue.get("status") != "complete":
        raise ValueError("H100 pressure-off parents are incomplete")
    plan = read_json(repo / PARENTS / "plan.json")
    for seed in SEEDS:
        root = repo / OFF / f"seed{seed}"
        plan_path = repo / OFF / "plans" / f"h100_seed{seed}.json"
        ledger_path = repo / OFF / "runner" / f"h100-seed{seed}.json"
        completion = status["completed_seeds"][str(seed)]
        ledger = read_json(ledger_path)
        analysis = read_json(root / "paired_pressure_analysis_v1.json")
        parent = (repo / plan["runs"][str(seed)]["config"]).parent
        parent_receipt = read_json(parent / "training_complete.json")
        if (completion.get("plan_sha256") != sha256(plan_path) or
                completion.get("ledger_sha256") != sha256(ledger_path) or
                completion.get("comparison_sha256") != sha256(root / "paired_pressure_analysis_v1.json") or
                ledger.get("status") != "complete" or
                analysis.get("status") != "complete" or
                analysis.get("analyses", {}).get("all", {}).get("rows") != 15_659 or
                parent_receipt.get("status") != "complete" or
                parent_queue["completed_seeds"][str(seed)]["completion_sha256"] !=
                sha256(parent / "training_complete.json")):
            raise ValueError(f"H100 pressure-off seed {seed} result differs")
    return status


def manifest_for(repo: Path, files: dict, status: dict) -> dict:
    return {"stage": "grouped_pressure_off_h100_results_v1",
        "source_commit": SOURCE_COMMIT, "off_parent_plan_sha256": OFF_PLAN_SHA256,
        "seeds": list(SEEDS), "queue_status_sha256": sha256(repo / OFF / "queue_h100_status_v1.json"),
        "primary_recipe_sha256": sha256(repo / FULL / "recipe_v1.json"),
        "source_sha256": sha256(Path(__file__).resolve()), "files": files}


def rsync_transfer(repo: Path, roots: list[Path], manifest_path: Path) -> None:
    transfer_root = repo.parents[1]
    if repo != transfer_root / ".runtime/grouped-training-worktree":
        raise ValueError("Unexpected H100 pressure-off transfer root")
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted H100-to-A30 transfer route missing")
    base = [str(rsync), "-rltR", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config"]
    source = ["./" + str(path.relative_to(transfer_root)) for path in roots]
    subprocess.run([*base, *source, "a30-experiments:./"],
                   cwd=transfer_root, check=True)
    subprocess.run([*base, "./" + str(manifest_path.relative_to(transfer_root)),
                    "a30-experiments:./"], cwd=transfer_root, check=True)


def export(repo: Path, args: argparse.Namespace) -> None:
    check_source(repo, "h100")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": "h100",
            "queue_status": read_json(repo / OFF / "queue_h100_status_v1.json").get("status")}), flush=True)
        return
    root = repo / TRANSFER
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "export_status.json"
    begin_waiter(repo, args, "h100", status_path, {"status": "waiting_for_off_results",
        "source_sha256": sha256(Path(__file__).resolve()), "started_at": now()})
    started = time.monotonic()
    try:
        while True:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("H100 pressure-off consequence queue did not finish")
            queue = read_json(repo / OFF / "queue_h100_status_v1.json")
            recovery_live = subprocess.run(["tmux", "has-session", "-t",
                "=grouped-pressure-off-consequence-recovery-h100"], capture_output=True).returncode == 0
            canonical_live = subprocess.run(["tmux", "has-session", "-t",
                "=grouped-pressure-off-consequence-h100"], capture_output=True).returncode == 0
            if queue.get("status") == "failed" and not recovery_live:
                raise RuntimeError(f"H100 pressure-off consequence queue failed: {queue}")
            if queue.get("status") == "complete":
                break
            if not canonical_live and not recovery_live:
                raise RuntimeError("H100 pressure-off consequence queue session missing")
            time.sleep(args.poll_seconds)
        status = verify_completed_h100(repo)
        roots = source_roots(repo)
        files = inventory(repo, roots)
        manifest = manifest_for(repo, files, status)
        manifest_path = root / "manifest.json"
        write_json(manifest_path, manifest)
        rsync_transfer(repo, roots, manifest_path)
        write_json(status_path, {"status": "sent_unverified",
            "manifest_sha256": sha256(manifest_path),
            "source_sha256": sha256(Path(__file__).resolve()), "completed_at": now()})
        print(json.dumps({"status": "sent_unverified", "seeds": SEEDS}), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": now()})
        raise


def verify_import(repo: Path, manifest: dict) -> None:
    if (manifest.get("stage") != "grouped_pressure_off_h100_results_v1" or
            manifest.get("source_commit") != SOURCE_COMMIT or
            manifest.get("off_parent_plan_sha256") != OFF_PLAN_SHA256 or
            manifest.get("seeds") != list(SEEDS) or
            manifest.get("source_sha256") != sha256(Path(__file__).resolve()) or
            manifest.get("primary_recipe_sha256") != sha256(repo / FULL / "recipe_v1.json")):
        raise ValueError("Imported pressure-off H100 manifest identity differs")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Imported pressure-off H100 result manifest is empty")
    expected = set(inventory(repo, source_roots(repo)))
    if set(files) != expected:
        raise ValueError("Imported pressure-off H100 file inventory differs")
    for name, item in files.items():
        relative = Path(name)
        path = repo / relative
        if (relative.is_absolute() or ".." in relative.parts or
                path.is_symlink() or not path.is_file() or
                path.stat().st_size != item.get("bytes") or
                sha256(path) != item.get("sha256")):
            raise ValueError(f"Imported pressure-off H100 artifact differs: {name}")
    queue = read_json(repo / OFF / "queue_h100_status_v1.json")
    if (sha256(repo / OFF / "queue_h100_status_v1.json") !=
            manifest["queue_status_sha256"] or
            queue.get("status") != "complete"):
        raise ValueError("Imported pressure-off H100 queue receipt differs")
    verify_completed_h100(repo)


def import_results(repo: Path, args: argparse.Namespace) -> None:
    check_source(repo, "a30")
    manifest_path = repo / TRANSFER / "manifest.json"
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": "a30",
            "manifest_present": manifest_path.is_file()}), flush=True)
        return
    root = repo / TRANSFER
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "import_status.json"
    begin_waiter(repo, args, "a30", status_path, {"status": "waiting_for_manifest",
        "source_sha256": sha256(Path(__file__).resolve()), "started_at": now()})
    started = time.monotonic()
    try:
        while not manifest_path.is_file():
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("H100 pressure-off result manifest absent")
            time.sleep(args.poll_seconds)
        manifest = read_json(manifest_path)
        verify_import(repo, manifest)
        write_json(status_path, {"status": "verified",
            "manifest_sha256": sha256(manifest_path),
            "queue_status_sha256": manifest["queue_status_sha256"],
            "source_sha256": sha256(Path(__file__).resolve()),
            "completed_at": now()})
        print(json.dumps({"status": "verified", "seeds": SEEDS}), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=("export", "import"))
    result.add_argument("--repository-root", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=1209600)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--resume-waiter", action="store_true",
                        help="Preserve and supersede the untouched original waiting transfer")
    return result


if __name__ == "__main__":
    command = parser()
    arguments = command.parse_args()
    if arguments.poll_seconds < 1 or arguments.timeout_seconds < 1:
        command.error("Pressure-off result transfer intervals must be positive")
    root = Path(arguments.repository_root).resolve()
    (export if arguments.mode == "export" else import_results)(root, arguments)
