#!/usr/bin/env python3
"""Pull queue-verified grouped B0 parents from A30 into the H100 worktree."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

from verify_grouped_parent_config import effective_model_matches_plan


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
REMOTE_WORKTREE = Path(".runtime/grouped-training-worktree")
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
CONFIG_HELPER_SHA256 = "3163ba071a263941687f10007d971ef2bab038e46da17be97845a0bdbd9b2eaf"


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


def transfer(transfer_root: Path, remote: Path, destination: Path,
             *, directory: bool = False) -> None:
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Repository-restricted H100-to-A30 transfer tools are absent")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if directory:
        destination.mkdir(parents=True, exist_ok=True)
    source = "a30-experiments:./" + remote.as_posix() + ("/" if directory else "")
    target = str(destination) + ("/" if directory else "")
    command = [str(rsync), "-rlt", "--partial-dir=.rsync-partial",
               "-e", "ssh -F .runtime/ssh/config", source, target]
    subprocess.run(command, cwd=transfer_root, check=True)


def check_remote_plan_and_queue(repo: Path, transfer_root: Path,
                                study: Path, plan_path: Path) -> dict:
    remote_study = REMOTE_WORKTREE / STUDY
    remote_plan = study / "a30_parent_plan_copy.json"
    transfer(transfer_root, remote_study / "plan.json", remote_plan)
    if sha256(remote_plan) != sha256(plan_path):
        raise ValueError("A30 and H100 grouped parent plans differ")
    queue_path = study / "a30_queue_b0_poll.json"
    transfer(transfer_root, remote_study / "queue_b0_status.json", queue_path)
    queue = read_json(queue_path)
    if queue.get("host") != "a30" or queue.get("system") != "B0":
        raise ValueError("A30 B0 queue identity differs")
    if queue.get("status") == "failed":
        raise RuntimeError(f"A30 B0 queue failed: {queue}")
    return queue


def completed_seed_visible(queue: dict, seed: int) -> bool:
    """A running later seed proves the queue verified its earlier seeds."""
    if f"B0:{seed}" in queue.get("receipts", {}):
        return True
    if queue.get("status") == "running":
        later = queue.get("seed")
        return isinstance(later, int) and later > seed
    if queue.get("status") == "complete":
        raise ValueError(f"Completed B0 queue lost seed {seed} receipt")
    return False


def verify_import(repo: Path, study: Path, plan: dict,
                  queue_receipt: dict | None, seed: int) -> dict:
    key = f"B0:{seed}"
    run_relative = Path(plan["runs"][key]["config"]).parent
    if (run_relative.is_absolute() or ".." in run_relative.parts or
            not run_relative.parts or run_relative.parts[0] != "models" or
            plan["runs"][key].get("host_initial_assignment") != "a30"):
        raise ValueError(f"Unsafe or mismatched B0 seed {seed} run path")
    run = repo / run_relative
    if any(path.is_symlink() for path in run.rglob("*")):
        raise ValueError(f"B0 seed {seed} imported run contains a symlink")
    receipt = read_json(run / "training_complete.json")
    if (receipt.get("status") != "complete" or receipt.get("schema_version") != 1 or
            receipt.get("completed_epochs", 0) < 1 or
            set(receipt.get("artifacts", {})) != {"checkpoint.pth", "config.json",
                                                  "training_history.json"}):
        raise ValueError(f"B0 seed {seed} completion receipt is invalid")
    for name, item in receipt["artifacts"].items():
        path = run / name
        if (path.is_symlink() or not path.is_file() or
                path.stat().st_size != item["size_bytes"] or
                sha256(path) != item["sha256"]):
            raise ValueError(f"B0 seed {seed} imported artifact differs: {name}")
    checkpoint_sha = receipt["artifacts"]["checkpoint.pth"]["sha256"]
    if queue_receipt is not None and (
            queue_receipt.get("checkpoint_sha256") != checkpoint_sha or
            queue_receipt.get("completed_epochs") != receipt["completed_epochs"] or
            queue_receipt.get("best_epoch") != receipt["best_epoch"]):
        raise ValueError(f"B0 seed {seed} queue/completion receipts differ")
    identity_path = repo / "data/interim" / plan["variant"] / "identity_contract.json"
    if sha256(identity_path) != plan["identity_contract_sha256"]:
        raise ValueError("H100 grouped identity contract differs from plan")
    prepared = read_json(study / "prepared_manifest.json")
    snapshot = prepared["configs"][key]
    snapshot_path = repo / snapshot["snapshot"]
    if (prepared["plan_sha256"] != sha256(study / "plan.json") or
            snapshot["sha256"] != plan["runs"][key]["sha256"] or
            sha256(snapshot_path) != snapshot["sha256"]):
        raise ValueError(f"B0 seed {seed} prepared config snapshot changed")
    initial = read_json(snapshot_path)
    config = read_json(run / "config.json")
    if (config.get("identity_contract") != read_json(identity_path) or
            config.get("comparison_protocol") != initial["comparison_protocol"] or
            config.get("training_config") != initial["training_config"] or
            not effective_model_matches_plan(
                repo, initial["model_config"], config.get("model_config", {}), "B0") or
            config["comparison_protocol"].get("system") != "B0" or
            config["comparison_protocol"].get("seed") != seed or
            config["comparison_protocol"].get("confirmation_rows_used") != 0):
        raise ValueError(f"B0 seed {seed} effective config differs from frozen plan")
    log_path = study / f"b0_seed{seed}.log"
    exit_path = study / f"b0_seed{seed}.exit"
    if (log_path.is_symlink() or not log_path.is_file() or
            exit_path.read_text().strip() != "0"):
        raise ValueError(f"B0 seed {seed} log or exit receipt differs")
    return {"seed": seed, "checkpoint_sha256": checkpoint_sha,
            "queue_receipt_observed": queue_receipt is not None,
            "config_sha256": receipt["artifacts"]["config.json"]["sha256"],
            "history_sha256": receipt["artifacts"]["training_history.json"]["sha256"],
            "training_receipt_sha256": sha256(run / "training_complete.json"),
            "log_sha256": sha256(log_path), "exit_sha256": sha256(exit_path),
            "completed_epochs": receipt["completed_epochs"],
            "best_epoch": receipt["best_epoch"]}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    transfer_root = repo.parents[1]
    if repo != transfer_root / REMOTE_WORKTREE:
        raise ValueError("Expected the isolated H100 grouped training worktree")
    study = repo / STUDY
    plan_path = study / "plan.json"
    plan = read_json(plan_path)
    if (plan.get("stage") != "fresh_grouped_historical_parent_training_roster" or
            plan.get("confirmation_rows_used") != 0 or
            sha256(plan_path) != PLAN_SHA256):
        raise ValueError("H100 grouped parent plan is not frozen")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                     text=True).strip()
    if commit != args.expected_commit:
        raise ValueError("H100 grouped import checkout changed")
    if sha256(Path(__file__).with_name("verify_grouped_parent_config.py")) != CONFIG_HELPER_SHA256:
        raise ValueError("H100 grouped parent config verifier changed")
    seeds = [int(value) for value in args.seeds.split(",")]
    if (not seeds or len(seeds) != len(set(seeds)) or
            any(seed not in plan["seeds"] for seed in seeds) or
            args.poll_seconds < 1 or args.wait_seconds < 0):
        raise ValueError("Invalid seed roster or polling interval")
    queue = check_remote_plan_and_queue(repo, transfer_root, study, plan_path)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "plan_sha256": sha256(plan_path),
                          "queue_status": queue["status"],
                          "visible_completed_seeds": [seed for seed in seeds
                              if completed_seed_visible(queue, seed)]},
                         sort_keys=True), flush=True)
        return
    status_path = study / "b0_import_status_v3.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    results = {}
    write_json(status_path, {"status": "waiting_for_b0",
                             "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        deadline = time.monotonic() + args.wait_seconds
        for seed in seeds:
            key = f"B0:{seed}"
            while not completed_seed_visible(queue, seed):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"A30 B0 seed {seed} did not complete before deadline")
                time.sleep(args.poll_seconds)
                queue = check_remote_plan_and_queue(repo, transfer_root, study, plan_path)
            write_json(status_path, {"status": "transferring", "seed": seed,
                                     "completed_seeds": results,
                                     "updated_at": datetime.now(timezone.utc).isoformat()})
            run_relative = Path(plan["runs"][key]["config"]).parent
            transfer(transfer_root, REMOTE_WORKTREE / run_relative,
                     repo / run_relative, directory=True)
            for suffix in ("log", "exit"):
                name = f"b0_seed{seed}.{suffix}"
                transfer(transfer_root, REMOTE_WORKTREE / STUDY / name,
                         study / name)
            result = verify_import(repo, study, plan, queue.get("receipts", {}).get(key), seed)
            receipt_path = study / f"b0_import_seed{seed}.json"
            write_json(receipt_path, {"status": "verified", "verified_at":
                       datetime.now(timezone.utc).isoformat(),
                       "plan_sha256": sha256(plan_path), **result})
            results[str(seed)] = {"receipt_sha256": sha256(receipt_path),
                                  "checkpoint_sha256": result["checkpoint_sha256"]}
            write_json(status_path, {"status": "seed_verified", "seed": seed,
                                     "completed_seeds": results,
                                     "updated_at": datetime.now(timezone.utc).isoformat()})
            print(json.dumps({"status": "seed_verified", **result}, sort_keys=True),
                  flush=True)
        write_json(status_path, {"status": "complete", "completed_seeds": results,
                                 "completed_at": datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error), "completed_seeds": results,
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--seeds", default="42,43,44")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--wait-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
