#!/usr/bin/env python3
"""Run receipt-bound grouped development seeds sequentially on one GPU host."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

from prepare_grouped_full_seed_plan import (
    FULL, SOURCE_COMMIT, STUDY, check_recipe, prepare, read_json, sha256,
)


EXPECTED_REPOS = {
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
PARENT = {"a30": ("b0", "grouped-parent-b0-queue"),
          "h100": ("a1", "grouped-parent-a1-queue")}
TRANSFER_SOURCE = Path(".runtime/factor-consequence-20260928/transfer_grouped_full_seed_v1.py")
TRANSFER_SHA256 = "f8bcb5feefb4350f1a0ac8a5d6e4f8a1981e5d0d241aaeed9f263a0c913e22e1"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def has_session(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def local_gpu_ready(repo: Path, host: str) -> bool:
    arm, session = PARENT[host]
    status = read_json(repo / STUDY / f"queue_{arm}_status.json")
    if status.get("status") == "failed":
        raise RuntimeError(f"Grouped {arm.upper()} parent queue failed: {status}")
    if status.get("status") == "complete":
        return True
    if not has_session(session):
        raise RuntimeError(f"Grouped {arm.upper()} parent queue has no live tmux session")
    return False


def parent_files_ready(repo: Path, seed: int, host: str, parent_plan: dict) -> bool:
    missing_parents = []
    for arm in ("a1", "b0"):
        run = (repo / parent_plan["runs"][f"{arm.upper()}:{seed}"]["config"]).parent
        if not (run / "training_complete.json").is_file():
            missing_parents.append(f"{arm} parent")
    if host == "a30":
        transfer = repo / STUDY / f"collection_a1_seed{seed}.json"
        watcher = "grouped-parent-a1-collection"
        watcher_status = repo / STUDY / "a1_collection_status.json"
    else:
        transfer = repo / STUDY / f"b0_import_seed{seed}.json"
        watcher = "grouped-parent-b0-import-v3"
        watcher_status = repo / STUDY / "b0_import_status_v3.json"
    if not transfer.is_file():
        state = read_json(watcher_status)
        if state.get("status") == "failed":
            raise RuntimeError(f"Grouped parent transfer failed: {state}")
        if state.get("status") == "complete":
            raise ValueError(f"Grouped {watcher} completed without seed {seed} receipt")
        if not has_session(watcher):
            raise RuntimeError(f"Grouped seed {seed} waits for its parent transfer, but {watcher} is absent")
    if missing_parents:
        arm = PARENT[host][0]
        parent_queue = read_json(repo / STUDY / f"queue_{arm}_status.json")
        if parent_queue.get("status") == "complete":
            raise ValueError(f"Grouped parent queue completed without seed {seed} artifacts: {missing_parents}")
    return not missing_parents and transfer.is_file()


def verify_runner(repo: Path, seed: int, host: str, plan_path: Path) -> dict:
    ledger_path = repo / FULL / "runner" / f"{host}-seed{seed}.json"
    ledger = read_json(ledger_path)
    expected = ("cache_train", "cache_val", "head_a1", "head_b0",
                "joint_a1", "joint_b0", "replay_all", "compare")
    if (ledger.get("status") != "complete" or
            ledger.get("plan_sha256") != sha256(plan_path) or
            set(ledger.get("jobs", {})) != set(expected) or
            any(ledger["jobs"][name].get("status") != "complete"
                for name in expected)):
        raise ValueError(f"Grouped full runner receipt is incomplete: {ledger_path}")
    return {"plan_sha256": sha256(plan_path),
            "ledger_sha256": sha256(ledger_path)}


def ensure_plan(repo: Path, host: str, seed: int, recipe: Path) -> Path:
    plan = prepare(repo, seed, host, recipe)
    path = repo / FULL / "plans" / f"{host}_seed{seed}.json"
    if path.exists():
        if read_json(path) != plan:
            raise ValueError(f"Existing grouped full plan differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(json.dumps(plan, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    return path


def run_command(repo: Path, argv: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        stream.write(f"\n[{now()}] argv={json.dumps(argv)}\n")
        stream.flush()
        result = subprocess.run(argv, cwd=repo, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Grouped command returned {result.returncode}: {log}")


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    host = args.host
    if repo != EXPECTED_REPOS[host]:
        raise ValueError("Grouped full queue is on the wrong isolated host")
    recipe = Path(args.recipe).resolve()
    if not recipe.is_relative_to(repo):
        raise ValueError("Grouped full recipe must be inside isolated checkout")
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if not seeds or len(seeds) != len(set(seeds)) or any(
            seed not in (42, 43, 44) for seed in seeds):
        raise ValueError("Grouped full queue needs distinct frozen seeds")
    parent_plan = read_json(repo / STUDY / "plan.json")
    gpu_ready = local_gpu_ready(repo, host)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": host,
                          "seeds": seeds, "local_gpu_ready": gpu_ready,
                          "recipe_exists": recipe.is_file()}, sort_keys=True), flush=True)
        return
    if not recipe.is_file():
        raise FileNotFoundError(recipe)
    check_recipe(read_json(recipe))
    if host == "h100" and sha256(repo / TRANSFER_SOURCE) != TRANSFER_SHA256:
        raise ValueError("Grouped H100 transfer source differs")
    root = repo / FULL
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f"queue_{host}.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / f"queue_{host}_status.json"
    recipe_hash = sha256(recipe)
    if status_path.exists():
        if not args.resume:
            raise FileExistsError(status_path)
        state = read_json(status_path)
        if (state.get("host") != host or state.get("seeds") != list(seeds) or
                state.get("recipe_sha256") != recipe_hash or
                state.get("source_commit") != SOURCE_COMMIT):
            raise ValueError("Existing grouped full queue belongs to another contract")
        completed = state.get("completed_seeds", {})
    else:
        if args.resume:
            raise FileNotFoundError(status_path)
        completed = {}
    state = {"status": "starting", "host": host, "seeds": list(seeds),
             "recipe_sha256": recipe_hash, "source_commit": SOURCE_COMMIT,
             "completed_seeds": completed, "updated_at": now()}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        for seed in seeds:
            while True:
                if time.monotonic() - started >= args.timeout_seconds:
                    raise TimeoutError("Grouped full parent prerequisites did not finish")
                gpu_ready = local_gpu_ready(repo, host)
                parents_ready = parent_files_ready(repo, seed, host, parent_plan)
                if gpu_ready and parents_ready:
                    break
                state.update(status="waiting_for_parents", seed=seed,
                             local_gpu_ready=gpu_ready,
                             parent_files_ready=parents_ready, updated_at=now())
                write_json(status_path, state)
                time.sleep(args.poll_seconds)
            plan_path = ensure_plan(repo, host, seed, recipe)
            if str(seed) not in completed:
                state.update(status="running", seed=seed, updated_at=now())
                write_json(status_path, state)
                run_command(repo, [str(repo / ".venv/bin/python"),
                                   "scripts/run_factor_consequence_pilot.py",
                                   "--root", str(repo), "--plan", str(plan_path)],
                            root / f"queue_{host}_seed{seed}.log")
            receipt = verify_runner(repo, seed, host, plan_path)
            if host == "h100":
                run_command(repo, [str(repo / ".venv/bin/python"),
                                   str(repo / TRANSFER_SOURCE), "export",
                                   "--repository-root", str(repo),
                                   "--seed", str(seed), "--plan", str(plan_path),
                                   "--recipe", str(recipe)],
                            root / f"export_h100_seed{seed}.log")
                manifest = repo / FULL / f"export_h100_seed{seed}_v1/manifest.json"
                receipt["export_manifest_sha256"] = sha256(manifest)
                receipt["transfer_status"] = "sent_unverified"
            completed[str(seed)] = receipt
            state.update(status="seed_complete", seed=seed,
                         completed_seeds=completed, updated_at=now())
            write_json(status_path, state)
        state.update(status="complete", completed_at=now(), updated_at=now())
        write_json(status_path, state)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(status_path, state)
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--host", required=True, choices=("a30", "h100"))
    result.add_argument("--seeds", required=True)
    result.add_argument("--recipe", required=True)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid grouped full queue wait interval")
    return args


if __name__ == "__main__":
    run(parser())
