#!/usr/bin/env python3
"""Verify all grouped full seeds on A30 and summarize the paired development readout."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

from prepare_grouped_full_seed_plan import FULL, SOURCE_COMMIT, STUDY, read_json, sha256
from queue_grouped_full_seeds import verify_runner


REPO = Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
RUNTIME = STUDY.parent
TRANSFER = RUNTIME / "transfer_grouped_full_seed_v1.py"
TRANSFER_SHA256 = "f8bcb5feefb4350f1a0ac8a5d6e4f8a1981e5d0d241aaeed9f263a0c913e22e1"
SUMMARY = RUNTIME / "summarize_grouped_joint_seeds_v2.py"
SUMMARY_SHA256 = "256e52d205e17de64b056f9dfbb9b18a77fe905c497e9110e76c36f68912a41e"
QUEUE_MODULE = RUNTIME / "queue_grouped_full_seeds.py"
QUEUE_SHA256 = "cf312700ed013f30ecfadf2f3d946bdbbaea5b0d16b9d9743ac3cdfb4cf90d41"
OUTPUT = FULL / "three_seed_summary_v1.json"
STATUS = FULL / "collection_status_v1.json"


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


def seed_comparison(repo: Path, seed: int, local: set[int]) -> Path:
    if seed in local:
        return repo / FULL / f"seed{seed}/replay_all/paired_subject_analysis_v2.json"
    return (repo / FULL / f"incoming_h100_seed{seed}_v1" / f"seed{seed}"
            / "replay_all/paired_subject_analysis_v2.json")


def check_recipe_match(repo: Path, seed: int, recipe_sha: str) -> None:
    incoming = repo / FULL / f"incoming_h100_seed{seed}_v1"
    if sha256(incoming / "recipe.json") != recipe_sha:
        raise ValueError(f"Grouped seed {seed} used another full recipe")


def check_local_recipe_match(repo: Path, seed: int, recipe: Path) -> None:
    plan = read_json(repo / FULL / "plans" / f"a30_seed{seed}.json")
    relative = str(recipe.relative_to(repo))
    if plan.get("source_files", {}).get(relative) != sha256(recipe):
        raise ValueError(f"A30 grouped seed {seed} used another full recipe")


def local_seed_ready(repo: Path, seed: int, session: str) -> bool:
    plan = repo / FULL / "plans" / f"a30_seed{seed}.json"
    ledger = repo / FULL / "runner" / f"a30-seed{seed}.json"
    if plan.is_file() and ledger.is_file() and read_json(ledger).get("status") == "complete":
        verify_runner(repo, seed, "a30", plan)
        return True
    queue = repo / FULL / "queue_a30_status.json"
    if queue.is_file() and read_json(queue).get("status") == "failed":
        raise RuntimeError("A30 grouped full queue failed")
    if not has_session(session):
        raise RuntimeError(f"A30 grouped seed {seed} has no live queue session")
    return False


def imported_seed_ready(repo: Path, seed: int) -> bool:
    incoming = repo / FULL / f"incoming_h100_seed{seed}_v1"
    if not (incoming / "manifest.json").is_file():
        return False
    collection = repo / STUDY / f"collection_a1_seed{seed}.json"
    if not collection.is_file():
        status = read_json(repo / STUDY / "a1_collection_status.json")
        if status.get("status") == "failed" or not has_session("grouped-parent-a1-collection"):
            raise RuntimeError(f"A30 lacks the verified A1 seed {seed} parent")
        return False
    return True


def run_command(repo: Path, argv: list[str], log: Path) -> None:
    with log.open("a") as stream:
        stream.write(f"\n[{now()}] argv={json.dumps(argv)}\n")
        stream.flush()
        result = subprocess.run(argv, cwd=repo, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Grouped collection command returned {result.returncode}: {log}")


def verify_import(repo: Path, seed: int, recipe_sha: str) -> dict:
    check_recipe_match(repo, seed, recipe_sha)
    run_command(repo, [str(repo / ".venv/bin/python"), str(repo / TRANSFER),
                       "verify", "--repository-root", str(repo),
                       "--seed", str(seed)],
                repo / FULL / f"verify_h100_seed{seed}.log")
    receipt = repo / FULL / f"collection_h100_seed{seed}_v1.json"
    value = read_json(receipt)
    if value.get("status") != "verified" or value.get("seed") != seed:
        raise ValueError(f"Grouped seed {seed} import receipt differs")
    return {"collection_sha256": sha256(receipt),
            "manifest_sha256": value["manifest_sha256"],
            "comparison_sha256": value["comparison_sha256"]}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if repo != REPO:
        raise ValueError("Grouped full collection must run in the A30 isolated checkout")
    local = {int(value) for value in args.local_seeds.split(",") if value}
    remote = {int(value) for value in args.h100_seeds.split(",") if value}
    if not local or not remote or local & remote or local | remote != {42, 43, 44}:
        raise ValueError("Grouped full collection needs disjoint three-seed host assignments")
    for source, expected in ((TRANSFER, TRANSFER_SHA256),
                             (SUMMARY, SUMMARY_SHA256),
                             (QUEUE_MODULE, QUEUE_SHA256)):
        if sha256(repo / source) != expected:
            raise ValueError(f"Grouped collection source differs: {source}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Grouped A30 collection checkout moved")
    recipe = Path(args.recipe).resolve()
    if not recipe.is_relative_to(repo):
        raise ValueError("Grouped full recipe must remain inside checkout")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "local_seeds": sorted(local),
                          "h100_seeds": sorted(remote),
                          "recipe_exists": recipe.is_file()}, sort_keys=True), flush=True)
        return
    if not recipe.is_file():
        raise FileNotFoundError(recipe)
    recipe_sha = sha256(recipe)
    root = repo / FULL
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "collection.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = repo / STATUS
    if status_path.exists():
        if not args.resume:
            raise FileExistsError(status_path)
        state = read_json(status_path)
        if (state.get("recipe_sha256") != recipe_sha or
                state.get("local_seeds") != sorted(local) or
                state.get("h100_seeds") != sorted(remote)):
            raise ValueError("Existing grouped collection belongs to another contract")
        completed = state.get("completed_seeds", {})
    else:
        if args.resume:
            raise FileNotFoundError(status_path)
        completed = {}
    state = {"status": "waiting", "recipe_sha256": recipe_sha,
             "local_seeds": sorted(local), "h100_seeds": sorted(remote),
             "completed_seeds": completed, "updated_at": now()}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        while len(completed) < 3:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped full seed collection did not finish")
            for seed in sorted(local | remote):
                if str(seed) in completed:
                    continue
                if seed in local:
                    if not local_seed_ready(repo, seed, args.a30_session):
                        continue
                    plan = repo / FULL / "plans" / f"a30_seed{seed}.json"
                    check_local_recipe_match(repo, seed, recipe)
                    completed[str(seed)] = verify_runner(repo, seed, "a30", plan)
                else:
                    if not imported_seed_ready(repo, seed):
                        continue
                    completed[str(seed)] = verify_import(repo, seed, recipe_sha)
                state.update(completed_seeds=completed, updated_at=now())
                write_json(status_path, state)
            if len(completed) < 3:
                time.sleep(args.poll_seconds)
        for seed in sorted(local):
            plan = repo / FULL / "plans" / f"a30_seed{seed}.json"
            check_local_recipe_match(repo, seed, recipe)
            if verify_runner(repo, seed, "a30", plan) != completed[str(seed)]:
                raise ValueError(f"A30 grouped seed {seed} changed after collection")
        for seed in sorted(remote):
            if verify_import(repo, seed, recipe_sha) != completed[str(seed)]:
                raise ValueError(f"H100 grouped seed {seed} changed after collection")
        output = repo / OUTPUT
        if output.exists():
            raise FileExistsError(output)
        argv = [str(repo / ".venv/bin/python"), str(repo / SUMMARY)]
        for seed in (42, 43, 44):
            argv.extend([f"--seed{seed}", str(seed_comparison(repo, seed, local))])
        argv.extend(["--parent-plan-root", str(repo), "--output", str(output)])
        state.update(status="summarizing", updated_at=now())
        write_json(status_path, state)
        run_command(repo, argv, root / "three_seed_summary_v1.log")
        summary = read_json(output)
        if (summary.get("status") != "complete" or
                summary.get("independent_seeds") != [42, 43, 44] or
                summary.get("parent_binding") != "local_plan_and_joint_hashes"):
            raise ValueError("Grouped three-seed summary differs from full protocol")
        state.update({"status": "complete", "summary_sha256": sha256(output),
                      "event_development_gate": summary["event_development_gate"],
                      "completed_at": now(), "updated_at": now()})
        write_json(status_path, state)
    except Exception as error:
        state.update({"status": "failed", "error_type": type(error).__name__,
                      "error": str(error), "updated_at": now()})
        write_json(status_path, state)
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--recipe", required=True)
    result.add_argument("--local-seeds", required=True)
    result.add_argument("--h100-seeds", required=True)
    result.add_argument("--a30-session", required=True)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid grouped full collection wait interval")
    return args


if __name__ == "__main__":
    run(parser())
