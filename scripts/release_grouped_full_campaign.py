#!/usr/bin/env python3
"""Release the grouped full development campaign after its measured A30 gate.

Run one copy in a detached tmux session on each host. A30 freezes a recipe and
runs seed 42, then collects all seeds; H100 waits for the verified gate import
and runs seeds 43 and 44. Any failed gate stops the release before GPU work.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


REPOS = {
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
RUNTIME = Path(".runtime/factor-consequence-20260928")
STUDY = RUNTIME / "grouped_parent_plan_v1"
FULL = RUNTIME / "grouped_full_consequence_v1"
RECIPE = FULL / "recipe_v1.json"
READINESS = RUNTIME / "grouped_full_readiness_v1.json"
READINESS_QUEUE = RUNTIME / "grouped_full_readiness_queue_status_v1.json"
GATE_IMPORT_QUEUE = FULL / "gate_import_queue_status_v1.json"
GATE_IMPORT = FULL / "gate_import_status_v1.json"
SOURCES = {
    "prepare": (RUNTIME / "prepare_grouped_full_seed_plan.py",
                "85d7c96af2f2f22956e5762ef470825841d60579b5bafe0e6e41d44d333b9bd4"),
    "queue": (RUNTIME / "queue_grouped_full_seeds_v1.py",
              "cf312700ed013f30ecfadf2f3d946bdbbaea5b0d16b9d9743ac3cdfb4cf90d41"),
    "freezer": (RUNTIME / "freeze_grouped_full_recipe_v1.py",
                "d19ddcaea24465a0d8e4d021eafd596f1268b1b20070825b80c7330f290b94d8"),
    "collector": (RUNTIME / "collect_grouped_full_seeds_v1.py",
                  "92d14261852cb6dd32e7a0f05f8b5f31f856acfeba4a782964a61ad36dd8404a"),
}
SCHEDULE = {
    "cache_batch_size": 8,
    "validator_workers": 4,
    "head_epochs": 12,
    "head_patience": 4,
    "head_batch_rows": 16,
    "joint_epochs": 8,
    "consequence_only_epochs": 2,
    "min_free_gib": 40,
}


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


def has_session(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def check_sources(repo: Path, host: str) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / STUDY / "plan.json") != PLAN_SHA256:
        raise ValueError("Grouped full release checkout or parent plan differs")
    names = ("prepare", "queue", "freezer", "collector") if host == "a30" else (
        "prepare", "queue")
    for name in names:
        relative, expected = SOURCES[name]
        if sha256(repo / relative) != expected:
            raise ValueError(f"Grouped full release source differs: {relative}")
    if host == "a30":
        # The collector imports this filename, not the separately staged queue
        # executable. Both copies must be identical.
        if sha256(repo / RUNTIME / "queue_grouped_full_seeds.py") != SOURCES["queue"][1]:
            raise ValueError("A30 grouped collector queue helper differs")


def gate_state(repo: Path, host: str) -> tuple[bool, str]:
    if host == "a30":
        state = read_json(repo / READINESS_QUEUE)
        status = state.get("status")
        if status == "ready_for_recipe":
            audit = read_json(repo / READINESS)
            if (state.get("audit_sha256") != sha256(repo / READINESS) or
                    audit.get("status") != "ready_for_recipe" or
                    audit.get("storage_projection", {}).get("one_seed_fits_estimate") is not True):
                raise ValueError("A30 grouped readiness receipt or one-seed capacity differs")
            return True, status
        if status in {"failed", "needs_training_stability_review"}:
            raise RuntimeError(f"A30 grouped readiness requires review: {status}")
        if not has_session("grouped-full-readiness"):
            raise RuntimeError("A30 grouped readiness watcher is no longer live")
        return False, str(status)
    state = read_json(repo / GATE_IMPORT_QUEUE)
    status = state.get("status")
    if status == "complete":
        receipt = read_json(repo / GATE_IMPORT)
        if (receipt.get("status") != "verified" or
                receipt.get("recipe_sha256") != sha256(repo / RECIPE)):
            raise ValueError("H100 grouped gate import receipt differs")
        return True, status
    if status == "failed":
        raise RuntimeError(f"H100 grouped gate import failed: {state}")
    if not has_session("grouped-full-gate-import"):
        raise RuntimeError("H100 grouped gate importer is no longer live")
    return False, str(status)


def run_command(repo: Path, argv: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        stream.write(f"\n[{now()}] argv={json.dumps(argv)}\n")
        stream.flush()
        result = subprocess.run(argv, cwd=repo, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Grouped release command exited {result.returncode}: {log}")


def freeze_recipe(repo: Path) -> Path:
    recipe = repo / RECIPE
    if recipe.exists():
        raise FileExistsError(f"Grouped recipe already exists: {recipe}")
    audit = read_json(repo / READINESS)
    projection = audit["storage_projection"]
    note = ("Predeclared grouped development schedule: cache batch 8 and four "
            "validator workers, as in the successful A30 profile; 12 head "
            "epochs/patience 4 and eight joint epochs with two consequence-only "
            "epochs. Release requires both pilot stability flags, verified "
            "gradient paths, full selection replay and one A30 seed with 1.5x "
            "cache margin plus 40 GiB reserve. Measured projected cache GiB="
            f"{projection['projected_one_seed_cache_gib']:.3f}; "
            f"free GiB={projection['free_gib']:.3f}. "
            "No grouped event development or sealed confirmation outcome "
            "was used to select this schedule.")
    argv = [str(repo / ".venv/bin/python"), str(repo / SOURCES["freezer"][0]),
            "--repository-root", str(repo), "--output", str(recipe)]
    for key, value in SCHEDULE.items():
        argv.extend(["--" + key.replace("_", "-"), str(value)])
    argv.extend(["--resource-decision-note", note])
    run_command(repo, argv, repo / FULL / "release_recipe.log")
    frozen = read_json(recipe)
    if (frozen.get("source_commit") != SOURCE_COMMIT or
            frozen.get("readiness_audit_sha256") != sha256(repo / READINESS) or
            any(frozen.get(key) != value for key, value in SCHEDULE.items())):
        raise ValueError("Frozen grouped full recipe differs from release schedule")
    return recipe


def run(args: argparse.Namespace) -> None:
    host = args.host
    repo = Path(args.repository_root).resolve()
    if repo != REPOS[host]:
        raise ValueError("Grouped full release requires its isolated host checkout")
    check_sources(repo, host)
    ready, reason = gate_state(repo, host)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": host,
                          "gate_ready": ready, "gate_status": reason,
                          "schedule": SCHEDULE}, sort_keys=True), flush=True)
        return
    root = repo / FULL
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f"release_{host}.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / f"release_{host}_status_v1.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    source_hash = sha256(Path(__file__).resolve())
    state = {"host": host, "status": "waiting_for_gate",
             "schedule": SCHEDULE, "source_sha256": source_hash,
             "started_at": now(), "updated_at": now()}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped full release gate did not finish")
            time.sleep(args.poll_seconds)
            check_sources(repo, host)
            if sha256(Path(__file__).resolve()) != source_hash:
                raise ValueError("Grouped full release source changed while waiting")
            ready, reason = gate_state(repo, host)
            state.update(status="releasing" if ready else "waiting_for_gate",
                         gate_status=reason, updated_at=now())
            write_json(status_path, state)
        if host == "a30":
            state.update(status="freezing_recipe", updated_at=now())
            write_json(status_path, state)
            recipe = freeze_recipe(repo)
        else:
            recipe = repo / RECIPE
        recipe_hash = sha256(recipe)
        state.update(status="running_seeds", recipe_sha256=recipe_hash,
                     seeds=[42] if host == "a30" else [43, 44], updated_at=now())
        write_json(status_path, state)
        run_command(repo, [str(repo / ".venv/bin/python"),
                           str(repo / SOURCES["queue"][0]),
                           "--repository-root", str(repo), "--host", host,
                           "--seeds", "42" if host == "a30" else "43,44",
                           "--recipe", str(recipe)],
                    root / f"release_{host}_queue.log")
        queue = read_json(root / f"queue_{host}_status.json")
        if queue.get("status") != "complete" or queue.get("recipe_sha256") != recipe_hash:
            raise ValueError(f"Grouped {host} seed queue did not complete")
        if host == "a30":
            state.update(status="collecting", updated_at=now())
            write_json(status_path, state)
            run_command(repo, [str(repo / ".venv/bin/python"),
                               str(repo / SOURCES["collector"][0]),
                               "--repository-root", str(repo),
                               "--recipe", str(recipe),
                               "--local-seeds", "42", "--h100-seeds", "43,44",
                               "--a30-session", "grouped-full-a30-release"],
                        root / "release_a30_collection.log")
            collection = read_json(root / "collection_status_v1.json")
            if collection.get("status") != "complete":
                raise ValueError("Grouped A30 three-seed collection did not complete")
            state["three_seed_summary_sha256"] = collection["summary_sha256"]
            state["event_development_gate"] = collection["event_development_gate"]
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
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid grouped full release wait interval")
    return args


if __name__ == "__main__":
    run(parser())
