#!/usr/bin/env python3
"""Build the grouped seed-42 consequence-cache profile after verified parents."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
CACHE = Path(".runtime/factor-consequence-20260928/grouped_profile_seed42_v1")
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
BUILDER_SHA256 = "fbcc4c16745d386ad13911952f45a85c170c7c99fa2401efe37a7a807c300861"
CHECKER_SHA256 = "eedcd5a7915510ee5685a782c07361594087e61394bccdedbe7a5d894902236a"
QUEUE_VERIFIER = Path(".runtime/factor-consequence-20260928/queue_grouped_parent_runs_v1.py")
QUEUE_VERIFIER_SHA256 = "552952f96cce1b901b675d346de099795f6dad6bdfe6a155048ac78952916f92"
A1_VERIFIER = Path(".runtime/factor-consequence-20260928/grouped_verifier_v2/verify_grouped_parent_collection.py")
VERIFIER_SHA256 = "d9cfd3e0810ec1b787a43a4271d015c07f22d9d4b0533b613943ede08f0b3bcd"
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


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load grouped verifier: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_sources(repo: Path, expected_commit: str) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                     text=True).strip()
    if commit != expected_commit:
        raise ValueError(f"Grouped checkout changed: {commit} != {expected_commit}")
    expected = {
        "scripts/build_factor_consequence_cache.py": BUILDER_SHA256,
        "scripts/check_factor_consequence_profile.py": CHECKER_SHA256,
        str(QUEUE_VERIFIER): QUEUE_VERIFIER_SHA256,
        str(A1_VERIFIER): VERIFIER_SHA256,
        str(A1_VERIFIER.with_name("verify_grouped_parent_config.py")): CONFIG_HELPER_SHA256,
    }
    for name, digest in expected.items():
        if sha256(repo / name) != digest:
            raise ValueError(f"Grouped profile source changed: {name}")
    plan_path = repo / STUDY / "plan.json"
    if sha256(plan_path) != PLAN_SHA256:
        raise ValueError("Frozen grouped parent plan changed")
    plan = read_json(plan_path)
    if (plan.get("stage") != "fresh_grouped_historical_parent_training_roster" or
            plan.get("confirmation_rows_used") != 0 or plan.get("seeds") != [42, 43, 44]):
        raise ValueError("Grouped parent plan has wrong scope")
    return plan


def check_ready(repo: Path, plan: dict) -> tuple[bool, str, dict]:
    study = repo / STUDY
    queue_path = study / "queue_b0_status.json"
    if not queue_path.exists():
        return False, "waiting_for_b0_queue", {}
    queue = read_json(queue_path)
    if queue.get("status") == "failed":
        raise RuntimeError(f"B0 parent queue failed: {queue.get('error')}")
    if queue.get("status") != "complete":
        return False, "waiting_for_b0_gpu", {}
    receipt_path = study / "collection_a1_seed42.json"
    if not receipt_path.exists():
        collection_path = study / "a1_collection_status.json"
        if collection_path.exists():
            collection = read_json(collection_path)
            if collection.get("status") == "failed":
                raise RuntimeError(f"A1 collection failed: {collection.get('error')}")
        return False, "waiting_for_a1_seed42", {}

    verify_completion = load_module("grouped_profile_parent_queue_v1",
                                    repo / QUEUE_VERIFIER).verify_completion
    sys.path.insert(0, str((repo / A1_VERIFIER).parent))
    verify_seed = load_module("grouped_profile_a1_verifier_v2",
                              repo / A1_VERIFIER).verify_seed

    b0_config = repo / plan["runs"]["B0:42"]["config"]
    identity_path = repo / "data/interim" / plan["variant"] / "identity_contract.json"
    if sha256(identity_path) != plan["identity_contract_sha256"]:
        raise ValueError("Grouped semantic identity changed")
    b0 = verify_completion(repo, b0_config, read_json(identity_path))
    b0_hash = b0["artifacts"]["checkpoint.pth"]["sha256"]
    if queue.get("receipts", {}).get("B0:42", {}).get("checkpoint_sha256") != b0_hash:
        raise ValueError("B0 queue and completed checkpoint disagree")

    a1 = verify_seed(repo, study, plan, 42)
    collection = read_json(receipt_path)
    if (collection.get("status") != "verified" or
            collection.get("plan_sha256") != PLAN_SHA256 or
            any(collection.get(key) != value for key, value in a1.items())):
        raise ValueError("A1 collection receipt and transferred artifacts disagree")
    return True, "ready", {
        "a1_run_directory": str((repo / plan["runs"]["A1:42"]["config"]).parent),
        "b0_run_directory": str(b0_config.parent),
        "a1_checkpoint_sha256": a1["checkpoint_sha256"],
        "b0_checkpoint_sha256": b0_hash,
    }


def build_split(repo: Path, parents: dict, split: str, seed: int,
                args: argparse.Namespace) -> dict:
    command = [str(repo / ".venv/bin/python"),
               "scripts/build_factor_consequence_cache.py",
               "--repository-root", str(repo),
               "--a1-run-directory", parents["a1_run_directory"],
               "--b0-run-directory", parents["b0_run_directory"],
               "--output-dir", str(repo / CACHE),
               "--split", split, "--per-family", "100",
               "--seed", str(seed), "--chunk-size", "128",
               "--batch-size", str(args.batch_size),
               "--validator-workers", str(args.validator_workers),
               "--device", "cuda", "--precision", "bf16"]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    subprocess.run(command, cwd=repo, env=environment, check=True)
    summary_path = repo / CACHE / split / "summary.json"
    summary = read_json(summary_path)
    if summary.get("status") != "complete" or summary.get("rows", 0) < 1:
        raise ValueError(f"Incomplete grouped {split} profile")
    manifest = read_json(repo / CACHE / "manifest.json")
    for name in ("a1", "b0"):
        if manifest["parents"][name]["checkpoint_sha256"] != parents[f"{name}_checkpoint_sha256"]:
            raise ValueError(f"Grouped {split} profile used another {name} parent")
    return {"summary_sha256": sha256(summary_path), "rows": summary["rows"]}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    plan = check_sources(repo, args.expected_commit)
    ready, reason, parents = check_ready(repo, plan)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "ready": ready,
                          "reason": reason, "plan_sha256": PLAN_SHA256,
                          "parents": parents}, sort_keys=True), flush=True)
        return
    status_path = repo / STUDY / "grouped_profile_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    started = time.monotonic()
    completed: dict = {}
    write_json(status_path, {"status": reason, "started_at": now()})
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped seed-42 profile parents did not become ready")
            time.sleep(args.poll_seconds)
            plan = check_sources(repo, args.expected_commit)
            ready, reason, parents = check_ready(repo, plan)
            write_json(status_path, {"status": reason, "updated_at": now()})
        write_json(status_path, {"status": "building_train", "parents": parents,
                                 "updated_at": now()})
        completed["train"] = build_split(repo, parents, "train", 20260928, args)
        gate_path = repo / STUDY / "grouped_profile_train_gate.json"
        subprocess.run([str(repo / ".venv/bin/python"),
                        "scripts/check_factor_consequence_profile.py",
                        "--cache", str(repo / CACHE), "--output", str(gate_path)],
                       cwd=repo, check=True)
        gate = read_json(gate_path)
        if (gate.get("status") != "passed_for_exploratory_probe" or
                gate.get("profile_summary_sha256") != completed["train"]["summary_sha256"]):
            raise ValueError("Grouped training profile gate differs from built cache")
        write_json(status_path, {"status": "building_val", "parents": parents,
                                 "completed": completed, "updated_at": now()})
        completed["val"] = build_split(repo, parents, "val", 91427, args)
        write_json(status_path, {"status": "complete", "parents": parents,
                                 "completed": completed,
                                 "gate_sha256": sha256(gate_path),
                                 "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error), "completed": completed,
                                 "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--validator-workers", type=int, default=4)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if (args.poll_seconds < 1 or args.timeout_seconds < 1 or args.batch_size < 1 or
            args.validator_workers < 0):
        result.error("Invalid polling or extraction parameters")
    return args


if __name__ == "__main__":
    run(parser())
