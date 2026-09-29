#!/usr/bin/env python3
"""Verify arriving H100 A1 parent exports on A30 without laptop polling."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
VERIFIER = Path(".runtime/factor-consequence-20260928/grouped_verifier_v2/verify_grouped_parent_collection.py")
VERIFIER_SHA256 = "d9cfd3e0810ec1b787a43a4271d015c07f22d9d4b0533b613943ede08f0b3bcd"
CONFIG_HELPER_SHA256 = "3163ba071a263941687f10007d971ef2bab038e46da17be97845a0bdbd9b2eaf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    study = repo / STUDY
    plan_path = study / "plan.json"
    plan = json.loads(plan_path.read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                     text=True).strip()
    if (plan.get("stage") != "fresh_grouped_historical_parent_training_roster" or
            plan.get("confirmation_rows_used") != 0 or
            commit != args.expected_commit or sha256(plan_path) != PLAN_SHA256):
        raise ValueError("A30 grouped parent plan is not frozen")
    seeds = [int(value) for value in args.seeds.split(",")]
    if (not seeds or len(seeds) != len(set(seeds)) or
            any(seed not in plan["seeds"] for seed in seeds) or
            args.poll_seconds < 1 or args.timeout_seconds < 1 or args.settle_seconds < 1):
        raise ValueError("Invalid seed roster or collection polling interval")
    verifier_path = repo / VERIFIER
    if (sha256(verifier_path) != VERIFIER_SHA256 or
            sha256(verifier_path.with_name("verify_grouped_parent_config.py")) != CONFIG_HELPER_SHA256):
        raise ValueError("A30 collection verifier source changed")
    sys.path.insert(0, str(verifier_path.parent))
    from verify_grouped_parent_collection import verify_seed

    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "plan_sha256": sha256(plan_path),
                          "verifier_sha256": VERIFIER_SHA256,
                          "available_manifests": [seed for seed in seeds if
                            (study / f"a1_seed{seed}_export_manifest.json").exists()]},
                         sort_keys=True), flush=True)
        return
    status_path = study / "a1_collection_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    results = {}
    write_json(status_path, {"status": "waiting_for_a1", "started_at": now()})
    try:
        deadline = time.monotonic() + args.timeout_seconds
        for seed in seeds:
            manifest_path = study / f"a1_seed{seed}_export_manifest.json"
            while not manifest_path.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"A1 seed {seed} export did not arrive")
                write_json(status_path, {"status": "waiting_for_a1", "seed": seed,
                                         "completed_seeds": results, "updated_at": now()})
                time.sleep(args.poll_seconds)
            settle_deadline = min(deadline, time.monotonic() + args.settle_seconds)
            while True:
                try:
                    result = verify_seed(repo, study, plan, seed)
                    break
                except (FileNotFoundError, ValueError) as error:
                    if time.monotonic() >= settle_deadline:
                        raise RuntimeError(f"A1 seed {seed} export failed integrity gate: {error}") from error
                    write_json(status_path, {"status": "settling_transfer", "seed": seed,
                                             "last_error": str(error),
                                             "completed_seeds": results,
                                             "updated_at": now()})
                    time.sleep(max(0.0, min(args.poll_seconds,
                                            settle_deadline - time.monotonic())))
            receipt_path = study / f"collection_a1_seed{seed}.json"
            if receipt_path.exists():
                raise FileExistsError(receipt_path)
            write_json(receipt_path, {"status": "verified", "verified_at": now(),
                                      "plan_sha256": sha256(plan_path), **result})
            results[str(seed)] = {"receipt_sha256": sha256(receipt_path),
                                  "checkpoint_sha256": result["checkpoint_sha256"]}
            write_json(status_path, {"status": "seed_verified", "seed": seed,
                                     "completed_seeds": results, "updated_at": now()})
            print(json.dumps({"status": "seed_verified", **result}, sort_keys=True),
                  flush=True)
        write_json(status_path, {"status": "complete", "completed_seeds": results,
                                 "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error), "completed_seeds": results,
                                 "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--seeds", default="42,43,44")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--settle-seconds", type=int, default=600)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
