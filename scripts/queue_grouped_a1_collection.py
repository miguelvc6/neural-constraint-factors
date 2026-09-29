#!/usr/bin/env python3
"""Verify arriving H100 A1 parent exports on A30 without laptop polling."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
VERIFIER_SHA256 = "77318eae9f5b298dbbad6df3fef5e4f041ab26b150e0f7fcca2b60b54f7dd65d"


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
    if (plan.get("stage") != "fresh_grouped_historical_parent_training_roster" or
            plan.get("confirmation_rows_used") != 0):
        raise ValueError("A30 grouped parent plan is not frozen")
    seeds = [int(value) for value in args.seeds.split(",")]
    if (not seeds or len(seeds) != len(set(seeds)) or
            any(seed not in plan["seeds"] for seed in seeds) or
            args.poll_seconds < 1 or args.timeout_seconds < 1 or args.settle_seconds < 1):
        raise ValueError("Invalid seed roster or collection polling interval")
    verifier_path = repo / "scripts/verify_grouped_parent_collection.py"
    if sha256(verifier_path) != VERIFIER_SHA256:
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
    result.add_argument("--seeds", default="42,43,44")
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--settle-seconds", type=int, default=600)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
