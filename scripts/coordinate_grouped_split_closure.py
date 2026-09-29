#!/usr/bin/env python3
"""Wait for the training scope index, then run prelisted label-blind closures."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

EXPECTED_INDEX_SOURCE = "89b80f8111c2c7b920a7f142fd1cbbe2b915fa2e6d73cca65bd129367d3df03a"
EXPECTED_CLOSURE_SOURCE = "eff80a9526ae5ed8465a196aeb4a4b418c090f8d4de47fc5ff62219d3b4406e3"
EXPECTED_DEVELOPMENT_SOURCE_KEYS = "525cc4de8719b8e97bbe74b27928c31e4da0a1520ff1d52d91efefa165064ddb"
CASES = (
    ("conflictWith|type", "any"),
    ("conflictWith|type", "focus"),
    ("conflictWith|type", "primary_focus"),
    ("conflictWith|itemRequiresStatement", "any"),
    ("conflictWith|itemRequiresStatement", "focus"),
    ("conflictWith|itemRequiresStatement", "primary_focus"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = study / "grouped_closure_coordinator_v1"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "waiting_for_index", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        closure_script = study / "audit_grouped_split_closure_v1.py"
        if sha256(closure_script) != EXPECTED_CLOSURE_SOURCE:
            raise ValueError("Staged closure script hash differs")
        index_source = study / "index_training_scoped_interactions_v1.py"
        if sha256(index_source) != EXPECTED_INDEX_SOURCE:
            raise ValueError("Staged index source hash differs")
        index = study / "training_scope_index_v1"
        while True:
            path = index / "status.json"
            if path.exists():
                status = json.loads(path.read_text())
                if status.get("status") == "complete":
                    summary_path = index / "summary.json"
                    if status.get("summary_sha256") != sha256(summary_path):
                        raise ValueError("Index completion summary checksum differs")
                    summary = json.loads(summary_path.read_text())
                    if summary.get("source_sha256") != EXPECTED_INDEX_SOURCE:
                        raise ValueError("Index result source hash differs")
                    break
                if status.get("status") == "failed":
                    raise RuntimeError(f"Structural index failed: {status}")
            time.sleep(60)
        results = []
        for case_number, (pair, scope) in enumerate(CASES, start=1):
            slug = pair.replace("|", "_").lower()
            result = study / f"grouped_closure_{slug}_{scope}_v1"
            if result.exists():
                raise FileExistsError(result)
            write_json(output / "status.json", {
                "status": "running", "case": case_number, "pair": pair, "scope": scope,
                "completed_cases": len(results),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            command = [
                sys.executable, str(closure_script),
                "--repository-root", str(repository),
                "--index-dir", str(index),
                "--pair", pair,
                "--scope", scope,
                "--expected-development-source-key-sha256", EXPECTED_DEVELOPMENT_SOURCE_KEYS,
                "--output-dir", str(result),
            ]
            with (output / f"case-{case_number:02d}.log").open("w") as log:
                subprocess.run(command, cwd=repository, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            receipt = json.loads((result / "status.json").read_text())
            summary_path = result / "summary.json"
            if receipt.get("status") != "complete" or receipt.get("summary_sha256") != sha256(summary_path):
                raise ValueError(f"Closure completion checksum differs: {result}")
            results.append({
                "pair": pair, "scope": scope,
                "summary_sha256": receipt["summary_sha256"],
                "result_path": str(result.relative_to(study)),
            })
        aggregate = {
            "stage": "training_origin_grouped_closure_resource_batch",
            "source_sha256": sha256(Path(__file__).resolve()),
            "index_summary_sha256": sha256(index / "summary.json"),
            "cases": results,
        }
        write_json(output / "summary.json", aggregate)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "cases": len(results)}), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--study-root", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
