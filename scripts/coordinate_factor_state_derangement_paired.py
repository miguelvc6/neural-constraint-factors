#!/usr/bin/env python3
"""Run the paired factor-state derangement analysis after verified VM replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def valid_completion(directory: Path, fields: dict[str, str]) -> dict | None:
    receipt = directory / "status.json"
    if not receipt.exists():
        return None
    status = json.loads(receipt.read_text())
    if status.get("status") == "failed":
        raise RuntimeError(f"Upstream stage failed: {receipt}: {status}")
    if status.get("status") != "complete":
        return None
    for field, name in fields.items():
        file = directory / name
        if not file.is_file() or sha256(file) != status.get(field):
            raise ValueError(f"Upstream hash mismatch: {file}")
    return status


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    root = study / "derangement_ablation_v1"
    receipt = root / "paired_coordinator_status.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    script = study / "analyze_factor_state_ablation_paired_v1.py"
    paired_metrics = study / "analyze_conflictwith_repairability_paired_v1.py"
    if not script.is_file() or not paired_metrics.is_file():
        raise FileNotFoundError("Missing staged paired-analysis script")
    write_json(receipt, {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                         "source_sha256": sha256(Path(__file__).resolve())})
    replay = root / "common_device_repairability_v1"
    output = root / "paired_bootstrap_v1"
    coordinator = root / "evaluate_coordinator_status.json"
    try:
        deadline = time.monotonic() + args.timeout_seconds
        while True:
            if coordinator.exists():
                state = json.loads(coordinator.read_text())
                if state.get("status") == "failed":
                    raise RuntimeError(f"Replay coordinator failed: {state}")
            upstream = valid_completion(replay, {"summary_sha256": "summary.json",
                                                 "rows_sha256": "rows.jsonl"})
            if upstream is not None:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {replay}")
            print(json.dumps({"status": "waiting", "at": datetime.now(timezone.utc).isoformat()}),
                  flush=True)
            time.sleep(args.poll_seconds)
        subprocess.run([sys.executable, str(script),
                        "--aligned-dir", str(study / "conflictwith_repairability_heads96_v1"),
                        "--ablated-dir", str(replay),
                        "--paired-metrics-script", str(paired_metrics),
                        "--output-dir", str(output)], check=True)
        final = valid_completion(output, {"summary_sha256": "summary.json"})
        if final is None:
            raise RuntimeError("Paired analysis has no complete receipt")
        write_json(receipt, {"status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
                             "source_sha256": sha256(Path(__file__).resolve()),
                             "replay_summary_sha256": upstream["summary_sha256"],
                             "paired_summary_sha256": final["summary_sha256"]})
        print(json.dumps({"status": "complete", "paired_summary_sha256":
                          final["summary_sha256"]}), flush=True)
    except Exception as error:
        write_json(receipt, {"status": "failed", "error_type": type(error).__name__,
                             "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--study-root", required=True)
    result.add_argument("--timeout-seconds", type=int, default=14400)
    result.add_argument("--poll-seconds", type=int, default=60)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
