#!/usr/bin/env python3
"""Collect H100 comparison recovery records separately from scientific outputs."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import time


RUNTIME = Path(".runtime/factor-consequence-20260928")
OFF = RUNTIME / "grouped_pressure_off_consequence_v1"
TRANSFER = RUNTIME / "grouped_pressure_recovery_h100_transfer_v1"
ORIGINAL_TRANSFER = RUNTIME / "transfer_grouped_pressure_off_results_v1.py"
ORIGINAL_SHA256 = "564afed8ae42c05549a04a4fff21ccbe54d8c7ba1f748c90e4f71f153caa7f4d"
RECOVERY_SOURCE = RUNTIME / "recover_grouped_pressure_comparison_v2.py"
RECOVERY_SHA256 = "837b1b67654c4d027de9a85a26fc4a35bd6c946be3074bad8eb16bfdecfdbd8b"
COMPARISON_SOURCE = RUNTIME / "compare_grouped_pressure_control_v2.py"
COMPARISON_SHA256 = "4d10273cfdb65fc92872a1904598b6c0eccae4aadb755bfb8a3f97394a54d0c9"
STAGE = "grouped_pressure_h100_recovery_records_v1"
SEEDS = (43, 44)


def source_roots() -> list[Path]:
    return [OFF / "comparison_recovery_v2", OFF / "recovery_h100_session_v2.log",
            OFF / "queue_h100_status_v1.json", RECOVERY_SOURCE, COMPARISON_SOURCE,
            *(OFF / f"queue_h100_seed{seed}_recovery_v2.log" for seed in SEEDS),
            *(OFF / "plans" / f"h100_seed{seed}.json" for seed in SEEDS),
            *(OFF / "runner" / f"h100-seed{seed}.json" for seed in SEEDS)]


def load_transfer(repo: Path):
    path = repo / ORIGINAL_TRANSFER
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("Frozen scientific result transfer source differs")
    spec = importlib.util.spec_from_file_location("frozen_pressure_result_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_payload(payload: Path, files: dict, transfer) -> None:
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty recovery record inventory")
    actual = transfer.inventory(payload, [payload])
    required = transfer.inventory(payload, [payload / name for name in source_roots()])
    if set(actual) != set(required) or actual != files:
        raise ValueError("Recovery record inventory or checksum differs")
    for path, digest in ((RECOVERY_SOURCE, RECOVERY_SHA256),
                         (COMPARISON_SOURCE, COMPARISON_SHA256)):
        if transfer.sha256(payload / path) != digest:
            raise ValueError("Recovered comparison source differs")
    queue = transfer.read_json(payload / OFF / "queue_h100_status_v1.json")
    if (queue.get("status") != "complete" or queue.get("host") != "h100" or
            set(queue.get("completed_seeds", {})) != {"43", "44"}):
        raise ValueError("Recovery queue is incomplete")
    failed = transfer.read_json(payload / OFF / "comparison_recovery_v2/failed_queue_status.json")
    if failed.get("host") != "h100" or failed.get("status") != "failed":
        raise ValueError("Original failed H100 queue receipt differs")
    for seed in SEEDS:
        archive = payload / OFF / "comparison_recovery_v2" / f"seed{seed}"
        receipt = transfer.read_json(archive / "manifest.json")
        original = transfer.read_json(archive / "original_plan.json")
        plan_path = payload / OFF / "plans" / f"h100_seed{seed}.json"
        plan = transfer.read_json(plan_path)
        ledger_path = payload / OFF / "runner" / f"h100-seed{seed}.json"
        ledger = transfer.read_json(ledger_path)
        completion = queue["completed_seeds"][str(seed)]
        if (receipt.get("seed") != seed or
                receipt.get("scientific_training_and_replay_jobs_changed") is not False or
                receipt.get("original_plan_sha256") != transfer.sha256(archive / "original_plan.json") or
                receipt.get("comparison_source_sha256") != COMPARISON_SHA256 or
                receipt.get("controller_source_sha256") != RECOVERY_SHA256 or
                completion.get("plan_sha256") != transfer.sha256(plan_path) or
                completion.get("ledger_sha256") != transfer.sha256(ledger_path) or
                ledger.get("status") != "complete"):
            raise ValueError(f"Recovery provenance differs for seed {seed}")
        expected = json.loads(json.dumps(original))
        jobs = [job for job in expected["jobs"] if job["id"] == "compare"]
        if len(jobs) != 1 or jobs[0]["argv"][1] != str(RUNTIME / "compare_grouped_pressure_control_v1.py"):
            raise ValueError("Unexpected original comparison specification")
        jobs[0]["argv"][1] = str(COMPARISON_SOURCE)
        expected["source_files"][str(COMPARISON_SOURCE)] = COMPARISON_SHA256
        if expected != plan:
            raise ValueError("Recovery changed scientific jobs or other plan fields")
        if receipt.get("original_ledger_sha256") is not None:
            failed_ledger = archive / "failed_ledger.json"
            if receipt["original_ledger_sha256"] != transfer.sha256(failed_ledger):
                raise ValueError("Archived failed ledger differs")
            if "Pressure parents differ beyond the residual pathway" not in (archive / "failed_comparison.log").read_text():
                raise ValueError("Archived comparison failed for a different reason")


def collect(repo: Path, transfer) -> Path:
    transfer.verify_completed_h100(repo)
    files = transfer.inventory(repo, [repo / name for name in source_roots()])
    root = repo / TRANSFER
    payload = root / "payload"
    if payload.exists():
        raise FileExistsError("Recovery payload already exists; inspect its receipt")
    for name in files:
        destination = payload / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, destination)
    validate_payload(payload, files, transfer)
    manifest_path = root / "manifest.json"
    transfer.write_json(manifest_path, {"stage": STAGE,
        "source_commit": transfer.SOURCE_COMMIT,
        "source_sha256": transfer.sha256(Path(__file__).resolve()),
        "seeds": list(SEEDS), "files": files})
    return manifest_path


def run(args) -> None:
    repo = Path(args.repository_root).resolve()
    transfer = load_transfer(repo)
    host = "h100" if args.mode == "export" else "a30"
    transfer.check_source(repo, host)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": host}), flush=True)
        return
    root = repo / TRANSFER
    status_path = root / f"{args.mode}_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    transfer.write_json(status_path, {"status": "waiting_for_completed_recovery" if host == "h100"
                                     else "waiting_for_manifest", "started_at": transfer.now()})
    began = time.monotonic()
    try:
        manifest_path = root / "manifest.json"
        while True:
            if host == "a30":
                ready = manifest_path.is_file()
            else:
                queue = transfer.read_json(repo / OFF / "queue_h100_status_v1.json")
                session_live = subprocess.run(["tmux", "has-session", "-t",
                    "=grouped-pressure-off-consequence-h100"], capture_output=True).returncode == 0
                recovery_live = subprocess.run(["tmux", "has-session", "-t",
                    "=grouped-pressure-off-consequence-recovery-h100"], capture_output=True).returncode == 0
                ready = queue.get("status") == "complete" and not session_live and not recovery_live
            if ready:
                break
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("Recovery collection prerequisite did not finish")
            time.sleep(args.poll_seconds)
        if host == "h100":
            manifest_path = collect(repo, transfer)
            transfer.rsync_transfer(repo, [root / "payload"], manifest_path)
            state = "sent_unverified"
        else:
            manifest = transfer.read_json(manifest_path)
            if (manifest.get("stage") != STAGE or manifest.get("source_commit") != transfer.SOURCE_COMMIT or
                    manifest.get("source_sha256") != transfer.sha256(Path(__file__).resolve()) or
                    manifest.get("seeds") != list(SEEDS)):
                raise ValueError("Imported recovery manifest identity differs")
            validate_payload(root / "payload", manifest.get("files"), transfer)
            state = "verified"
        transfer.write_json(status_path, {"status": state,
            "manifest_sha256": transfer.sha256(manifest_path),
            "source_sha256": transfer.sha256(Path(__file__).resolve()),
            "completed_at": transfer.now()})
    except Exception as error:
        transfer.write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                        "error": str(error), "updated_at": transfer.now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "import"))
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    args = parser.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        parser.error("Polling and timeout must be positive")
    run(args)
