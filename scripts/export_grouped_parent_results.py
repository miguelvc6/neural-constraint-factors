#!/usr/bin/env python3
"""Send verified H100 A1 parent checkpoints and logs to the A30 worktree."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def transfer(transfer_root: Path, sources: list[Path]) -> None:
    command = [str(transfer_root / ".runtime/tools/rsync"), "-rltR",
               "--partial-dir=.rsync-partial", "-e", "ssh -F .runtime/ssh/config"]
    command.extend("./" + str(path.relative_to(transfer_root)) for path in sources)
    command.append("a30-experiments:./")
    subprocess.run(command, cwd=transfer_root, check=True)


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    transfer_root = repo.parents[1]
    if repo != transfer_root / ".runtime/grouped-training-worktree":
        raise ValueError("Expected isolated grouped training worktree under H100 repository")
    study = repo / ".runtime/factor-consequence-20260928/grouped_parent_plan_v1"
    plan = json.loads((study / "plan.json").read_text())
    if plan["confirmation_rows_used"] != 0:
        raise ValueError("Result transfer cannot include confirmation outcomes")
    status_path = study / "a1_export_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_a1",
                             "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        deadline = time.monotonic() + args.timeout_seconds
        results = {}
        for seed in plan["seeds"]:
            key = f"A1:{seed}"
            queue_path = study / "queue_a1_status.json"
            while True:
                queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
                if queue.get("status") == "failed":
                    raise RuntimeError(f"A1 parent queue failed: {queue}")
                if key in queue.get("receipts", {}):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"A1 parent seed {seed} did not finish")
                session = subprocess.run(["tmux", "has-session", "-t",
                                          "grouped-parent-a1-queue"], capture_output=True)
                if session.returncode:
                    time.sleep(2)
                    if not queue_path.exists() or key not in json.loads(
                            queue_path.read_text()).get("receipts", {}):
                        raise RuntimeError("A1 queue vanished before verified completion")
                time.sleep(60)
            run_dir = repo / Path(plan["runs"][key]["config"]).parent
            receipt = json.loads((run_dir / "training_complete.json").read_text())
            if receipt.get("status") != "complete":
                raise ValueError(f"A1 seed {seed} lacks completed training receipt")
            if receipt["artifacts"]["checkpoint.pth"]["sha256"] != (
                    queue["receipts"][key]["checkpoint_sha256"]):
                raise ValueError(f"A1 seed {seed} checkpoint differs from queue")
            files = {}
            for path in sorted(run_dir.rglob("*")):
                if not path.is_file():
                    continue
                if ".tmp" in path.name:
                    raise ValueError(f"Incomplete model output: {path}")
                files[str(path.relative_to(run_dir))] = {
                    "sha256": sha256(path), "bytes": path.stat().st_size,
                }
            for name, item in receipt["artifacts"].items():
                if files[name] != {"sha256": item["sha256"],
                                    "bytes": item["size_bytes"]}:
                    raise ValueError(f"A1 seed {seed} receipt differs from files: {name}")
            log_path = study / f"a1_seed{seed}.log"
            exit_path = study / f"a1_seed{seed}.exit"
            if not log_path.is_file() or exit_path.read_text().strip() != "0":
                raise ValueError(f"A1 seed {seed} log/exit receipt missing")
            manifest_path = study / f"a1_seed{seed}_export_manifest.json"
            manifest = {
                "stage": "verified_grouped_a1_parent_h100_to_a30",
                "plan_sha256": sha256(study / "plan.json"),
                "seed": seed,
                "run_directory": str(run_dir.relative_to(repo)),
                "files": files,
                "log_sha256": sha256(log_path),
                "exit_sha256": sha256(exit_path),
                "total_model_bytes": sum(item["bytes"] for item in files.values()),
                "destination_verified": False,
            }
            write_json(manifest_path, manifest)
            write_json(status_path, {"status": "transferring", "seed": seed,
                                     "completed_seeds": results,
                                     "updated_at": datetime.now(timezone.utc).isoformat()})
            transfer(transfer_root, [run_dir, log_path, exit_path, manifest_path])
            results[str(seed)] = {"manifest_sha256": sha256(manifest_path),
                                  "checkpoint_sha256": files["checkpoint.pth"]["sha256"],
                                  "model_bytes": manifest["total_model_bytes"]}
            write_json(status_path, {"status": "seed_sent_unverified", "seed": seed,
                                     "completed_seeds": results,
                                     "updated_at": datetime.now(timezone.utc).isoformat()})
        write_json(status_path, {"status": "sent_unverified", "completed_seeds": results,
                                 "completed_at": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"status": "sent_unverified", "seeds": list(results)},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error),
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
