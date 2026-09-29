#!/usr/bin/env python3
"""Import A30's grouped full gate onto H100 once the recipe is frozen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


REPO = Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
FULL = RUNTIME / "grouped_full_consequence_v1"
IMPORTER = RUNTIME / "import_grouped_full_gate_v1.py"
IMPORTER_SHA256 = "e6d8ed94013fa1253b6671a504f9825015c2940c2f446be5f596dd691bf74001"
STATUS = FULL / "gate_import_queue_status_v1.json"
RECEIPT = FULL / "gate_import_status_v1.json"
STAGING = FULL / "incoming_a30_gate_v1"
RECIPE = FULL / "recipe_v1.json"
REMOTE_RECIPE = ("a30-experiments:./.runtime/grouped-training-worktree/" +
                 str(RECIPE))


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def a30_preflight(repo: Path) -> dict:
    command = [str(repo / ".venv/bin/python"), str(repo / IMPORTER),
               "--repository-root", str(repo), "--preflight-only"]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"A30 grouped gate preflight failed: {result.stderr.strip()}")
    value = json.loads(result.stdout.strip().splitlines()[-1])
    if value.get("status") != "preflight_ok":
        raise ValueError("A30 grouped gate preflight response differs")
    return value


def remote_recipe_present(repo: Path) -> bool:
    transfer_root = repo.parents[1]
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted A30 pull tools are absent")
    probe = repo / STAGING / "recipe_presence_probe.json"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.unlink(missing_ok=True)
    subprocess.run([str(rsync), "-rlt", "--ignore-missing-args",
                    "-e", "ssh -F .runtime/ssh/config",
                    REMOTE_RECIPE, str(probe)], cwd=transfer_root, check=True)
    return probe.is_file()


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if repo != REPO:
        raise ValueError("Grouped gate import queue requires H100 isolated checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / IMPORTER) != IMPORTER_SHA256:
        raise ValueError("Grouped gate import source or checkout changed")
    state = a30_preflight(repo)
    if args.preflight_only:
        print(json.dumps({**state, "remote_recipe_present":
                          remote_recipe_present(repo) if state["a30_readiness"] ==
                          "ready_for_recipe" else False}, sort_keys=True), flush=True)
        return
    status_path = repo / STATUS
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_a30_gate", "started_at": now()})
    started = time.monotonic()
    try:
        while True:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("A30 grouped full gate or recipe did not arrive")
            if state["a30_readiness"] in {"failed", "needs_training_stability_review"}:
                raise RuntimeError(f"A30 grouped gate needs review: {state['a30_readiness']}")
            if state["a30_readiness"] == "ready_for_recipe":
                if remote_recipe_present(repo):
                    write_json(status_path, {"status": "importing", "updated_at": now()})
                    log = repo / FULL / "gate_import_queue_v1.log"
                    with log.open("a") as stream:
                        result = subprocess.run([str(repo / ".venv/bin/python"),
                                                 str(repo / IMPORTER),
                                                 "--repository-root", str(repo)],
                                                cwd=repo, stdout=stream,
                                                stderr=subprocess.STDOUT)
                    if result.returncode:
                        raise RuntimeError(f"Grouped gate importer returned {result.returncode}: {log}")
                    receipt = read_json(repo / RECEIPT)
                    if (receipt.get("status") != "verified" or
                            receipt.get("recipe_sha256") != sha256(repo / RECIPE)):
                        raise ValueError("H100 grouped gate import receipt differs")
                    write_json(status_path, {"status": "complete",
                                             "recipe_sha256": receipt["recipe_sha256"],
                                             "readiness_audit_sha256":
                                                 receipt["readiness_audit_sha256"],
                                             "completed_at": now()})
                    return
                waiting = "waiting_for_recipe"
            else:
                waiting = "waiting_for_a30_gate"
            write_json(status_path, {"status": waiting, "updated_at": now()})
            time.sleep(args.poll_seconds)
            if sha256(repo / IMPORTER) != IMPORTER_SHA256:
                raise ValueError("Grouped gate importer changed while waiting")
            state = a30_preflight(repo)
    except Exception as error:
        write_json(status_path, {"status": "failed",
                                 "error_type": type(error).__name__,
                                 "error": str(error), "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid grouped gate import wait interval")
    return args


if __name__ == "__main__":
    run(parser())
