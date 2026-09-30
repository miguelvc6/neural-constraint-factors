#!/usr/bin/env python3
"""Transfer completed H100 action/pathway artifacts to A30 with receipts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


REPOS = {
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
FULL_TRAIN = RUNTIME / "grouped_action_aux_replication_v1"
FULL_EVAL = RUNTIME / "grouped_action_aux_replication_v1_eval_v1"
OFF_TRAIN = RUNTIME / "grouped_pressure_off_action_aux_v1"
OFF_EVAL = RUNTIME / "grouped_pressure_off_action_aux_eval_v1"
TRANSFER = RUNTIME / "grouped_action_pathway_transfer_v1"
SEEDS = (43, 44)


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
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def source_roots(repository: Path) -> list[Path]:
    return [repository / FULL_TRAIN,
            repository / FULL_EVAL,
            repository / OFF_TRAIN,
            *(repository / OFF_EVAL / f"seed{seed}" for seed in SEEDS),
            repository / TRANSFER / "h100_off_evaluation_status.json"]


def inventory(repository: Path, roots: list[Path]) -> dict:
    files = {}
    for root in roots:
        if not root.exists() or root.is_symlink():
            raise ValueError(f"Missing or symlinked action result: {root}")
        paths = sorted(root.rglob("*")) if root.is_dir() else [root]
        for path in paths:
            if path.is_symlink():
                raise ValueError(f"Symlink in action result: {path}")
            if path.is_dir():
                continue
            if (not path.is_file() or path.name.endswith(".tmp") or
                    ".rsync-partial" in path.parts):
                raise ValueError(f"Incomplete action result: {path}")
            relative = str(path.relative_to(repository))
            if relative in files:
                raise ValueError(f"Duplicate action result: {relative}")
            files[relative] = {"sha256": sha256(path),
                               "bytes": path.stat().st_size}
    if not files:
        raise ValueError("Empty action result bundle")
    return files


def verified_results(repository: Path) -> dict:
    full_train = read_json(repository / FULL_TRAIN / "status.json")
    full_eval = read_json(repository / FULL_EVAL / "status.json")
    off_train = read_json(repository / OFF_TRAIN / "queue_h100_status.json")
    off_eval = read_json(repository / OFF_EVAL / "status.json")
    expected_full = {f"seed{seed}:{variant}:{arm}" for seed in SEEDS
                     for variant in ("graph_only", "graph_plus_action")
                     for arm in ("a1", "b0")}
    expected_off = {f"seed{seed}:{variant}:a1_off" for seed in SEEDS
                    for variant in ("graph_only", "graph_plus_action")}
    if (any(x.get("status") != "complete" for x in
            (full_train, full_eval, off_train, off_eval)) or
            set(full_train.get("completed_jobs", {})) != expected_full or
            set(off_train.get("completed_jobs", {})) != expected_off or
            set(full_eval.get("completed_seeds", {})) != {"43", "44"} or
            set(off_eval.get("completed_seeds", {})) != {"43", "44"} or
            full_train.get("source_commit") != SOURCE_COMMIT or
            off_train.get("source_commit") != SOURCE_COMMIT):
        raise ValueError("H100 action/pathway campaign is incomplete")
    for root, parent in ((FULL_EVAL, full_eval), (OFF_EVAL, off_eval)):
        for seed in SEEDS:
            result = repository / root / f"seed{seed}"
            status_path = result / "status.json"
            status = read_json(status_path)
            if (status.get("status") != "complete" or
                    sha256(status_path) !=
                    parent["completed_seeds"][str(seed)]["status_sha256"]):
                raise ValueError(f"H100 seed {seed} evaluation receipt differs")
            for name, expected in status.items():
                if name.endswith("_sha256") and sha256(result / name[:-7]) != expected:
                    raise ValueError(f"H100 seed {seed} result file differs: {name}")
    return {"full_training_status_sha256": sha256(repository / FULL_TRAIN / "status.json"),
            "full_evaluation_status_sha256": sha256(repository / FULL_EVAL / "status.json"),
            "off_training_status_sha256": sha256(repository / OFF_TRAIN / "queue_h100_status.json"),
            "off_evaluation_status_sha256": sha256(repository / OFF_EVAL / "status.json")}


def restricted_rsync(repository: Path, roots: list[Path],
                     manifest_path: Path) -> None:
    transfer_root = repository.parents[1]
    if repository != transfer_root / ".runtime/grouped-training-worktree":
        raise ValueError("Unexpected H100 transfer checkout")
    rsync = transfer_root / ".runtime/tools/rsync"
    ssh_config = transfer_root / ".runtime/ssh/config"
    if not rsync.is_file() or not ssh_config.is_file():
        raise FileNotFoundError("Restricted H100-to-A30 transfer route missing")
    base = [str(rsync), "-rltR", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config"]
    source = ["./" + str(path.relative_to(transfer_root)) for path in roots]
    subprocess.run([*base, *source, "a30-experiments:./"],
                   cwd=transfer_root, check=True)
    subprocess.run([*base, "./" + str(manifest_path.relative_to(transfer_root)),
                    "a30-experiments:./"], cwd=transfer_root, check=True)


def export(repository: Path, args: argparse.Namespace) -> None:
    root = repository / TRANSFER
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": "h100",
            "off_evaluation_status": read_json(
                repository / OFF_EVAL / "status.json").get("status")}), flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "export_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_results",
                                  "started_at": now()})
    began = time.monotonic()
    try:
        while True:
            status = read_json(repository / OFF_EVAL / "status.json")
            if status.get("status") == "failed":
                raise RuntimeError("H100 pressure-off action evaluation failed")
            if status.get("status") == "complete":
                break
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("H100 action/pathway results did not finish")
            if subprocess.run(["tmux", "has-session", "-t",
                               "grouped-pressure-off-action-eval-h100"],
                              capture_output=True).returncode:
                raise RuntimeError("H100 action/pathway evaluator is not live")
            time.sleep(args.poll_seconds)
        receipts = verified_results(repository)
        shutil.copyfile(repository / OFF_EVAL / "status.json",
                        root / "h100_off_evaluation_status.json")
        roots = source_roots(repository)
        files = inventory(repository, roots)
        manifest = {"stage": "grouped_action_pathway_h100_results_v1",
            "source_commit": SOURCE_COMMIT,
            "source_sha256": sha256(Path(__file__).resolve()),
            "seeds": list(SEEDS), "status_receipts": receipts,
            "files": files}
        manifest_path = root / "manifest.json"
        write_json(manifest_path, manifest)
        restricted_rsync(repository, roots, manifest_path)
        write_json(status_path, {"status": "sent_unverified",
                    "manifest_sha256": sha256(manifest_path),
                    "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed",
                    "error_type": type(error).__name__, "error": str(error),
                    "updated_at": now()})
        raise


def import_results(repository: Path, args: argparse.Namespace) -> None:
    root = repository / TRANSFER
    manifest_path = root / "manifest.json"
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": "a30",
                          "manifest_present": manifest_path.is_file()}),
              flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "import_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    write_json(status_path, {"status": "waiting_for_manifest",
                                  "started_at": now()})
    began = time.monotonic()
    try:
        while not manifest_path.is_file():
            if time.monotonic() - began >= args.timeout_seconds:
                raise TimeoutError("H100 action/pathway manifest absent")
            time.sleep(args.poll_seconds)
        manifest = read_json(manifest_path)
        if (manifest.get("stage") != "grouped_action_pathway_h100_results_v1" or
                manifest.get("source_commit") != SOURCE_COMMIT or
                manifest.get("source_sha256") != sha256(Path(__file__).resolve()) or
                manifest.get("seeds") != list(SEEDS)):
            raise ValueError("H100 action/pathway manifest identity differs")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("Empty H100 action/pathway file manifest")
        allowed = tuple(str(path) for path in
                        (FULL_TRAIN, FULL_EVAL, OFF_TRAIN,
                         OFF_EVAL / "seed43", OFF_EVAL / "seed44"))
        special = str(TRANSFER / "h100_off_evaluation_status.json")
        for name, item in files.items():
            relative = Path(name)
            if (relative.is_absolute() or ".." in relative.parts or
                    not (name == special or any(
                        name.startswith(prefix + "/") for prefix in allowed))):
                raise ValueError(f"Unexpected H100 result path: {name}")
            path = repository / relative
            if (path.is_symlink() or not path.is_file() or
                    path.stat().st_size != item.get("bytes") or
                    sha256(path) != item.get("sha256")):
                raise ValueError(f"Imported H100 artifact differs: {name}")
        receipts = manifest["status_receipts"]
        paths = {
            "full_training_status_sha256": repository / FULL_TRAIN / "status.json",
            "full_evaluation_status_sha256": repository / FULL_EVAL / "status.json",
            "off_training_status_sha256": repository / OFF_TRAIN / "queue_h100_status.json",
            "off_evaluation_status_sha256": root / "h100_off_evaluation_status.json",
        }
        if any(sha256(path) != receipts[name] for name, path in paths.items()):
            raise ValueError("Imported H100 campaign status receipt differs")
        for seed in SEEDS:
            off_status = read_json(repository / OFF_EVAL / f"seed{seed}/status.json")
            if off_status.get("status") != "complete":
                raise ValueError(f"Imported H100 seed {seed} pathway result incomplete")
        write_json(status_path, {"status": "verified",
                    "manifest_sha256": sha256(manifest_path),
                    "file_count": len(files), "completed_at": now()})
    except Exception as error:
        write_json(status_path, {"status": "failed",
                    "error_type": type(error).__name__, "error": str(error),
                    "updated_at": now()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "import"))
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=1209600)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repository = Path(args.repository_root).resolve()
    if (repository != REPOS["h100" if args.mode == "export" else "a30"] or
            args.poll_seconds < 1 or args.timeout_seconds < 1):
        raise ValueError("Wrong transfer host or non-positive poll/deadline")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Transfer checkout differs from frozen campaign")
    if args.mode == "export":
        export(repository, args)
    else:
        import_results(repository, args)


if __name__ == "__main__":
    main()
