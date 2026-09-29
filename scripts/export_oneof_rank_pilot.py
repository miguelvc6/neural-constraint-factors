#!/usr/bin/env python3
"""Export one completed expanded-oneOf A1 run through the restricted VM channel."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    source = study / args.run_name
    status_path = study / f"export-{args.run_name}.json"
    if status_path.exists():
        raise FileExistsError(f"Refusing to overwrite export receipt: {status_path}")
    atomic_json(status_path, {"status": "preparing",
                              "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        status = json.loads((source / "status.json").read_text())
        config = json.loads((source / "config.json").read_text())
        if status.get("status") != "complete" or config["args"]["model"] != "a1":
            raise ValueError("Export requires a completed A1 pilot")
        for name, key in (("config.json", "config_sha256"),
                          (f"epoch{status['epochs']}.pt", "final_checkpoint_sha256"),
                          ("learning_curve.json", "learning_curve_sha256"),
                          (f"validation_rows_epoch{status['epochs']}.jsonl", "final_validation_rows_sha256")):
            if sha256(source / name) != status[key]:
                raise ValueError(f"Completion hash mismatch: {name}")
        entries = {}
        for line in (source / "files.sha256").read_text().splitlines():
            digest, name = line.split(None, 1)
            name = name.removeprefix("./")
            if name in entries or "/" in name or name == "files.sha256":
                raise ValueError(f"Invalid manifest entry: {name}")
            entries[name] = digest
        actual = {path.name for path in source.iterdir() if path.is_file()} - {"files.sha256"}
        if set(entries) != actual:
            raise ValueError("Manifest file list differs")
        for name, digest in entries.items():
            if sha256(source / name) != digest:
                raise ValueError(f"Manifest hash mismatch: {name}")
        repo = study.parents[1]
        rsync = repo / ".runtime/tools/rsync"
        ssh_config = repo / ".runtime/ssh/config"
        if not rsync.is_file() or not ssh_config.is_file():
            raise FileNotFoundError("Restricted H100-to-A30 transfer tooling is unavailable")
        target = f"a30-experiments:.runtime/factor-consequence-20260928/{args.target_name}/"
        shell = f"ssh -F {ssh_config}"
        atomic_json(status_path, {"status": "transferring", "target": target,
                                  "files": len(entries),
                                  "manifest_sha256": sha256(source / "files.sha256")})
        subprocess.run([str(rsync), "-rlt", "--partial-dir=.rsync-partial",
                        "--exclude=files.sha256", "-e", shell, str(source) + "/", target], check=True)
        subprocess.run([str(rsync), "-rlt", "-e", shell,
                        str(source / "files.sha256"), target], check=True)
        atomic_json(status_path, {"status": "exported", "target": target,
                                  "files": len(entries),
                                  "manifest_sha256": sha256(source / "files.sha256"),
                                  "completed_at": datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        atomic_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                  "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--target-name", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
