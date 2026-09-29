#!/usr/bin/env python3
"""Wait for a complete grouped graph generation and send it to A30."""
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


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if Path(args.variant).name != args.variant or not args.variant.endswith("_minocc100"):
        raise ValueError("Variant must be a simple minocc100 name")
    graphs = repo / "data/processed" / args.variant
    study = repo / ".runtime/factor-consequence-20260928/grouped_graph_export_v1"
    if study.exists():
        raise FileExistsError(study)
    study.mkdir(parents=True)
    status_path = study / "status.json"
    write_json(status_path, {"status": "waiting_for_graphs",
                             "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        deadline = time.monotonic() + args.timeout_seconds
        receipt_path = graphs / "grouped_generation_status.json"
        summary_path = graphs / "grouped_generation_summary.json"
        while True:
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt.get("status") == "failed":
                    raise RuntimeError(f"Graph generation failed: {receipt}")
                if receipt.get("status") == "complete":
                    if receipt.get("summary_sha256") != sha256(summary_path):
                        raise ValueError("Graph completion summary checksum differs")
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError("Graph generation did not complete before deadline")
            time.sleep(30)
        summary = json.loads(summary_path.read_text())
        if (set(summary["splits"]) != {"train", "val"}
                or set(summary["representations"]) != {"eswc_passive", "factorized"}
                or summary["training_performed"]):
            raise ValueError("Unexpected grouped graph generation scope")
        files = {}
        for path in sorted(graphs.rglob("*")):
            if not path.is_file():
                continue
            if ".tmp" in path.name or ".rsync-partial" in path.parts:
                raise ValueError(f"Incomplete graph output file: {path}")
            files[str(path.relative_to(graphs))] = {
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
        if not files or summary["shards"] < 1:
            raise ValueError("No completed grouped graph shards")
        expected_shards = set()
        for manifest_path in graphs.glob("*.manifest.json"):
            manifest = json.loads(manifest_path.read_text())
            for item in manifest.get("ordered_shards", []):
                shard = repo / item["path"]
                relative = str(shard.relative_to(graphs))
                if relative not in files or files[relative]["sha256"] != item["sha256"]:
                    raise ValueError(f"Graph shard and manifest disagree: {relative}")
                expected_shards.add(relative)
        if len(expected_shards) != summary["shards"]:
            raise ValueError("Graph manifest coverage differs from generation summary")
        manifest = {
            "stage": "grouped_graph_h100_to_a30_transfer",
            "variant": args.variant,
            "source_graph_summary_sha256": sha256(summary_path),
            "files": files,
            "shards": len(expected_shards),
            "total_bytes": sum(item["bytes"] for item in files.values()),
            "destination": "a30-experiments:data/processed/" + args.variant,
            "destination_verified": False,
        }
        write_json(study / "manifest.json", manifest)
        write_json(status_path, {"status": "transferring", "files": len(files),
                                 "bytes": manifest["total_bytes"],
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        source = str(graphs.relative_to(repo)) + "/"
        destination = "a30-experiments:" + str(graphs.relative_to(repo)) + "/"
        subprocess.run([
            str(repo / ".runtime/tools/rsync"), "-rlt", "--partial-dir=.rsync-partial",
            "-e", "ssh -F .runtime/ssh/config", source, destination,
        ], cwd=repo, check=True)
        write_json(status_path, {"status": "sent_unverified",
                                 "manifest_sha256": sha256(study / "manifest.json"),
                                 "completed_at": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"status": "sent_unverified", "files": len(files),
                          "shards": len(expected_shards),
                          "bytes": manifest["total_bytes"]}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error),
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--variant", required=True)
    result.add_argument("--timeout-seconds", type=int, default=21600)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
