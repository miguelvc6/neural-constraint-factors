#!/usr/bin/env python3
"""Independently verify H100 grouped A1 parents after transfer to A30."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")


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


def safe_relative(name: str) -> Path:
    if not isinstance(name, str):
        raise ValueError("Artifact name is not a string")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe artifact name: {name!r}")
    return Path(*path.parts)


def verify_file(path: Path, item: dict) -> str:
    if (path.is_symlink() or not path.is_file() or
            ("bytes" in item and path.stat().st_size != item["bytes"])):
        raise ValueError(f"Missing, linked or wrong-size artifact: {path}")
    actual = sha256(path)
    if actual != item.get("sha256"):
        raise ValueError(f"Artifact SHA256 mismatch: {path}")
    return actual


def verify_seed(repo: Path, study: Path, plan: dict, seed: int) -> dict:
    key = f"A1:{seed}"
    run_plan = plan["runs"][key]
    run_relative = safe_relative(run_plan["config"]).parent
    if (not run_relative.parts or run_relative.parts[0] != "models" or
            run_plan.get("host_initial_assignment") != "h100"):
        raise ValueError(f"A1 seed {seed} run location/host differs from the plan")
    run_dir = repo / run_relative
    manifest_path = study / f"a1_seed{seed}_export_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest.get("stage") != "verified_grouped_a1_parent_h100_to_a30" or
            manifest.get("seed") != seed or
            manifest.get("run_directory") != run_relative.as_posix() or
            manifest.get("plan_sha256") != sha256(study / "plan.json") or
            manifest.get("destination_verified") is not False):
        raise ValueError(f"H100 export identity mismatch for A1 seed {seed}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"A1 seed {seed} lacks a file inventory")
    expected = {safe_relative(name).as_posix() for name in files}
    actual = set()
    for path in run_dir.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Transferred run contains a symlink: {path}")
        if path.is_file():
            actual.add(path.relative_to(run_dir).as_posix())
    if actual != expected:
        raise ValueError(f"Transferred A1 seed {seed} file inventory differs: "
                         f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    for name, item in files.items():
        verify_file(run_dir / safe_relative(name), item)
    if manifest.get("total_model_bytes") != sum(item["bytes"] for item in files.values()):
        raise ValueError(f"A1 seed {seed} byte count differs")
    for suffix in ("log", "exit"):
        path = study / f"a1_seed{seed}.{suffix}"
        verify_file(path, {"sha256": manifest[f"{suffix}_sha256"]})
    if (study / f"a1_seed{seed}.exit").read_text().strip() != "0":
        raise ValueError(f"A1 seed {seed} returned a nonzero exit code")
    receipt = read_json(run_dir / "training_complete.json")
    if (receipt.get("status") != "complete" or receipt.get("schema_version") != 1 or
            receipt.get("completed_epochs", 0) < 1 or
            set(receipt.get("artifacts", {})) != {"checkpoint.pth", "config.json",
                                                  "training_history.json"}):
        raise ValueError(f"A1 seed {seed} training completion receipt is invalid")
    for name, item in receipt["artifacts"].items():
        if (files[name]["sha256"] != item["sha256"] or
                files[name]["bytes"] != item["size_bytes"]):
            raise ValueError(f"A1 seed {seed} training/export receipts disagree: {name}")
    config = read_json(run_dir / "config.json")
    identity = read_json(repo / "data/interim" / plan["variant"] / "identity_contract.json")
    if sha256(repo / "data/interim" / plan["variant"] / "identity_contract.json") != (
            plan["identity_contract_sha256"]):
        raise ValueError("A30 grouped identity contract changed")
    prepared = read_json(study / "prepared_manifest.json")
    snapshot = prepared["configs"][key]
    snapshot_path = repo / safe_relative(snapshot["snapshot"])
    if (prepared["plan_sha256"] != sha256(study / "plan.json") or
            snapshot["sha256"] != run_plan["sha256"] or
            sha256(snapshot_path) != run_plan["sha256"]):
        raise ValueError(f"A1 seed {seed} prepared config snapshot differs")
    initial = read_json(snapshot_path)
    if (config.get("identity_contract") != identity or
            config.get("comparison_protocol") != initial["comparison_protocol"] or
            config.get("training_config") != initial["training_config"] or
            {k: v for k, v in config.get("model_config", {}).items()
             if k != "num_factor_types"} !=
            {k: v for k, v in initial["model_config"].items()
             if k != "num_factor_types"} or
            config["comparison_protocol"].get("system") != "A1" or
            config["comparison_protocol"].get("seed") != seed or
            config["comparison_protocol"].get("confirmation_rows_used") != 0):
        raise ValueError(f"A1 seed {seed} training config differs from grouped plan")
    return {"seed": seed, "manifest_sha256": sha256(manifest_path),
            "checkpoint_sha256": files["checkpoint.pth"]["sha256"],
            "training_receipt_sha256": files["training_complete.json"]["sha256"],
            "file_count": len(files), "model_bytes": manifest["total_model_bytes"]}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    study = repo / STUDY
    plan = read_json(study / "plan.json")
    if (plan.get("stage") != "fresh_grouped_historical_parent_training_roster" or
            plan.get("confirmation_rows_used") != 0):
        raise ValueError("A30 does not have the frozen grouped parent plan")
    seeds = [int(value) for value in args.seeds.split(",")]
    if not seeds or len(seeds) != len(set(seeds)) or any(seed not in plan["seeds"] for seed in seeds):
        raise ValueError("Requested seeds are outside the grouped parent roster")
    for seed in seeds:
        result = verify_seed(repo, study, plan, seed)
        receipt_path = study / f"collection_a1_seed{seed}.json"
        if receipt_path.exists():
            old = read_json(receipt_path)
            if any(old.get(key) != value for key, value in result.items()):
                raise ValueError(f"Existing A30 collection receipt differs for A1 seed {seed}")
        else:
            receipt = {"status": "verified", "verified_at": datetime.now(timezone.utc).isoformat(),
                       "plan_sha256": sha256(study / "plan.json"), **result}
            temporary = receipt_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(receipt, sort_keys=True, indent=2,
                                            allow_nan=False) + "\n")
            temporary.replace(receipt_path)
        print(json.dumps({"status": "verified", **result}, sort_keys=True), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--seeds", default="42,43,44")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
