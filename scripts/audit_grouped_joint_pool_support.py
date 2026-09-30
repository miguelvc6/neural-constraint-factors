#!/usr/bin/env python3
"""Audit fixed-pool support for checkability losses in a completed joint replay.

This is a read-only development diagnostic. It reuses the receipt-checked
candidate arithmetic from the head-stage support audit, without changing the
frozen training or evaluation campaign.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


RUNTIME = Path(".runtime/factor-consequence-20260928")
SUPPORT_HELPER = RUNTIME / "audit_grouped_head_pool_support_v1.py"
SUPPORT_HELPER_SHA256 = "f857f1b39cf94eba674efb3a0fad0d8cc4f0d34397d1821a5c969ff99a26f1a4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def load_support(path: Path):
    if sha256(path) != SUPPORT_HELPER_SHA256:
        raise ValueError("Fixed-pool support helper differs from audited version")
    spec = importlib.util.spec_from_file_location("grouped_joint_support_helper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load support helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def selected_rows(replay: Path, model: str, source: dict, population: int,
                  status: dict) -> dict[int, dict]:
    name = f"{model}_rows.jsonl"
    path = replay / name
    if sha256(path) != status[f"{name}_sha256"]:
        raise ValueError(f"Joint replay row receipt changed: {name}")
    selected = {}
    for line in path.open():
        row = json.loads(line)
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if identity["split"] != "val" or not 0 <= index < population or index in selected:
            raise ValueError(f"Invalid or duplicate joint row: {name}/{index}")
        for field in ("source_key", "source_index", "constraint_type"):
            if identity[field] != source[field][index]:
                raise ValueError(f"Joint/source identity differs: {name}/{index}/{field}")
        selected[index] = row["selection"]["0.0"]
    if len(selected) != population:
        raise ValueError(f"Incomplete joint replay rows: {name}")
    return selected


def audit(repository: Path, study: Path, seed: int) -> dict:
    import pyarrow.parquet as pq

    support_path = repository / SUPPORT_HELPER
    support = load_support(support_path)
    seed_root = study / f"seed{seed}"
    cache_root = seed_root / "cache_val"
    replay = seed_root / "replay_all"
    manifest_path = cache_root / "val" / "manifest.json"
    manifest = read_json(manifest_path)
    a1_sample, b0_sample = (manifest["samples"][name] for name in ("a1", "b0"))
    for field in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
        if a1_sample[field] != b0_sample[field]:
            raise ValueError(f"A1/B0 cache source differs: {field}")
    parquet = repository / a1_sample["source_parquet"]
    if sha256(parquet) != a1_sample["parquet_sha256"]:
        raise ValueError("Selection Parquet differs from cache manifest")
    fields = ("source_key", "source_index", "constraint_type", "grouped_partition_role")
    table = pq.read_table(parquet, columns=list(fields))
    population = table.num_rows
    if population != a1_sample["sample_rows"] or population != a1_sample["population_rows"]:
        raise ValueError("Selection population differs from cache manifest")
    source = {field: table[field].to_pylist() for field in fields}

    status_path = replay / "status.json"
    provenance_path = replay / "provenance.json"
    status = read_json(status_path)
    provenance = read_json(provenance_path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository,
                                     text=True).strip()
    if (status.get("status") != "complete" or
            sha256(provenance_path) != status["provenance.json_sha256"] or
            provenance.get("stage") != "grouped_common_device_joint_replay" or
            provenance.get("validation_scope") != "all" or
            provenance.get("source_commit") != commit or
            provenance.get("rows_per_model") != population or
            provenance["artifact_roots"]["val_cache"] != str(cache_root.resolve()) or
            provenance["cache_provenance"]["val_manifest_sha256"] != sha256(manifest_path) or
            provenance["grouped_role_receipt"]["parquet_sha256"] != sha256(parquet)):
        raise ValueError("Joint replay provenance is incomplete or differs")
    selected = {model: selected_rows(replay, model, source, population, status)
                for model in ("a1", "b0")}

    probe, probe_sha256 = support.load_probe(repository)
    cache = probe.Cache(val_directory=cache_root, validation_only=True)
    cohorts = defaultdict(Counter)
    seen = set()
    event_indices = []
    for row in cache.rows("val"):
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if not 0 <= index < population or index in seen:
            raise ValueError("Duplicate or invalid fixed-pool cache row")
        for field in ("source_key", "source_index", "constraint_type"):
            if identity[field] != source[field][index]:
                raise ValueError(f"Cache/source identity differs: {index}/{field}")
        seen.add(index)
        if source["grouped_partition_role"][index] != "selection_event":
            continue
        if identity["constraint_type"] != "conflictWith":
            raise ValueError("Event row has unexpected primary family")
        event_indices.append(index)
        evidence = support.row_evidence(row, selected["a1"][index],
                                        selected["b0"][index], probe)
        support.add(cohorts["event_all"], evidence)
        a1, b0 = evidence["a1"], evidence["b0"]
        if a1["lost"]:
            support.add(cohorts["event_a1_loss"], evidence)
            if not b0["lost"]:
                support.add(cohorts["event_a1_only_loss"], evidence)
                if a1["eppf"]:
                    support.add(cohorts["event_a1_only_eppf_loss"], evidence)
        if b0["lost"]:
            support.add(cohorts["event_b0_loss"], evidence)
        if len(seen) % 1000 == 0:
            print(json.dumps({"checked_rows": len(seen),
                              "event_rows": cohorts["event_all"]["rows"]}), flush=True)
    if len(seen) != population or len(event_indices) != 7510:
        raise ValueError("Fixed-pool audit did not cover full grouped selection set")
    return {
        "status": "complete", "stage": "grouped_joint_event_fixed_pool_support_diagnostic",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "support_helper_sha256": sha256(support_path), "frozen_probe_sha256": probe_sha256,
        "seed": seed, "selection_parquet_sha256": sha256(parquet),
        "cache_manifest_sha256": sha256(manifest_path),
        "replay_status_sha256": sha256(status_path),
        "replay_provenance_sha256": sha256(provenance_path),
        "replay_rows_sha256": {model: status[f"{model}_rows.jsonl_sha256"]
                               for model in ("a1", "b0")},
        "b0_proposal_prior_weight": 0.0,
        "cohorts": {name: dict(counts) for name, counts in cohorts.items()},
        "event_row_indices_sha256": hashlib.sha256(json.dumps(
            sorted(event_indices), separators=(",", ":")).encode()).hexdigest(),
        "interpretation_limit": "One-seed development joint-replay and finite-pool diagnostic; does not establish a factor-pathway causal effect or sealed confirmation result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", default=str(RUNTIME / "grouped_full_consequence_v1"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repository = Path(args.repository_root).resolve()
    study = (repository / args.study_root).resolve()
    output = Path(args.output).resolve()
    if output.exists() or not output.is_relative_to(repository) or not study.is_relative_to(repository):
        raise ValueError("Output must be new and all paths must remain in the repository")
    result = audit(repository, study, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "seed": args.seed,
                      "cohorts": result["cohorts"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
