#!/usr/bin/env python3
"""Audit candidate support by frozen grouped selection role on completed caches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
import torch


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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def profile_row(row: dict) -> dict:
    actions = row["candidates"]
    edits = row["candidate_edit"]
    outcomes = row["candidate_outcome"]
    if (actions.ndim != 2 or actions.shape[1] != 6 or edits.shape[0] != len(actions)
            or outcomes.ndim != 2 or outcomes.shape[0] != len(actions)
            or outcomes.shape[1] != len(row["factor_ids"])):
        raise ValueError("Grouped candidate/action/factor dimensions differ")
    if not torch.isin(outcomes, torch.tensor([0, 1, 2])).all():
        raise ValueError("Grouped candidate outcome is outside three-valued semantics")
    primary = int(row["primary_factor_index"])
    if primary < 0 or primary >= outcomes.shape[1]:
        raise ValueError("Grouped primary factor index is invalid")
    if torch.unique(actions, dim=0).shape[0] != len(actions):
        raise ValueError("Grouped candidate pool contains duplicate ordered actions")
    primary_outcomes = outcomes[:, primary]
    known = ((outcomes == 0).any(dim=0) & (outcomes == 1).any(dim=0))
    checkability = ((outcomes == 2).any(dim=0) &
                    ((outcomes == 0) | (outcomes == 1)).any(dim=0))
    return {
        "candidate_count": len(actions),
        "unique_edit_features": int(torch.unique(edits, dim=0).shape[0]),
        "known_contrast_factors": int(known.sum()),
        "checkability_contrast_factors": int(checkability.sum()),
        "primary_safe_available": bool((primary_outcomes == 1).any()),
        "primary_unsafe_available": bool((primary_outcomes == 0).any()),
        "primary_unknown_available": bool((primary_outcomes == 2).any()),
        "any_base_preserving": bool(row["base_preserved"].any()),
    }


def run(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    train = Path(args.train_cache_directory).resolve()
    val = Path(args.val_cache_directory).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sys.path[:0] = [str(source / "src"), str(source / "scripts")]
    probe = load_module("grouped_profile_audit_probe",
                        source / "scripts/train_factor_consequence_probe.py")
    cache = probe.Cache(train_directory=train, val_directory=val)
    val_summary_path = val / "val/summary.json"
    summary = read_json(val_summary_path)
    if summary.get("status") != "complete":
        raise ValueError("Grouped selection cache is incomplete")
    root_manifest = read_json(val / "manifest.json")
    from modules.data_encoders import dataset_variant_name
    variant = dataset_variant_name(root_manifest["dataset_variant"],
                                   root_manifest["min_occurrence"])
    parquet = source / "data/interim" / variant / "df_val.parquet"
    val_manifest = read_json(val / "val/manifest.json")
    digest = sha256(parquet)
    for model in ("a1", "b0"):
        sample = val_manifest["samples"][model]
        if (sample["source_parquet"] != str(parquet.relative_to(source)) or
                sample["parquet_sha256"] != digest):
            raise ValueError(f"Grouped {model} cache/source Parquet differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "constraint_type", "grouped_partition_role"])
    fields = {name: table[name].to_pylist() for name in table.column_names}
    if table.num_rows != val_manifest["samples"]["a1"]["population_rows"]:
        raise ValueError("Grouped source/cache selection population differs")
    groups = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    total = 0
    for row in cache.rows("val"):
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if index < 0 or index >= table.num_rows:
            raise ValueError("Grouped cache row index outside source Parquet")
        for name in ("source_key", "source_index", "constraint_type"):
            if fields[name][index] != identity[name]:
                raise ValueError(f"Grouped cache/source identity differs: {name}:{index}")
        key = str(identity["source_key"])
        if key in seen:
            raise ValueError(f"Duplicate grouped cache source key: {key}")
        seen.add(key)
        role = fields["grouped_partition_role"][index]
        if role not in ("selection_event", "selection_ordinary"):
            raise ValueError(f"Forbidden grouped cache role: {role}")
        family = str(identity["constraint_type"])
        if role == "selection_event" and family != "conflictWith":
            raise ValueError("Held-out interaction has another primary family")
        evidence = profile_row(row)
        for level in ("all", role):
            counts = groups[level][family]
            counts["rows"] += 1
            counts["candidates"] += evidence["candidate_count"]
            counts["unique_edit_features"] += evidence["unique_edit_features"]
            counts["known_contrast_factors"] += evidence["known_contrast_factors"]
            counts["checkability_contrast_factors"] += evidence["checkability_contrast_factors"]
            for name in ("primary_safe_available", "primary_unsafe_available",
                         "primary_unknown_available", "any_base_preserving"):
                counts[name] += int(evidence[name])
            counts["rows_with_known_contrast"] += int(evidence["known_contrast_factors"] > 0)
            counts["rows_with_checkability_contrast"] += int(
                evidence["checkability_contrast_factors"] > 0)
            counts["rows_with_primary_safe_unsafe_contrast"] += int(
                evidence["primary_safe_available"] and evidence["primary_unsafe_available"])
            counts["rows_with_collapsed_edit_features"] += int(
                evidence["unique_edit_features"] < evidence["candidate_count"])
        total += 1
    if total != summary["rows"]:
        raise ValueError("Grouped audit/cache summary row counts differ")
    role_counts = {role: sum(v["rows"] for v in families.values())
                   for role, families in groups.items()}
    result = {
        "status": "complete", "stage": "grouped_selection_candidate_support_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve()),
        "cache_provenance": cache.provenance,
        "val_summary_sha256": sha256(val_summary_path),
        "selection_parquet": str(parquet.relative_to(source)),
        "selection_parquet_sha256": digest,
        "rows": total, "role_counts": role_counts,
        "by_role_and_primary_family": {
            role: {family: dict(counts) for family, counts in sorted(families.items())}
            for role, families in sorted(groups.items())},
        "interpretation_limit": "Selection-only support counts; candidates and factor instances within a graph are correlated. No confirmation rows were read.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": total,
                      "role_counts": role_counts}, sort_keys=True), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source-root", required=True)
    result.add_argument("--train-cache-directory", required=True)
    result.add_argument("--val-cache-directory", required=True)
    result.add_argument("--output", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
