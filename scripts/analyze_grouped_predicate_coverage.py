#!/usr/bin/env python3
"""Audit focus-predicate feature coverage in grouped development cohorts.

The pilot-choice stratification is exploratory; it does not select a model,
change the frozen campaign, or read the sealed confirmation cohort.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq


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


def count_rows(table, encoder) -> dict:
    columns = {name: table[name].to_pylist() for name in table.column_names}
    unknown = encoder.unknown_feature_id
    feature_unknown = {name: {int(term): encoder.feature_id(int(term)) == unknown
                              for term in set(columns[name])}
                       for name in ("subject", "predicate", "object")}
    result = defaultdict(Counter)
    for index, family in enumerate(columns["constraint_type"]):
        if family != "conflictWith":
            continue
        role = str(columns["grouped_partition_role"][index])
        counts = result[role]
        counts["rows"] += 1
        for name in feature_unknown:
            counts[name + "_unknown"] += int(feature_unknown[name][int(columns[name][index])])
    return {role: dict(counts) for role, counts in result.items()}


def pilot_event_strata(table, pairs, encoder) -> dict:
    columns = {name: table[name].to_pylist() for name in table.column_names}
    result = defaultdict(Counter)
    seen = set()
    for source_key, (a1, b0) in pairs.items():
        identity = a1["identity"]
        index = int(identity["split_row_index"])
        if (index < 0 or index >= table.num_rows or
                columns["source_key"][index] != source_key or
                columns["source_index"][index] != identity["source_index"] or
                columns["constraint_type"][index] != identity["constraint_type"] or
                b0["identity"] != identity):
            raise ValueError(f"Pilot replay/source identity differs: {source_key}")
        seen.add(source_key)
        if columns["grouped_partition_role"][index] != "selection_event":
            continue
        if identity["constraint_type"] != "conflictWith":
            raise ValueError("Grouped event has another primary family")
        predicate = int(columns["predicate"][index])
        group = "predicate_unknown" if encoder.feature_id(predicate) == encoder.unknown_feature_id else "predicate_known"
        counts = result[group]
        counts["rows"] += 1
        for arm, row in (("a1", a1), ("b0", b0)):
            choice = row["selection"]["0.0"]
            counts[arm + "_eppf"] += int(choice["eppf"])
            counts[arm + "_regret_sum"] += float(choice["regret"])
            counts[arm + "_lost_checkable"] += int(choice["lost_checkable"])
            counts[arm + "_pre_checkable"] += int(choice["pre_checkable"])
            contrast = row["known_contrast_accuracy"]
            if contrast is not None:
                counts[arm + "_contrast_sum"] += float(contrast)
                counts[arm + "_contrast_rows"] += 1
    if seen != set(pairs):
        raise ValueError("Pilot source roster differs")
    return {group: {**counts,
                    "a1_mean_regret": counts["a1_regret_sum"] / counts["rows"],
                    "b0_mean_regret": counts["b0_regret_sum"] / counts["rows"],
                    "a1_mean_contrast": counts["a1_contrast_sum"] / counts["a1_contrast_rows"]
                        if counts["a1_contrast_rows"] else None,
                    "b0_mean_contrast": counts["b0_contrast_sum"] / counts["b0_contrast_rows"]
                        if counts["b0_contrast_rows"] else None}
            for group, counts in result.items()}


def run(args: argparse.Namespace) -> None:
    root = Path(args.repository_root).resolve()
    dataset = Path(args.dataset_directory).resolve()
    profile = Path(args.profile_cache_directory).resolve()
    replay = Path(args.replay_directory).resolve()
    helper = Path(args.comparison_helper).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or not all(path.is_relative_to(root)
                                   for path in (dataset, profile, replay, helper, output))):
        raise ValueError("Inputs/output must be inside the repository and output must be new")
    if helper.name != "compare_grouped_joint_replay.py":
        raise ValueError("Expected the grouped paired-replay helper")
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(helper.parent))
    from modules.identity_encoding import IdentityEncoder
    from compare_grouped_joint_replay import pair_rows, replay_receipt

    encoder_path = dataset / "globalintencoder.txt"
    encoder = IdentityEncoder.load(encoder_path)
    train_path, val_path = (dataset / f"df_{split}.parquet" for split in ("train", "val"))
    columns = ["source_key", "source_index", "constraint_type",
               "grouped_partition_role", "subject", "predicate", "object"]
    train = pq.read_table(train_path, columns=columns)
    val = pq.read_table(val_path, columns=columns)
    selection = read_json(profile / "selection_support_audit.json")
    provenance = replay_receipt(replay)
    pairs = pair_rows(replay)
    if (selection.get("status") != "complete" or
            selection.get("selection_parquet") != str(val_path.relative_to(root)) or
            selection.get("selection_parquet_sha256") != sha256(val_path) or
            selection.get("rows") != len(pairs) or
            provenance.get("cache_provenance") != selection.get("cache_provenance")):
        raise ValueError("Pilot cache, replay and grouped selection roster differ")
    train_counts = count_rows(train, encoder)
    val_counts = count_rows(val, encoder)
    strata = pilot_event_strata(val, pairs, encoder)
    if (sum(x["rows"] for x in strata.values()) !=
            selection["role_counts"]["selection_event"]):
        raise ValueError("Pilot event strata do not cover the selection event rows")
    result = {"status": "complete", "stage": "grouped_predicate_feature_coverage",
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
              "source_sha256": sha256(Path(__file__).resolve()),
              "artifact_sha256": {"encoder": sha256(encoder_path),
                                  "train_parquet": sha256(train_path),
                                  "val_parquet": sha256(val_path),
                                  "selection_audit": sha256(profile / "selection_support_audit.json"),
                                  "replay_status": sha256(replay / "status.json"),
                                  "comparison_helper": sha256(helper)},
              "unknown_feature_id": encoder.unknown_feature_id,
              "primary_conflict_with_train": train_counts,
              "primary_conflict_with_selection": val_counts,
              "pilot_event_by_predicate_feature": strata,
              "interpretation_limit": "Feature coverage is descriptive. The 95-row paired pilot stratification was examined after model results and cannot explain causality or establish a grouped-event architecture claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "pilot_event": strata},
                     sort_keys=True), flush=True)


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("repository_root", "dataset_directory", "profile_cache_directory",
                 "replay_directory", "comparison_helper", "output"):
        result.add_argument("--" + name.replace("_", "-"), required=True)
    return result.parse_args()


if __name__ == "__main__":
    run(parser())
