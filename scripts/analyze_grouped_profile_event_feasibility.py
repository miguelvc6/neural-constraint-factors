#!/usr/bin/env python3
"""Audit grouped-event action feasibility and joint-pilot selections."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    cache_root = Path(args.cache_directory).resolve()
    replay = Path(args.replay_directory).resolve()
    helper_path = Path(args.paired_analysis_helper).resolve()
    output = Path(args.output).resolve()
    if output.exists() or not output.is_relative_to(source):
        raise ValueError("Output must be a new path inside the repository")
    sys.path[:0] = [str(source / "src"), str(source / "scripts")]
    probe = load_module("grouped_event_feasibility_probe",
                        source / "scripts/train_factor_consequence_probe.py")
    paired = load_module("grouped_event_feasibility_paired", helper_path)
    cache = probe.Cache(train_directory=cache_root, val_directory=cache_root)
    provenance = paired.replay_receipt(replay)
    pairs = paired.pair_rows(replay)
    comparison = read_json(replay / "paired_subject_analysis_v2.json")
    if (provenance.get("cache_provenance") != cache.provenance or
            provenance.get("validation_scope") != "all" or
            comparison.get("status") != "complete" or
            comparison.get("replay_status_sha256") != sha256(replay / "status.json")):
        raise ValueError("Joint replay and cache provenance differ")
    audit_path = cache_root / "selection_support_audit.json"
    audit = read_json(audit_path)
    parquet = source / audit["selection_parquet"]
    if (audit.get("status") != "complete" or
            audit.get("cache_provenance") != cache.provenance or
            sha256(parquet) != audit["selection_parquet_sha256"] or
            len(pairs) != audit["rows"]):
        raise ValueError("Grouped selection audit/replay population differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                             "constraint_type", "grouped_partition_role",
                                             "subject"])
    columns = {name: table[name].to_pylist() for name in table.column_names}
    training_factors, training_unknown = [], []
    for row in cache.rows("train"):
        if row["identity"]["constraint_type"] != "conflictWith":
            continue
        training_factors.append(len(row["factor_ids"]))
        training_unknown.append(float((row["candidate_outcome"] == 2).float().mean()))
    if not training_factors:
        raise ValueError("No conflictWith training profile rows")
    counts = Counter()
    factors, unknown = [], []
    origins = {arm: Counter() for arm in ("a1", "b0")}
    outcomes = {arm: Counter() for arm in ("a1", "b0")}
    seen = set()
    subjects = set()
    for row in cache.rows("val"):
        identity = row["identity"]
        key = str(identity["source_key"])
        index = int(identity["split_row_index"])
        if (key in seen or key not in pairs or index < 0 or index >= table.num_rows or
                any(identity[name] != columns[name][index]
                    for name in ("source_key", "source_index", "constraint_type")) or
                pairs[key][0]["identity"] != identity or
                pairs[key][1]["identity"] != identity):
            raise ValueError(f"Grouped cache/replay/source row differs: {key}")
        seen.add(key)
        if columns["grouped_partition_role"][index] != "selection_event":
            continue
        if identity["constraint_type"] != "conflictWith":
            raise ValueError("Grouped event has another primary family")
        subject = str(columns["subject"][index])
        if subject == "None" or subject in subjects:
            raise ValueError("Grouped event subject identity is missing or repeated")
        subjects.add(subject)
        counts["rows"] += 1
        factors.append(len(row["factor_ids"]))
        unknown.append(float((row["candidate_outcome"] == 2).float().mean()))
        primary = int(row["primary_factor_index"])
        primary_safe = row["candidate_outcome"][:, primary] == 1
        preserved = row["base_preserved"].bool()
        counts["primary_safe_available"] += int(bool(primary_safe.any()))
        counts["safe_base_preserving_available"] += int(bool((primary_safe & preserved).any()))
        counts["primary_safe_candidates"] += int(primary_safe.sum())
        success = {}
        for arm_index, arm in enumerate(("a1", "b0")):
            selected = int(pairs[key][arm_index]["selection"]["0.0"]["candidate_index"])
            if selected < 0 or selected >= len(row["candidates"]):
                raise ValueError(f"Grouped event selection index differs: {key}")
            origins[arm][row["candidate_sources"][selected]] += 1
            outcome = int(row["candidate_outcome"][selected, primary])
            outcomes[arm][str(outcome)] += 1
            success[arm] = int(outcome == 1 and preserved[selected])
        counts[f"paired_eppf_a1_{success['a1']}_b0_{success['b0']}"] += 1
    if (seen != set(pairs) or counts["rows"] != audit["role_counts"]["selection_event"] or
            sum(counts[f"paired_eppf_a1_{a}_b0_{b}"] for a in (0, 1) for b in (0, 1)) !=
            counts["rows"]):
        raise ValueError("Grouped event support or paired roster differs")
    result = {"status": "complete", "stage": "grouped_joint_profile_event_feasibility",
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
              "source_sha256": sha256(Path(__file__).resolve()),
              "artifact_sha256": {"selection_audit": sha256(audit_path),
                                  "selection_parquet": sha256(parquet),
                                  "replay_status": sha256(replay / "status.json"),
                                  "replay_comparison": sha256(replay / "paired_subject_analysis_v2.json"),
                                  "paired_analysis_helper": sha256(helper_path)},
              "training_conflict_with": {"rows": len(training_factors),
                  "mean_factors": statistics.mean(training_factors),
                  "median_factors": statistics.median(training_factors),
                  "mean_unknown_fraction": statistics.mean(training_unknown)},
              "event": {"counts": dict(counts), "subjects": len(subjects),
                  "mean_factors": statistics.mean(factors),
                  "median_factors": statistics.median(factors),
                  "mean_unknown_fraction": statistics.mean(unknown),
                  "selected_candidate_source": {arm: dict(origins[arm])
                                                for arm in ("a1", "b0")},
                  "selected_primary_outcome": {arm: dict(outcomes[arm])
                                               for arm in ("a1", "b0")}},
              "interpretation_limit": "Single-seed grouped development profile. Similar factor-count and unknown-rate summaries do not establish train/event distributional equivalence; confirmation remains sealed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "event_rows": counts["rows"],
                      "safe_base_available": counts["safe_base_preserving_available"],
                      "paired": {f"{a}{b}": counts[f"paired_eppf_a1_{a}_b0_{b}"]
                                 for a in (0, 1) for b in (0, 1)}},
                     sort_keys=True), flush=True)


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("source_root", "cache_directory", "replay_directory",
                 "paired_analysis_helper", "output"):
        result.add_argument("--" + name.replace("_", "-"), required=True)
    return result.parse_args()


if __name__ == "__main__":
    run(parser())
