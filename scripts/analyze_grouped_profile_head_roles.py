#!/usr/bin/env python3
"""Stratify the receipt-bound grouped frozen-head pilot by selection role.

This is a development diagnostic, not a checkpoint-selection criterion. It
reads only the declared validation cache and its saved head predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq


ARMS = ("a1", "b0")
ROLES = ("selection_event", "selection_ordinary")
SCOPES = ("all", *ROLES)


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
        raise RuntimeError(f"Cannot load helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checked_head_rows(pilot: Path, pilot_status: dict, arm: str,
                      cache_provenance: dict) -> tuple[dict, dict]:
    directory = pilot / f"head_{arm}"
    completed = pilot_status["completed"][f"head_{arm}"]
    for name in ("summary.json", "validation_rows.jsonl"):
        if sha256(directory / name) != completed["artifacts"][name]:
            raise ValueError(f"Grouped {arm} pilot artifact differs: {name}")
    config = read_json(directory / "config.json")
    summary = read_json(directory / "summary.json")
    if (config.get("model") != arm or
            config.get("cache_provenance") != cache_provenance or
            summary.get("status") != "complete" or
            summary.get("metrics", {}).get("learned", {}).get("rows") is None):
        raise ValueError(f"Grouped {arm} head/config/cache differs")
    rows = {}
    with (directory / "validation_rows.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("method") != "learned":
                continue
            key = str(record["identity"]["source_key"])
            if key in rows:
                raise ValueError(f"Duplicate learned {arm} source key: {key}")
            rows[key] = record
    if len(rows) != summary["metrics"]["learned"]["rows"]:
        raise ValueError(f"Grouped {arm} learned row count differs")
    return rows, {"config_sha256": sha256(directory / "config.json"),
                  "summary_sha256": sha256(directory / "summary.json"),
                  "validation_rows_sha256": sha256(directory / "validation_rows.jsonl"),
                  "actual_parameters": config["actual_parameters"],
                  "global_macro_family_nll":
                      summary["metrics"]["learned"]["classification"]["macro_family"]["nll"]}


def checked_population(source: Path, cache_root: Path, audit: dict,
                       pairs: dict) -> dict:
    val_manifest = read_json(cache_root / "val/manifest.json")
    parquet = source / audit["selection_parquet"]
    if (sha256(parquet) != audit["selection_parquet_sha256"] or
            any(val_manifest["samples"][arm]["source_parquet"] !=
                audit["selection_parquet"] or
                val_manifest["samples"][arm]["parquet_sha256"] !=
                audit["selection_parquet_sha256"] for arm in ARMS)):
        raise ValueError("Selection Parquet does not match cache and role audit")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                             "constraint_type", "grouped_partition_role",
                                             "subject"])
    columns = {name: table[name].to_pylist() for name in table.column_names}
    meta = {}
    for key, (a1, b0) in pairs.items():
        identity = a1["identity"]
        index = int(identity["split_row_index"])
        if (identity != b0["identity"] or index < 0 or
                index >= table.num_rows or
                any(identity[name] != columns[name][index]
                    for name in ("source_key", "source_index", "constraint_type"))):
            raise ValueError(f"Grouped head/source row identity differs: {key}")
        role = columns["grouped_partition_role"][index]
        subject = columns["subject"][index]
        if (role not in ROLES or subject is None or
                (role == "selection_event" and
                 identity["constraint_type"] != "conflictWith")):
            raise ValueError(f"Invalid grouped role or subject: {key}")
        meta[key] = {"role": role, "subject": str(subject),
                     "family": str(identity["constraint_type"]), "index": index}
    counts = Counter(item["role"] for item in meta.values())
    if (dict(counts) != {role: audit["role_counts"][role] for role in ROLES} or
            len(meta) != audit["rows"]):
        raise ValueError("Grouped head/role audit population differs")
    return meta


def selected_candidate_diagnostic(cache, pairs: dict, meta: dict) -> dict:
    counters = {scope: {arm: {"candidate_source": Counter(),
                              "primary_outcome": Counter(),
                              "selected_base_preserved": Counter(),
                              "safe_candidate_available": 0,
                              "selected_candidate_zero": 0,
                              "rows": 0} for arm in ARMS} for scope in SCOPES}
    seen = set()
    for row in cache.rows("val"):
        key = str(row["identity"]["source_key"])
        if key not in pairs or key in seen:
            raise ValueError(f"Cache row/pilot predictions differ: {key}")
        seen.add(key)
        if row["identity"] != pairs[key][0]["identity"]:
            raise ValueError(f"Cache/pilot row identity differs: {key}")
        primary = int(row["primary_factor_index"])
        available = bool((row["candidate_outcome"][:, primary] == 1).any())
        for arm_index, arm in enumerate(ARMS):
            selected = int(pairs[key][arm_index]["selection"]["0.0"]["candidate_index"])
            if selected < 0 or selected >= len(row["candidates"]):
                raise ValueError(f"Selected candidate outside cache: {key}")
            for scope in ("all", meta[key]["role"]):
                item = counters[scope][arm]
                item["candidate_source"][row["candidate_sources"][selected]] += 1
                item["primary_outcome"][str(int(row["candidate_outcome"][selected, primary]))] += 1
                item["selected_base_preserved"][str(bool(row["base_preserved"][selected]))] += 1
                item["safe_candidate_available"] += int(available)
                item["selected_candidate_zero"] += int(selected == 0)
                item["rows"] += 1
    if seen != set(pairs):
        raise ValueError("Pilot predictions are missing cache rows")
    return {scope: {arm: {key: dict(value) if isinstance(value, Counter) else value
                          for key, value in counters[scope][arm].items()}
                    for arm in ARMS} for scope in SCOPES}


def run(args: argparse.Namespace) -> None:
    source = Path(args.repository_root).resolve()
    cache_root = Path(args.cache_directory).resolve()
    pilot = Path(args.pilot_directory).resolve()
    audit_path = Path(args.audit_path).resolve()
    helper_path = Path(args.paired_analysis_helper).resolve()
    output = Path(args.output).resolve()
    if output.exists() or not output.is_relative_to(source):
        raise ValueError("Output must be a new path inside the repository")
    sys.path[:0] = [str(source / "src"), str(source / "scripts")]
    probe = load_module("grouped_head_role_probe", source / "scripts/train_factor_consequence_probe.py")
    helper = load_module("grouped_head_role_pairing", helper_path)
    cache = probe.Cache(train_directory=cache_root, val_directory=cache_root)
    pilot_status = read_json(pilot / "status.json")
    audit_status = read_json(audit_path)
    support_path = cache_root / "selection_support_audit.json"
    audit = read_json(support_path)
    if (pilot_status.get("status") == "failed" or
            audit_status.get("status") != "complete" or
            sha256(support_path) != audit_status.get("audit_sha256") or
            audit.get("status") != "complete" or
            audit.get("cache_provenance") != cache.provenance or
            audit.get("rows") != 921 or
            any(f"head_{arm}" not in pilot_status.get("completed", {}) for arm in ARMS)):
        raise ValueError("Incomplete grouped head/profile audit evidence")
    arms, heads = {}, {}
    for arm in ARMS:
        arms[arm], heads[arm] = checked_head_rows(
            pilot, pilot_status, arm, cache.provenance)
    if set(arms["a1"]) != set(arms["b0"]):
        raise ValueError("Grouped head source-key rosters differ")
    pairs = {key: (arms["a1"][key], arms["b0"][key])
             for key in sorted(arms["a1"])}
    meta = checked_population(source, cache_root, audit, pairs)
    analyses = {scope: helper.analyze_scope(
        pairs, meta, role=None if scope == "all" else scope,
        draws=args.draws, seed=args.seed + index)
        for index, scope in enumerate(SCOPES)}
    candidate_diagnostic = selected_candidate_diagnostic(cache, pairs, meta)
    result = {"status": "complete", "stage": "grouped_frozen_head_role_diagnostic",
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "source_sha256": sha256(Path(__file__).resolve()),
              "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
              "artifact_sha256": {"pilot_status": sha256(pilot / "status.json"),
                                  "support_audit": sha256(support_path),
                                  "paired_analysis_helper": sha256(helper_path)},
              "head_artifacts": heads,
              "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                            "draws": args.draws, "seed": args.seed},
              "analyses": analyses,
              "selected_candidate_diagnostic": candidate_diagnostic,
              "interpretation_limit": "Frozen-head, single-seed development profile. Candidate pool includes pressure-on A1 proposals; no sealed confirmation rows were used."}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": len(pairs),
                      "event_rows": analyses["selection_event"]["rows"],
                      "event_subjects": analyses["selection_event"]["subject_groups"]},
                     sort_keys=True), flush=True)


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("repository_root", "cache_directory", "pilot_directory",
                 "audit_path", "paired_analysis_helper", "output"):
        result.add_argument("--" + name.replace("_", "-"), required=True)
    result.add_argument("--draws", type=int, default=2000)
    result.add_argument("--seed", type=int, default=91427)
    args = result.parse_args()
    if args.draws < 1:
        result.error("Bootstrap draws must be positive")
    return args


if __name__ == "__main__":
    run(parser())
