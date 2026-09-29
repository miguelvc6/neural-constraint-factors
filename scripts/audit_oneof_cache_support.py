#!/usr/bin/env python3
"""Audit encoded focus-replacement support in every cached oneOf row of a split."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def row_support(row: dict) -> dict:
    identity = row["identity"]
    if identity["constraint_type"] != "oneOf":
        raise ValueError("Requested row is not oneOf")
    candidates = row["candidates"].tolist()
    sources = list(row["candidate_sources"])
    outcomes = row["candidate_outcome"].tolist()
    pre = row["pre_outcome"].tolist()
    base = row["base_preserved"].tolist()
    primary = int(row["primary_factor_index"])
    if (not (len(candidates) == len(sources) == len(outcomes) == len(base))
            or not 0 <= primary < len(pre)
            or pre[primary] != 0):
        raise ValueError("Malformed oneOf candidate cache row")
    focus_deletions = [i for i, slots in enumerate(candidates)
                       if slots[:3] == [0, 0, 0] and all(slots[3:])
                       and outcomes[i][primary] == 1 and not base[i]]
    # A graph may contain several invalid oneOf statements. More than one
    # pure deletion can therefore fix the primary constraint. Match a paired
    # replacement to any observed fixing deletion instead of choosing one.
    focus_by_slots = {}
    for index in focus_deletions:
        focus_by_slots.setdefault(tuple(candidates[index][3:]), []).append(index)
    known_pre = [value != 2 for value in pre]
    secondary = [index for index, value in enumerate(pre) if value == 1 and index != primary]
    replacements = []
    for index, slots in enumerate(candidates):
        matching_deletions = focus_by_slots.get(tuple(slots[3:]), [])
        if (all(slots[:3]) and matching_deletions
                and slots[:2] == slots[3:5] and slots[2] != slots[5]
                and outcomes[index][primary] == 1 and not base[index]):
            lost = sum(old and new == 2 for old, new in zip(known_pre, outcomes[index]))
            regressions = sum(outcomes[index][position] == 0 for position in secondary)
            replacements.append({"index": index, "source": sources[index],
                                 "matching_focus_delete_indices": matching_deletions,
                                 "lost_checkable": lost, "secondary_regressions": regressions})
    raw_fix_indices = [i for i, values in enumerate(outcomes) if values[primary] == 1]
    base_preserving_fix_indices = [i for i in raw_fix_indices if base[i]]
    safe = [item for item in replacements if item["lost_checkable"] == 0]
    fully_safe = [item for item in safe if item["secondary_regressions"] == 0]
    return {
        "identity": identity, "candidate_count": len(candidates),
        "focus_delete_indices": focus_deletions,
        "focus_delete_sources": [sources[index] for index in focus_deletions],
        "raw_primary_fix_count": len(raw_fix_indices),
        "base_preserving_fix_count": len(base_preserving_fix_indices),
        "focus_replacements": replacements,
        "checkability_safe_replacement_indices": [item["index"] for item in safe],
        "fully_safe_replacement_indices": [item["index"] for item in fully_safe],
    }


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite oneOf support audit: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        probe = load_module("oneof_cache_audit_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        records = [row_support(row) for row in cache.rows(args.split)
                   if row["identity"]["constraint_type"] == "oneOf"]
        records.sort(key=lambda item: int(item["identity"]["split_row_index"]))
        keys = [str(item["identity"]["source_key"]) for item in records]
        if not records or len(set(keys)) != len(keys):
            raise ValueError("oneOf split is empty or has duplicate source identities")
        summary = {
            "stage": "complete_split_oneof_encoded_replacement_support_audit",
            "interpretation_limit": "Candidate support uses existing label-blind pools and symbolic labels. Matching encoded slots is a conservative replacement proxy, not factual correctness or fresh-test performance.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "split": args.split, "rows": len(records),
            "source_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
            "cache_provenance": cache.provenance,
            "candidate_count_range": [min(item["candidate_count"] for item in records),
                                      max(item["candidate_count"] for item in records)],
            "rows_with_raw_primary_fix": sum(item["raw_primary_fix_count"] > 0 for item in records),
            "rows_with_base_preserving_fix": sum(item["base_preserving_fix_count"] > 0 for item in records),
            "rows_with_focus_replacement": sum(bool(item["focus_replacements"]) for item in records),
            "rows_with_checkability_safe_replacement": sum(bool(item["checkability_safe_replacement_indices"]) for item in records),
            "rows_with_fully_safe_replacement": sum(bool(item["fully_safe_replacement_indices"]) for item in records),
            "rows_with_no_focus_deletion": sum(not item["focus_delete_indices"] for item in records),
            "rows_with_multiple_focus_deletions": sum(len(item["focus_delete_indices"]) > 1 for item in records),
            "focus_delete_source_counts": dict(Counter(
                source for item in records for source in item["focus_delete_sources"]
            )),
            "focus_replacement_source_counts": dict(Counter(
                candidate["source"] for item in records for candidate in item["focus_replacements"]
            )),
        }
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for item in records:
                stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                                 "summary_sha256": sha256(output / "summary.json"),
                                                 "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({key: summary[key] for key in (
            "split", "rows", "rows_with_raw_primary_fix", "rows_with_base_preserving_fix",
            "rows_with_focus_replacement", "rows_with_checkability_safe_replacement",
            "rows_with_fully_safe_replacement")}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    run(parser.parse_args())
