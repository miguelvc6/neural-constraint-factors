#!/usr/bin/env python3
"""Measure checkability and secondary outcomes of corrected training edits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


SLOTS = ("add_subject", "add_predicate", "add_object",
         "del_subject", "del_predicate", "del_object")
COLUMNS = ("constraint_type", "historical_base_preserved", "verified_fix",
           "primary_factor_index", "factor_checkable_pre", "factor_checkable_post_gold",
           "factor_satisfied_pre", "factor_satisfied_post_gold",
           *(f"historical_{slot}" for slot in SLOTS))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def shape(row: dict) -> str:
    add = [int(row[f"historical_{name}"] or 0) for name in SLOTS[:3]]
    delete = [int(row[f"historical_{name}"] or 0) for name in SLOTS[3:]]
    if not (all(add) or not any(add)) or not (all(delete) or not any(delete)):
        return "partial"
    if all(add) and all(delete):
        return "paired"
    if all(delete):
        return "delete_only"
    if all(add):
        return "add_only"
    return "noop"


def analyze(path: Path) -> dict:
    parquet = pq.ParquetFile(path)
    missing = set(COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing expected train columns: {sorted(missing)}")
    result = defaultdict(Counter)
    lost_distribution = defaultdict(Counter)
    total_rows = 0
    conflict_rows = 0
    for batch in parquet.iter_batches(batch_size=16384, columns=list(COLUMNS)):
        total_rows += batch.num_rows
        selected = batch.filter(pc.equal(batch.column("constraint_type"), "conflictWith"))
        for row in selected.to_pylist():
            conflict_rows += 1
            if not row["verified_fix"]:
                raise ValueError("Corrected conflictWith training row is not a verified fix")
            action = shape(row)
            if action not in {"paired", "delete_only"}:
                raise ValueError(f"Unexpected historical action shape: {action}")
            pre_checkable = row["factor_checkable_pre"]
            post_checkable = row["factor_checkable_post_gold"]
            pre_satisfied = row["factor_satisfied_pre"]
            post_satisfied = row["factor_satisfied_post_gold"]
            lengths = {len(values) for values in (pre_checkable, post_checkable,
                                                  pre_satisfied, post_satisfied)}
            primary = int(row["primary_factor_index"])
            if len(lengths) != 1 or not 0 <= primary < len(pre_checkable):
                raise ValueError("Factor vector length or primary index mismatch")
            lost = sum(bool(before) and not bool(after) for before, after in
                       zip(pre_checkable, post_checkable))
            regressions = sum(index != primary and bool(pre_checkable[index])
                              and bool(post_checkable[index]) and bool(pre_satisfied[index])
                              and not bool(post_satisfied[index])
                              for index in range(len(pre_checkable)))
            scopes = [action, "all"]
            if row["historical_base_preserved"]:
                scopes += [f"{action}_base_preserved", "all_base_preserved"]
            for scope in scopes:
                counters = result[scope]
                counters["rows"] += 1
                counters["zero_lost_checkable"] += int(lost == 0)
                counters["zero_secondary_regressions"] += int(regressions == 0)
                counters["both_zero"] += int(lost == 0 and regressions == 0)
                counters["lost_checkable_instances"] += lost
                counters["secondary_regression_instances"] += regressions
                lost_distribution[scope][str(min(lost, 10)) if lost < 10 else "10+"] += 1
    return {"source": str(path), "source_sha256": sha256(path),
            "total_train_rows": total_rows, "conflictwith_rows": conflict_rows,
            "outcomes": {scope: dict(counts) for scope, counts in result.items()},
            "lost_checkability_distribution": {scope: dict(counts)
                                               for scope, counts in lost_distribution.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "running",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        summary = {"stage": "corrected_train_conflictwith_historical_factor_outcomes",
                   "scope": "Training partition historical edits only; associations between edit type and outcome are descriptive, not causal.",
                   **analyze(args.train_parquet.resolve())}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "outcomes": summary["outcomes"]},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
