#!/usr/bin/env python3
"""Summarize historical conflictWith action shapes from the corrected train table."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


SLOTS = ("add_subject", "add_predicate", "add_object",
         "del_subject", "del_predicate", "del_object")
COLUMNS = ("constraint_type", "edit_kind", "same_subject_property_replacement",
           "subject", "predicate", "object", "other_subject", "other_predicate", "other_object",
           "target_expressible",
           "historical_base_preserved", "verified_fix", "core_eligible",
           "edit_applicable", "primary_pre_outcome", "primary_post_outcome",
           *(f"historical_{name}" for name in SLOTS))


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


def action_shape(row: dict) -> str:
    add = [int(row[f"historical_{name}"] or 0) for name in SLOTS[:3]]
    delete = [int(row[f"historical_{name}"] or 0) for name in SLOTS[3:]]
    if any(add) and not all(add) or any(delete) and not all(delete):
        return "partial"
    if all(add) and all(delete):
        return "paired"
    if all(add):
        return "add_only"
    if all(delete):
        return "delete_only"
    return "noop"


def analyze(parquet: Path) -> dict:
    file = pq.ParquetFile(parquet)
    missing = set(COLUMNS) - set(file.schema.names)
    if missing:
        raise ValueError(f"Missing expected train columns: {sorted(missing)}")
    total = 0
    cases = Counter()
    shapes = Counter()
    by_shape = defaultdict(Counter)
    edits = Counter()
    paired_relations = Counter()
    outcomes = Counter()
    for batch in file.iter_batches(batch_size=65536, columns=list(COLUMNS)):
        rows = batch.to_pylist()
        total += len(rows)
        for row in rows:
            if row["constraint_type"] != "conflictWith":
                continue
            cases["all"] += 1
            shape = action_shape(row)
            shapes[shape] += 1
            for key in ("target_expressible", "historical_base_preserved",
                        "verified_fix", "core_eligible", "edit_applicable"):
                if row[key] is True:
                    cases[key] += 1
                    by_shape[shape][key] += 1
            edit = str(row["edit_kind"])
            edits[edit] += 1
            by_shape[shape][f"edit_kind:{edit}"] += 1
            if shape == "paired":
                add = [int(row[f"historical_{name}"] or 0) for name in SLOTS[:3]]
                delete = [int(row[f"historical_{name}"] or 0) for name in SLOTS[3:]]
                for key, match in (
                    ("same_subject", add[0] == delete[0]),
                    ("same_predicate", add[1] == delete[1]),
                    ("same_subject_predicate", add[:2] == delete[:2]),
                    ("recorded_same_subject_property_replacement",
                     row["same_subject_property_replacement"] is True),
                    ("add_on_focus_subject", add[0] == int(row["subject"])),
                    ("add_on_focus_predicate", add[1] == int(row["predicate"])),
                    ("delete_focus_statement", delete == [int(row[name]) for name in
                                                   ("subject", "predicate", "object")]),
                    ("delete_other_statement", delete == [int(row[name]) for name in
                                                   ("other_subject", "other_predicate", "other_object")]),
                ):
                    if match:
                        paired_relations[key] += 1
            outcomes[f"{row['primary_pre_outcome']}->{row['primary_post_outcome']}"] += 1
    return {"source": str(parquet), "source_sha256": sha256(parquet),
            "total_train_rows": total, "conflictwith_rows": cases["all"],
            "action_shapes": dict(shapes), "flags": dict(cases),
            "by_action_shape": {shape: dict(counts) for shape, counts in by_shape.items()},
            "edit_kinds": dict(edits), "paired_relations": dict(paired_relations),
            "primary_transitions": dict(outcomes)}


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
        summary = {"stage": "corrected_train_conflictwith_historical_action_shape",
                   "scope": "Training partition only; no validation labels or candidate outcomes used.",
                   **analyze(args.train_parquet.resolve())}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "summary": summary}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
