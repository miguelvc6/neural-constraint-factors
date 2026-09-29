#!/usr/bin/env python3
"""Audit a training-origin subject-group holdout without reading outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

EXPECTED_DEVELOPMENT_SOURCE_KEYS = "525cc4de8719b8e97bbe74b27928c31e4da0a1520ff1d52d91efefa165064ddb"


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


def summarize_membership(subjects, event, inspected, families, primary_family: str) -> dict:
    if not (len(subjects) == len(event) == len(inspected) == len(families)):
        raise ValueError("Row-aligned membership vectors have different lengths")
    groups: dict[int, list[int | bool]] = {}
    for subject, is_event, is_inspected in zip(subjects, event, inspected):
        state = groups.setdefault(int(subject), [0, False, False])
        state[0] += 1
        state[1] |= bool(is_event)
        state[2] |= bool(is_inspected)
    count = Counter()
    ordinary_family = Counter()
    clean_ordinary_family = Counter()
    for subject, is_event, family in zip(subjects, event, families):
        rows, group_event, group_inspected = groups[int(subject)]
        if group_event:
            count["event_group_closure_rows"] += 1
            if not group_inspected:
                count["clean_event_group_closure_rows"] += 1
            if is_event:
                count["event_rows"] += 1
                if family == primary_family:
                    count["primary_direction_event_rows"] += 1
                if not group_inspected:
                    count["clean_event_rows"] += 1
                    if family == primary_family:
                        count["clean_primary_direction_event_rows"] += 1
        else:
            count["ordinary_rows"] += 1
            ordinary_family[str(family)] += 1
            if not group_inspected:
                count["clean_ordinary_rows"] += 1
                clean_ordinary_family[str(family)] += 1
    count["all_subject_groups"] = len(groups)
    count["event_subject_groups"] = sum(bool(state[1]) for state in groups.values())
    count["clean_event_subject_groups"] = sum(bool(state[1]) and not state[2] for state in groups.values())
    count["ordinary_subject_groups"] = sum(not state[1] for state in groups.values())
    count["clean_ordinary_subject_groups"] = sum(not state[1] and not state[2] for state in groups.values())
    count["largest_event_subject_group_rows"] = max(
        (int(state[0]) for state in groups.values() if state[1]), default=0
    )
    return {"counts": dict(count), "ordinary_rows_by_primary_family": dict(ordinary_family),
            "clean_ordinary_rows_by_primary_family": dict(clean_ordinary_family)}


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        index = study / "training_scope_index_v1"
        status = json.loads((index / "status.json").read_text())
        summary_path = index / "summary.json"
        if status.get("status") != "complete" or status.get("summary_sha256") != sha256(summary_path):
            raise ValueError("Structural index completion receipt differs")
        summary = json.loads(summary_path.read_text())
        if args.pair not in summary["pair_order"]:
            raise ValueError(f"Pair absent from structural index: {args.pair}")
        bitmap = index / "focus_scope_pair_bits.npy"
        if sha256(bitmap) != summary["bitmaps"][bitmap.name]["sha256"]:
            raise ValueError("Focus-scope bitmap checksum differs")
        masks = np.load(bitmap, mmap_mode="r", allow_pickle=False)
        if masks.dtype != np.uint64 or masks.shape != (summary["rows"],):
            raise ValueError("Focus-scope bitmap dimensions differ")
        parquet = repository / "data/interim" / args.dataset_variant / "df_train.parquet"
        if sha256(parquet) != summary["train_parquet_sha256"]:
            raise ValueError("Training Parquet differs from structural index")
        table = pq.read_table(parquet, columns=["source_key", "constraint_type", "subject"])
        if table.num_rows != summary["rows"]:
            raise ValueError("Training row count differs from structural index")
        columns = table.to_pydict()
        families = np.asarray(columns["constraint_type"], dtype=object)
        if args.primary_family not in set(families):
            raise ValueError(f"Primary family absent: {args.primary_family}")
        subjects = columns["subject"]
        source_keys = columns["source_key"]
        rng = np.random.default_rng(91427)
        development = set()
        for family in sorted(set(families)):
            eligible = np.flatnonzero(families == family)
            development.update(int(value) for value in rng.choice(
                eligible, min(1000, len(eligible)), replace=False
            ))
        development_digest = hashlib.sha256(
            "\n".join(sorted(source_keys[row] for row in development)).encode()
        ).hexdigest()
        if len(development) != 10000 or development_digest != EXPECTED_DEVELOPMENT_SOURCE_KEYS:
            raise ValueError("Registered inspected training sample differs")
        inspected = np.zeros(summary["rows"], dtype=bool)
        inspected[list(development)] = True
        bit = np.uint64(1 << summary["pair_order"].index(args.pair))
        event = (masks & bit) != 0
        counts = summarize_membership(subjects, event, inspected, families, args.primary_family)
        if counts["counts"]["event_rows"] != summary["pair_counts"]["focus"][args.pair]:
            raise ValueError("Focus event count differs from structural index")
        result = {
            "stage": "training_origin_subject_group_holdout_eligibility",
            "interpretation_limit": (
                "Only structural membership and original-training identity columns were read. "
                "No candidate, validator, historical-target, validation or test outcomes were read. "
                "This does not select a final test cohort or establish semantic near-duplicate independence."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "structural_index_summary_sha256": sha256(summary_path),
            "train_parquet_sha256": sha256(parquet),
            "development_source_keys_sha256": development_digest,
            "rows": summary["rows"], "pair": args.pair,
            "interaction_scope": "shared_focus_predicate",
            "primary_direction_for_evaluation": args.primary_family,
            "training_exclusion": "entire subject group when any row has focus interaction, regardless of primary family",
            **counts,
        }
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "counts": counts["counts"]}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--study-root", required=True)
    result.add_argument("--dataset-variant", default="bounded_identity_v2_minocc100")
    result.add_argument("--pair", default="conflictWith|type")
    result.add_argument("--primary-family", default="conflictWith")
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
