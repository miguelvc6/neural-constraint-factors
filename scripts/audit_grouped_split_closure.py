#!/usr/bin/env python3
"""Size a proposed training-origin grouped holdout without reading outcomes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize_groups(keys, event, inspected) -> dict:
    """Count event closure and clean support for one label-blind grouping key."""
    groups = defaultdict(lambda: [0, 0, 0])
    for key, is_event, is_inspected in zip(keys, event, inspected):
        state = groups[key]
        state[0] += 1
        state[1] += bool(is_event)
        state[2] += bool(is_inspected)
    event_groups = [values for values in groups.values() if values[1]]
    clean_event = [values for values in event_groups if not values[2]]
    ordinary_clean = [values for values in groups.values() if not values[1] and not values[2]]
    closure = sum(values[0] for values in event_groups)
    return {
        "all_groups": len(groups),
        "event_groups": len(event_groups),
        "event_rows": sum(values[1] for values in event_groups),
        "event_group_closure_rows": closure,
        "remaining_non_event_training_rows": len(keys) - closure,
        "clean_event_groups_without_development_sample": len(clean_event),
        "clean_event_rows_without_development_sample": sum(values[1] for values in clean_event),
        "clean_event_group_closure_rows": sum(values[0] for values in clean_event),
        "clean_ordinary_groups_without_development_sample": len(ordinary_clean),
        "clean_ordinary_rows_without_development_sample": sum(values[0] for values in ordinary_clean),
        "largest_event_group_rows": max((values[0] for values in event_groups), default=0),
    }


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    index = Path(args.index_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        status = json.loads((index / "status.json").read_text())
        summary_path = index / "summary.json"
        if status.get("status") != "complete" or status.get("summary_sha256") != sha256(summary_path):
            raise ValueError("Full structural index completion receipt is invalid")
        index_summary = json.loads(summary_path.read_text())
        pair_order = index_summary["pair_order"]
        if args.pair not in pair_order:
            raise ValueError(f"Pair is not in index: {args.pair}")
        parquet_path = repository / "data/interim" / args.dataset_variant / "df_train.parquet"
        if index_summary["train_parquet_sha256"] != sha256(parquet_path):
            raise ValueError("Structural index refers to another training Parquet")
        arrays = {}
        bitmap_files = {
            "any": "any_scope_pair_bits.npy",
            "focus": "focus_scope_pair_bits.npy",
            "primary_focus": "primary_focus_pair_bits.npy",
        }
        for name, filename in bitmap_files.items():
            file = index / filename
            if index_summary["bitmaps"][file.name]["sha256"] != sha256(file):
                raise ValueError(f"Structural bitmap checksum mismatch: {file}")
            value = np.load(file, allow_pickle=False)
            if value.dtype != np.uint64 or value.shape != (index_summary["rows"],):
                raise ValueError(f"Structural bitmap shape/dtype mismatch: {file}")
            arrays[name] = value
        if np.any(arrays["focus"] & ~arrays["any"]) or np.any(arrays["primary_focus"] & ~arrays["focus"]):
            raise ValueError("Structural bitmap inclusion invariant failed")
        table = pq.read_table(
            parquet_path,
            columns=["source_key", "constraint_type", "subject", "predicate", "object"],
        )
        if table.num_rows != index_summary["rows"]:
            raise ValueError("Structural index/training Parquet row count mismatch")
        columns = table.to_pydict()
        families = np.asarray(columns["constraint_type"], dtype=object)
        source_keys = columns["source_key"]
        rng = np.random.default_rng(91427)
        development = set()
        for family in sorted(set(families)):
            eligible = np.flatnonzero(families == family)
            development.update(
                int(value) for value in rng.choice(
                    eligible, min(1000, len(eligible)), replace=False
                )
            )
        development_source_sha256 = hashlib.sha256(
            "\n".join(sorted(source_keys[index] for index in development)).encode()
        ).hexdigest()
        if development_source_sha256 != args.expected_development_source_key_sha256:
            raise ValueError("Development-sample source identities do not match the prior audit")
        bit = np.uint64(1 << pair_order.index(args.pair))
        event = (arrays[args.scope] & bit) != 0
        if args.primary_family is not None:
            if args.primary_family not in set(families):
                raise ValueError(f"Unknown primary family: {args.primary_family}")
            event &= families == args.primary_family
        inspected = np.zeros(index_summary["rows"], dtype=bool)
        inspected[list(development)] = True
        subject = columns["subject"]
        predicate = columns["predicate"]
        obj = columns["object"]
        groupings = {
            "focus_triple": list(zip(subject, predicate, obj)),
            "subject_predicate": list(zip(subject, predicate)),
            "subject": subject,
        }
        group_counts = {
            name: summarize_groups(keys, event, inspected)
            for name, keys in groupings.items()
        }
        result = {
            "stage": "training_origin_grouped_split_closure_resource_audit",
            "interpretation_limit": (
                "This is structural membership and identity closure only. No candidate, "
                "validator, historical-target, validation or test outcomes were read. "
                "The proposed pair/scope has not been frozen as a final test."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "structural_index_summary_sha256": sha256(summary_path),
            "train_parquet_sha256": sha256(parquet_path),
            "pair": args.pair,
            "scope": args.scope,
            "primary_family": args.primary_family,
            "development_source_keys_sha256": development_source_sha256,
            "development_sample_rows": len(development),
            "rows": index_summary["rows"],
            "event_rows": int(event.sum()),
            "group_counts": group_counts,
        }
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({
            "status": "complete", "pair": args.pair, "scope": args.scope,
            "event_rows": int(event.sum()),
            "group_counts": group_counts,
        }, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--index-dir", required=True)
    result.add_argument("--dataset-variant", default="bounded_identity_v2_minocc100")
    result.add_argument("--pair", required=True)
    result.add_argument("--scope", choices=("any", "focus", "primary_focus"), required=True)
    result.add_argument("--primary-family", default=None,
                        help="Optionally restrict event rows to this primary constraint family")
    result.add_argument("--expected-development-source-key-sha256", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
