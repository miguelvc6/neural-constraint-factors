#!/usr/bin/env python3
"""Fit a new graph-input feature table using permitted grouped-training rows."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

INPUT_COLUMNS = (
    "constraint_id", "subject", "predicate", "object", "other_subject",
    "other_predicate", "other_object", "subject_predicates", "subject_objects",
    "object_predicates", "object_objects", "other_entity_predicates",
    "other_entity_objects", "described_owners", "local_constraint_ids",
    "local_constraint_ids_focus", "factor_constraint_ids", "constraint_predicates",
    "constraint_objects",
)
ROLE_TOKENS = (
    "subject", "predicate", "object", "other_subject", "other_predicate",
    "other_object",
)
MIN_TRAIN_ROWS = 100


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


def update_counts(counter: Counter[int], factor_counter: Counter[int], row: dict) -> None:
    present = set()
    for column in INPUT_COLUMNS:
        value = row[column]
        if isinstance(value, (list, tuple)):
            present.update(int(item) for item in value if item)
        elif value:
            present.add(int(value))
    counter.update(present)
    factor_counter.update(set(int(item) for item in row["factor_constraint_ids"] if item))


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    partition = Path(args.partition_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "verifying", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        sys.path.insert(0, str(repository / "src"))
        from modules.identity_encoding import IdentityEncoder, identity_key

        part_status = json.loads((partition / "status.json").read_text())
        part_summary_path = partition / "summary.json"
        if (part_status.get("status") != "complete"
                or part_status.get("summary_sha256") != sha256(part_summary_path)):
            raise ValueError("Grouped partition completion receipt differs")
        part_summary = json.loads(part_summary_path.read_text())
        if (part_summary["pair"] != "conflictWith|type"
                or part_summary["primary_direction_for_event_evaluation"] != "conflictWith"):
            raise ValueError("Unexpected grouped partition")
        train_file = partition / "train_row_indices.npy"
        if sha256(train_file) != part_summary["role_files"][train_file.name]["sha256"]:
            raise ValueError("Permitted training row index checksum differs")
        train_indices = np.load(train_file, allow_pickle=False)
        if train_indices.dtype != np.int64 or len(train_indices) != part_summary["row_counts_by_role"]["train"]:
            raise ValueError("Permitted training row index shape differs")
        if len(train_indices) == 0 or np.any(train_indices[1:] <= train_indices[:-1]):
            raise ValueError("Permitted training row indices are not strictly increasing")
        parquet = repository / "data/interim/bounded_identity_v2_minocc100/df_train.parquet"
        if sha256(parquet) != part_summary["train_parquet_sha256"]:
            raise ValueError("Corrected source Parquet differs from grouped partition")
        old_encoder_file = repository / "data/interim/bounded_identity_v2_minocc100/globalintencoder.txt"
        if sha256(old_encoder_file) != part_summary["legacy_interner_decoder_only_sha256"]:
            raise ValueError("Legacy decoder differs from grouped partition")
        role_file = partition / "row_roles.npy"
        if sha256(role_file) != part_summary["role_files"][role_file.name]["sha256"]:
            raise ValueError("Grouped role bitmap checksum differs")
        roles = np.load(role_file, mmap_mode="r", allow_pickle=False)
        file = pq.ParquetFile(parquet)
        if file.metadata.num_rows != len(roles):
            raise ValueError("Parquet and grouped partition row counts differ")
        if not set(INPUT_COLUMNS).issubset(file.schema_arrow.names):
            raise ValueError("Corrected Parquet lacks graph-input semantic columns")
        selected = np.zeros(file.metadata.num_rows, dtype=bool)
        selected[train_indices] = True
        if np.any(roles[train_indices] != part_summary["role_names"].index("train")):
            raise ValueError("Permitted training rows differ from grouped role bitmap")
        counter: Counter[int] = Counter()
        factor_counter: Counter[int] = Counter()
        row = 0
        write_json(output / "status.json", {
            "status": "counting_train_only", "train_rows": len(train_indices),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        for batch in file.iter_batches(batch_size=1024, columns=list(INPUT_COLUMNS)):
            end = row + len(batch)
            mask = selected[row:end]
            if np.any(mask):
                permitted = pa.Table.from_batches([batch]).filter(pa.array(mask))
                for item in permitted.to_pylist():
                    update_counts(counter, factor_counter, item)
            row = end
            if row % 100000 < len(batch):
                write_json(output / "status.json", {
                    "status": "counting_train_only", "source_rows_scanned": row,
                    "train_rows": len(train_indices),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
        if row != file.metadata.num_rows:
            raise ValueError("Training Parquet scan stopped early")
        kept = sorted(old_id for old_id, n in counter.items() if n >= MIN_TRAIN_ROWS)
        factor_kept = sorted(old_id for old_id, n in factor_counter.items() if n >= MIN_TRAIN_ROWS)
        write_json(output / "status.json", {
            "status": "decoding_train_terms", "kept_semantic_terms": len(kept),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        decoder = IdentityEncoder.load(old_encoder_file)
        feature_terms = {decoder.decode(int(old_id)) for old_id in kept}
        factor_terms = {"constraint_factor::" + decoder.decode(int(old_id))
                        for old_id in factor_kept}
        if None in feature_terms or "" in feature_terms:
            raise ValueError("Frequent graph-input semantic term cannot be decoded")
        # The factor node uses a factor-prefixed feature distinct from the
        # constraint endpoint. Its frequency comes only from training graphs.
        reserved = {identity_key(name) for name in (*ROLE_TOKENS, "unknown", "")}
        terms = sorted({identity_key(term) for term in feature_terms | factor_terms} - reserved)
        mapping = {"": 0}
        mapping.update({name: index for index, name in enumerate(ROLE_TOKENS, start=1)})
        mapping["unknown"] = len(mapping)
        mapping.update({term: index for index, term in enumerate(terms, start=len(mapping))})
        encoder = IdentityEncoder(mapping)
        if encoder.input_feature_count != len(mapping):
            raise ValueError("Fresh feature table has non-contiguous IDs")
        destination = output / "train_feature_seed_encoder.txt"
        encoder.save(destination)
        feature_list = output / "feature_terms.json"
        write_json(feature_list, {"role_tokens": ROLE_TOKENS, "threshold_rows": MIN_TRAIN_ROWS,
                                  "terms": terms})
        summary = {
            "stage": "grouped_train_only_graph_input_feature_fit",
            "interpretation_limit": (
                "The old full-data interner was used only to decode semantic IDs. "
                "Feature inclusion uses distinct presence within each permitted training row. "
                "Only permitted rows were materialized in Python from mixed Parquet batches; "
                "no held-out graph input contributed to the fit, and no candidate, validator "
                "outcome or historical target column was requested. "
                "This is a seed feature table; training semantic interning and output-class fitting remain."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "partition_summary_sha256": sha256(part_summary_path),
            "train_indices_sha256": sha256(train_file),
            "source_parquet_sha256": sha256(parquet),
            "legacy_interner_decoder_only_sha256": sha256(old_encoder_file),
            "train_rows": len(train_indices), "source_rows_scanned": row,
            "distinct_train_input_ids": len(counter),
            "kept_semantic_terms": len(kept), "kept_factor_node_terms": len(factor_terms),
            "input_feature_count": encoder.input_feature_count,
            "unknown_feature_id": encoder.unknown_feature_id,
            "threshold_training_rows": MIN_TRAIN_ROWS,
            "counting_unit": "at most once per permitted training graph per semantic term",
            "seed_encoder_sha256": sha256(destination),
            "feature_terms_sha256": sha256(feature_list),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "input_feature_count": encoder.input_feature_count},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--partition-dir", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
