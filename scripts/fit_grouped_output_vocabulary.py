#!/usr/bin/env python3
"""Fit historical output classes on the permitted grouped-training cohort."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROLE_NAMES = (
    "subject", "predicate", "object", "other_subject", "other_predicate",
    "other_object",
)
SLOT_NAMES = tuple(f"{action}_{role}" for action in ("add", "del")
                   for role in ("subject", "predicate", "object"))
SOURCE_COLUMNS = ("verified_fix", *ROLE_NAMES,
                  *("historical_" + name for name in SLOT_NAMES))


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


def raw_vocabulary_row(source: dict, decoder) -> dict:
    if not source["verified_fix"]:
        raise ValueError("Grouped training source was not a verified historical fix")
    result = {"split": "train", "verified_fix": True}
    for name in ROLE_NAMES:
        result[name] = decoder.decode(int(source[name]))
    for name in SLOT_NAMES:
        result[name] = decoder.decode(int(source["historical_" + name]))
    return result


def wait_for_features(path: Path, deadline: float) -> dict:
    while True:
        status_path = path / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status.get("status") == "failed":
                raise RuntimeError(f"Train-only input feature fit failed: {status}")
            if status.get("status") == "complete":
                summary_path = path / "summary.json"
                if status.get("summary_sha256") != sha256(summary_path):
                    raise ValueError("Input feature fit completion checksum differs")
                return json.loads(summary_path.read_text())
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for train-only input features")
        time.sleep(30)


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    partition = Path(args.partition_dir).resolve()
    feature_dir = Path(args.feature_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "waiting_for_train_feature_fit",
        "started_at": datetime.now(timezone.utc).isoformat(),
    })
    try:
        sys.path.insert(0, str(repository / "src"))
        from modules.identity_encoding import IdentityEncoder, OutputVocabulary
        from modules.identity_vocabulary import fit_output_vocabulary

        feature = wait_for_features(feature_dir, time.monotonic() + args.timeout_seconds)
        feature_summary_path = feature_dir / "summary.json"
        seed = feature_dir / "train_feature_seed_encoder.txt"
        if sha256(seed) != feature["seed_encoder_sha256"]:
            raise ValueError("Train-only feature seed checksum differs")
        partition_summary_path = partition / "summary.json"
        partition_status = json.loads((partition / "status.json").read_text())
        if (partition_status.get("status") != "complete"
                or partition_status.get("summary_sha256") != sha256(partition_summary_path)
                or feature["partition_summary_sha256"] != sha256(partition_summary_path)):
            raise ValueError("Feature fit and grouped partition differ")
        part = json.loads(partition_summary_path.read_text())
        indices_path = partition / "train_row_indices.npy"
        if (sha256(indices_path) != part["role_files"][indices_path.name]["sha256"]
                or sha256(indices_path) != feature["train_indices_sha256"]):
            raise ValueError("Permitted training indices differ")
        indices = np.load(indices_path, allow_pickle=False)
        parquet = repository / "data/interim/bounded_identity_v2_minocc100/df_train.parquet"
        if sha256(parquet) != part["train_parquet_sha256"]:
            raise ValueError("Corrected training Parquet differs from partition")
        old_encoder_path = repository / "data/interim/bounded_identity_v2_minocc100/globalintencoder.txt"
        if sha256(old_encoder_path) != feature["legacy_interner_decoder_only_sha256"]:
            raise ValueError("Legacy decoder differs from input feature fit")
        source = pq.ParquetFile(parquet)
        if not set(SOURCE_COLUMNS).issubset(source.schema_arrow.names):
            raise ValueError("Historical source columns are missing")
        selected = np.zeros(source.metadata.num_rows, dtype=bool)
        selected[indices] = True
        decoder = IdentityEncoder.load(old_encoder_path)
        encoder = IdentityEncoder.load(seed)
        if encoder.input_feature_count != feature["input_feature_count"]:
            raise ValueError("Fresh input feature count differs")
        write_json(output / "status.json", {
            "status": "fitting_train_targets", "train_rows": len(indices),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        scanned = 0
        fitted = 0

        def rows():
            nonlocal scanned, fitted
            for batch in source.iter_batches(batch_size=1024, columns=list(SOURCE_COLUMNS)):
                end = scanned + len(batch)
                mask = selected[scanned:end]
                if np.any(mask):
                    permitted = pa.Table.from_batches([batch]).filter(pa.array(mask))
                    for row in permitted.to_pylist():
                        fitted += 1
                        yield raw_vocabulary_row(row, decoder)
                scanned = end
                if scanned % 100000 < len(batch):
                    write_json(output / "status.json", {
                        "status": "fitting_train_targets", "source_rows_scanned": scanned,
                        "train_rows_fitted": fitted,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    })

        vocabulary = fit_output_vocabulary(rows(), encoder)
        if scanned != source.metadata.num_rows or fitted != len(indices) or vocabulary["fit_rows"] != len(indices):
            raise ValueError("Historical class fit did not cover exactly permitted training rows")
        OutputVocabulary(vocabulary, encoder)
        target = output / "target_vocabs.json"
        write_json(target, vocabulary)
        summary = {
            "stage": "grouped_train_only_historical_output_vocabulary_fit",
            "interpretation_limit": (
                "Only permitted training rows were materialized in Python from mixed "
                "Parquet batches and contributed to the historical target fit. "
                "The legacy interner decoded semantic IDs but supplied no output class set. "
                "Checkpoint-selection and confirmation targets did not enter the fit; "
                "no validator outcome column was requested."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "partition_summary_sha256": sha256(partition_summary_path),
            "input_feature_summary_sha256": sha256(feature_summary_path),
            "source_parquet_sha256": sha256(parquet),
            "legacy_interner_decoder_only_sha256": sha256(old_encoder_path),
            "train_rows": len(indices), "source_rows_scanned": scanned,
            "input_feature_count": encoder.input_feature_count,
            "target_vocabs_sha256": sha256(target),
            "vocabulary_fingerprint": vocabulary["fingerprint"],
            "entity_classes": len(vocabulary["entity_class_ids"]),
            "predicate_classes": len(vocabulary["predicate_class_ids"]),
            "fit_slot_counts": vocabulary["fit_slot_counts"],
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "entity_classes": summary["entity_classes"],
                          "predicate_classes": summary["predicate_classes"]}, sort_keys=True), flush=True)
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
    result.add_argument("--feature-dir", required=True)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--timeout-seconds", type=int, default=7200)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
