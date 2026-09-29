#!/usr/bin/env python3
"""Intern permitted train and selection semantics without expanding node features."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time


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


def wait_for_result(path: Path, deadline: float) -> dict:
    while True:
        status_path = path / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status.get("status") == "failed":
                raise RuntimeError(f"Prerequisite failed: {path}: {status}")
            if status.get("status") == "complete":
                summary_path = path / "summary.json"
                if status.get("summary_sha256") != sha256(summary_path):
                    raise ValueError(f"Prerequisite summary checksum differs: {path}")
                return json.loads(summary_path.read_text())
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(30)


def decode_semantic_row(row: dict, decoder, semantic_columns, slot_names) -> dict:
    result = {}
    for name in semantic_columns:
        value = row[name]
        if isinstance(value, (list, tuple)):
            result[name] = [decoder.decode(int(item)) for item in value]
        else:
            result[name] = decoder.decode(int(value))
    for name in slot_names:
        result[name] = decoder.decode(int(row["historical_" + name]))
    return result


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    repo = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "waiting_for_train_vocabularies",
        "started_at": datetime.now(timezone.utc).isoformat(),
    })
    try:
        sys.path.insert(0, str(repo / "src"))
        from modules.identity_encoding import (IdentityEncoder, OutputVocabulary,
                                               SEMANTIC_COLUMNS, SLOT_NAMES,
                                               REPRESENTATION_VERSION, GROUNDING_VERSION)
        from modules.identity_pipeline import (intern_record, load_raw_registry,
                                               prepare_registry)
        from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION

        deadline = time.monotonic() + args.timeout_seconds
        feature_dir = study / "grouped_feature_vocabulary_v2"
        target_dir = study / "grouped_output_vocabulary_v2"
        feature = wait_for_result(feature_dir, deadline)
        target = wait_for_result(target_dir, deadline)
        partition = study / "grouped_holdout_partition_v1"
        partition_status = json.loads((partition / "status.json").read_text())
        partition_summary_path = partition / "summary.json"
        if (partition_status.get("status") != "complete"
                or partition_status.get("summary_sha256") != sha256(partition_summary_path)
                or feature["partition_summary_sha256"] != sha256(partition_summary_path)
                or target["partition_summary_sha256"] != sha256(partition_summary_path)):
            raise ValueError("Grouped partition/vocabulary chain differs")
        part = json.loads(partition_summary_path.read_text())
        seed = feature_dir / "train_feature_seed_encoder.txt"
        vocabulary_path = target_dir / "target_vocabs.json"
        if (sha256(seed) != feature["seed_encoder_sha256"]
                or sha256(vocabulary_path) != target["target_vocabs_sha256"]
                or target["input_feature_summary_sha256"] != sha256(feature_dir / "summary.json")):
            raise ValueError("Train-only feature/output vocabulary files differ")
        old_encoder_path = repo / "data/interim/bounded_identity_v2_minocc100/globalintencoder.txt"
        parquet = repo / "data/interim/bounded_identity_v2_minocc100/df_train.parquet"
        if (sha256(old_encoder_path) != part["legacy_interner_decoder_only_sha256"]
                or sha256(parquet) != part["train_parquet_sha256"]):
            raise ValueError("Legacy decoder or corrected training source differs")
        registry_path = repo / "data/provenance/identity_v1/data/interim/constraint_registry_full.parquet"
        hierarchy_path = repo / "data/provenance/identity_v1/deprecated/post-validator-conversation-2026-09-15/data/static/wikidata-p279-2018-07-01.v2.json"
        if not registry_path.is_file() or not hierarchy_path.is_file():
            raise FileNotFoundError("Fixed symbolic registry/hierarchy is absent")
        masks = {}
        for role in ("train", "selection_event", "selection_ordinary"):
            name = role + "_row_indices.npy"
            path = partition / name
            if sha256(path) != part["role_files"][name]["sha256"]:
                raise ValueError(f"Grouped role file checksum differs: {name}")
            indices = np.load(path, allow_pickle=False)
            mask = np.zeros(part["role_files"]["row_roles.npy"]["rows"], dtype=bool)
            mask[indices] = True
            masks[role] = mask
        masks["selection"] = masks["selection_event"] | masks["selection_ordinary"]
        if np.any(masks["train"] & masks["selection"]):
            raise ValueError("Train and checkpoint-selection rows overlap")
        source = pq.ParquetFile(parquet)
        if source.metadata.num_rows != len(masks["train"]):
            raise ValueError("Grouped row mask and corrected source differ")
        columns = list(SEMANTIC_COLUMNS) + ["historical_" + name for name in SLOT_NAMES]
        if not set(columns).issubset(source.schema_arrow.names):
            raise ValueError("Corrected source lacks semantic identity columns")
        decoder = IdentityEncoder.load(old_encoder_path)
        encoder = IdentityEncoder.load(seed)
        vocabulary = json.loads(vocabulary_path.read_text())
        if encoder.input_feature_count != feature["input_feature_count"]:
            raise ValueError("Input feature dimensions differ")
        registry = prepare_registry(encoder, load_raw_registry(registry_path))
        hierarchy = json.loads(hierarchy_path.read_text())
        for node in hierarchy["records"]:
            encoder.encode(node, add_new=True)
        encoder.output_vocab_payload = vocabulary
        OutputVocabulary(vocabulary, encoder)
        schema_semantic_terms = len(encoder._encoding)

        def intern_mask(mask, stage):
            scanned = interned = 0
            write_json(output / "status.json", {
                "status": stage, "expected_rows": int(mask.sum()),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            for batch in source.iter_batches(batch_size=1024, columns=columns):
                end = scanned + len(batch)
                selected = mask[scanned:end]
                if np.any(selected):
                    permitted = pa.Table.from_batches([batch]).filter(pa.array(selected))
                    for row in permitted.to_pylist():
                        intern_record(encoder, decode_semantic_row(
                            row, decoder, SEMANTIC_COLUMNS, SLOT_NAMES
                        ))
                        interned += 1
                scanned = end
                if scanned % 100000 < len(batch):
                    write_json(output / "status.json", {
                        "status": stage, "source_rows_scanned": scanned,
                        "rows_interned": interned,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    })
            if scanned != source.metadata.num_rows or interned != int(mask.sum()):
                raise ValueError(f"{stage} scan differs from grouped role file")
            return interned

        train_count = intern_mask(masks["train"], "interning_train_only")
        train_terms = len(encoder._encoding)
        train_interner = output / "train_interner.txt"
        encoder.save(train_interner)
        selection_count = intern_mask(masks["selection"], "appending_selection_identity_only")
        if encoder.input_feature_count != feature["input_feature_count"]:
            raise ValueError("Selection identity extension changed input feature count")
        OutputVocabulary(vocabulary, encoder)
        final_interner = output / "globalintencoder.txt"
        encoder.save(final_interner)
        identity_contract = {
            "representation_version": REPRESENTATION_VERSION,
            "grounding_version": GROUNDING_VERSION,
            "validator_profile": "validator_v4_bounded",
            "validator_semantics_version": VALIDATOR_SEMANTICS_VERSION,
            "input_features": encoder.input_feature_count,
            "semantic_terms": len(encoder._encoding),
            "source_rows_interned": train_count + selection_count,
            "train_rows_interned": train_count,
            "selection_rows_interned": selection_count,
            "input_vocabulary_sha256": sha256(seed),
            "output_vocabulary_sha256": sha256(vocabulary_path),
            "semantic_interner_sha256": sha256(final_interner),
            "train_interner_sha256": sha256(train_interner),
            "registry_sha256": sha256(registry_path),
            "hierarchy_sha256": sha256(hierarchy_path),
            "unknown_input_feature": encoder.unknown_feature_id,
            "padding_and_absent_operation": 0,
            "unexpressible_historical_output_component": -1,
            "partition_summary_sha256": sha256(partition_summary_path),
            "input_feature_summary_sha256": sha256(feature_dir / "summary.json"),
            "output_vocabulary_summary_sha256": sha256(target_dir / "summary.json"),
            "semantic_identity_extension": (
                "Append checkpoint-selection terms only after fitting train-only node features "
                "and output classes; no new learned feature or class ID is created. "
                "Confirmation terms are not interned."
            ),
        }
        contract_path = output / "identity_contract.json"
        write_json(contract_path, identity_contract)
        summary = {
            "stage": "grouped_train_and_selection_semantic_identity_interning",
            "interpretation_limit": (
                "Only permitted training and checkpoint-selection semantic identities "
                "were materialized in Python. The learned input feature and historical "
                "output vocabularies were already frozen from training rows. "
                "No confirmation semantics, candidate or validator outcomes were requested."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "partition_summary_sha256": sha256(partition_summary_path),
            "feature_summary_sha256": sha256(feature_dir / "summary.json"),
            "target_summary_sha256": sha256(target_dir / "summary.json"),
            "source_parquet_sha256": sha256(parquet),
            "legacy_interner_decoder_only_sha256": sha256(old_encoder_path),
            "fixed_registry_sha256": sha256(registry_path),
            "fixed_hierarchy_sha256": sha256(hierarchy_path),
            "train_rows": train_count, "selection_rows": selection_count,
            "schema_semantic_terms": schema_semantic_terms,
            "train_semantic_terms": train_terms,
            "train_and_selection_semantic_terms": len(encoder._encoding),
            "input_feature_count": encoder.input_feature_count,
            "train_interner_sha256": sha256(train_interner),
            "final_interner_sha256": sha256(final_interner),
            "identity_contract_sha256": sha256(contract_path),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "train_rows": train_count,
                          "selection_rows": selection_count}, sort_keys=True), flush=True)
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
    result.add_argument("--output-dir", required=True)
    result.add_argument("--timeout-seconds", type=int, default=7200)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
