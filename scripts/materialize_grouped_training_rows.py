#!/usr/bin/env python3
"""Re-encode permitted train/selection rows with grouped train-only vocabularies."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

LABEL_COLUMNS = (
    "factor_checkable_pre", "factor_satisfied_pre", "factor_checkable_post_gold",
    "factor_satisfied_post_gold", "factor_outcome_pre", "factor_outcome_post_gold",
    "factor_types", "edit_applicable", "unresolved_edits_json",
    "historical_base_preserved", "primary_pre_outcome", "primary_post_outcome",
    "verified_fix",
)
METADATA_COLUMNS = (
    "source_index", "source_key", "source_file", "source_line", "parent_row",
    "existing_sample", "edit_kind", "same_subject_property_replacement",
    "constraint_type", "primary_factor_index",
)
PARTITION_ROLE_IDS = {"train": 1, "selection_event": 2, "selection_ordinary": 4}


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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_record(old: dict, decoder, semantic_columns, slot_names, *, split: str) -> dict:
    record = {name: old[name] for name in METADATA_COLUMNS if name not in (
        "constraint_type", "primary_factor_index"
    )}
    record["family"] = old["constraint_type"]
    record["split"] = split
    for name in semantic_columns:
        value = old[name]
        if isinstance(value, (list, tuple)):
            record[name] = [decoder.decode(int(item)) for item in value]
        else:
            record[name] = decoder.decode(int(value))
    for name in slot_names:
        record[name] = decoder.decode(int(old["historical_" + name]))
    return record


def reencode_row(old: dict, decoder, encoder, vocabulary, registry,
                 semantic_columns, slot_names, *, split: str, role: str, position: int) -> dict:
    from modules.identity_pipeline import encode_record

    raw = source_record(old, decoder, semantic_columns, slot_names, split=split)
    row = encode_record(raw, encoder, vocabulary, registry)
    if (row["source_key"] != old["source_key"]
            or row["primary_factor_index"] != old["primary_factor_index"]):
        raise ValueError("Re-encoded row/source primary identity differs")
    if [encoder.decode(int(item)) for item in row["factor_constraint_ids"]] != [
            decoder.decode(int(item)) for item in old["factor_constraint_ids"]]:
        raise ValueError("Re-encoded ordered factor identities differ")
    if [encoder.decode(int(item)) for item in row["constraint_predicates"]] != [
            decoder.decode(int(item)) for item in old["constraint_predicates"]]:
        raise ValueError("Re-encoded symbolic parameter predicates differ")
    if [encoder.decode(int(item)) for item in row["constraint_objects"]] != [
            decoder.decode(int(item)) for item in old["constraint_objects"]]:
        raise ValueError("Re-encoded symbolic parameter objects differ")
    for name in LABEL_COLUMNS:
        row[name] = old[name]
    if not row["verified_fix"]:
        raise ValueError("Corrected source is not a verified historical fix")
    if len(row["factor_types"]) != len(row["factor_constraint_ids"]):
        raise ValueError("Copied factor labels do not align to factor identities")
    primary = row["primary_factor_index"]
    if (row["factor_outcome_pre"][primary] != row["primary_pre_outcome"]
            or row["factor_outcome_post_gold"][primary] != row["primary_post_outcome"]):
        raise ValueError("Copied primary validator labels disagree with factor order")
    row["core_eligible"] = bool(row["verified_fix"] and row["target_expressible"])
    row["original_train_row_index"] = position
    row["grouped_partition_role"] = role
    return row


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    repo = Path(args.repository_root).resolve()
    if Path(args.variant).name != args.variant or not args.variant.endswith("_minocc100"):
        raise ValueError("Variant must be a simple, distinct minocc100 name")
    if args.train_limit < 0 or args.selection_limit < 0:
        raise ValueError("Smoke limits must be nonnegative")
    study = Path(args.study_root).resolve()
    partition = study / "grouped_holdout_partition_v1"
    interner = study / "grouped_semantic_interner_v1"
    vocab_dir = study / "grouped_output_vocabulary_v2"
    destination = repo / "data/interim" / args.variant
    registry_link = repo / "data/interim" / f"constraint_registry_{args.variant}.parquet"
    if destination.exists() or registry_link.exists() or registry_link.is_symlink():
        raise FileExistsError("Grouped dataset or registry path already exists")
    destination.mkdir(parents=True)
    write_json(destination / "build_status.json", {
        "status": "verifying", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        sys.path.insert(0, str(repo / "src"))
        from modules.identity_encoding import (IdentityEncoder, OutputVocabulary,
                                               SEMANTIC_COLUMNS, SLOT_NAMES)
        from modules.identity_pipeline import load_raw_registry, prepare_registry
        from modules.semantics_provenance import expected_semantic_contracts

        original_builder_path = repo / "scripts/build_identity_dataset.py"
        builder = load_module("grouped_source_row_writer", original_builder_path)
        part_status = json.loads((partition / "status.json").read_text())
        part_summary_path = partition / "summary.json"
        if (part_status.get("status") != "complete"
                or part_status.get("summary_sha256") != sha256(part_summary_path)):
            raise ValueError("Grouped partition completion receipt differs")
        part = json.loads(part_summary_path.read_text())
        interner_status = json.loads((interner / "status.json").read_text())
        interner_summary_path = interner / "summary.json"
        if (interner_status.get("status") != "complete"
                or interner_status.get("summary_sha256") != sha256(interner_summary_path)):
            raise ValueError("Grouped interner completion receipt differs")
        interner_summary = json.loads(interner_summary_path.read_text())
        if interner_summary["partition_summary_sha256"] != sha256(part_summary_path):
            raise ValueError("Grouped interner belongs to another partition")
        vocab_status = json.loads((vocab_dir / "status.json").read_text())
        vocab_summary_path = vocab_dir / "summary.json"
        if (vocab_status.get("status") != "complete"
                or vocab_status.get("summary_sha256") != sha256(vocab_summary_path)):
            raise ValueError("Grouped output vocabulary completion receipt differs")
        vocab_summary = json.loads(vocab_summary_path.read_text())
        encoder_source = interner / "globalintencoder.txt"
        contract_source = interner / "identity_contract.json"
        vocab_source = vocab_dir / "target_vocabs.json"
        if (sha256(encoder_source) != interner_summary["final_interner_sha256"]
                or sha256(contract_source) != interner_summary["identity_contract_sha256"]
                or sha256(vocab_source) != vocab_summary["target_vocabs_sha256"]):
            raise ValueError("Grouped encoder/contract/class artifacts differ")
        old_encoder_path = repo / "data/interim/bounded_identity_v2_minocc100/globalintencoder.txt"
        source_path = repo / "data/interim/bounded_identity_v2_minocc100/df_train.parquet"
        if (sha256(old_encoder_path) != part["legacy_interner_decoder_only_sha256"]
                or sha256(source_path) != part["train_parquet_sha256"]):
            raise ValueError("Corrected source or decoder differs from grouped partition")
        registry_path = repo / "data/provenance/identity_v1/data/interim/constraint_registry_full.parquet"
        if sha256(registry_path) != interner_summary["fixed_registry_sha256"]:
            raise ValueError("Fixed symbolic registry differs from grouped interner")
        shutil.copy2(encoder_source, destination / "globalintencoder.txt")
        shutil.copy2(vocab_source, destination / "target_vocabs.json")
        shutil.copy2(contract_source, destination / "identity_contract.json")
        registry_link.symlink_to(os.path.relpath(registry_path, registry_link.parent))
        encoder = IdentityEncoder.load(destination / "globalintencoder.txt")
        decoder = IdentityEncoder.load(old_encoder_path)
        vocabulary = OutputVocabulary(json.loads((destination / "target_vocabs.json").read_text()), encoder)
        semantic_terms_before_registry = len(encoder._encoding)
        registry = prepare_registry(encoder, load_raw_registry(registry_path))
        if len(encoder._encoding) != semantic_terms_before_registry:
            raise ValueError("Fixed registry extended the frozen semantic interner")
        role_file = partition / "row_roles.npy"
        if sha256(role_file) != part["role_files"][role_file.name]["sha256"]:
            raise ValueError("Grouped role bitmap differs")
        roles = np.load(role_file, mmap_mode="r", allow_pickle=False)
        chosen = np.zeros(len(roles), dtype=bool)
        by_role = {}
        for role in PARTITION_ROLE_IDS:
            name = role + "_row_indices.npy"
            file = partition / name
            if sha256(file) != part["role_files"][name]["sha256"]:
                raise ValueError(f"Grouped role index differs: {name}")
            by_role[role] = np.load(file, allow_pickle=False)
        train_indices = by_role["train"][:args.train_limit or None]
        if args.selection_limit:
            event_count = args.selection_limit // 2
            selection_indices = np.sort(np.concatenate([
                by_role["selection_event"][:event_count],
                by_role["selection_ordinary"][:args.selection_limit - event_count],
            ]))
        else:
            selection_indices = np.sort(np.concatenate([
                by_role["selection_event"], by_role["selection_ordinary"],
            ]))
        chosen[train_indices] = True
        chosen[selection_indices] = True
        expected = len(train_indices) + len(selection_indices)
        if np.count_nonzero(chosen) != expected:
            raise ValueError("Grouped train/selection source indices overlap")
        file = pq.ParquetFile(source_path)
        if file.metadata.num_rows != len(roles):
            raise ValueError("Corrected source row count differs from partition")
        needed = set(SEMANTIC_COLUMNS) | set(METADATA_COLUMNS) | set(LABEL_COLUMNS)
        needed |= {"historical_" + name for name in SLOT_NAMES}
        if not needed.issubset(file.schema_arrow.names):
            raise ValueError(f"Corrected source lacks columns: {sorted(needed - set(file.schema_arrow.names))}")
        writers = {name: builder.RowWriter(destination / f"df_{name}.parquet") for name in (
            "train", "train_unexpressible", "train_verified",
            "val", "val_unexpressible", "val_verified",
        )}
        counts = Counter()
        by_family = {name: Counter() for name in writers}
        scanned = 0
        write_json(destination / "build_status.json", {
            "status": "reencoding", "expected_rows": expected,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        for batch in file.iter_batches(batch_size=512, columns=sorted(needed)):
            end = scanned + len(batch)
            mask = chosen[scanned:end]
            if np.any(mask):
                table = pa.Table.from_batches([batch]).append_column(
                    "__original_train_row_index", pa.array(np.arange(scanned, end, dtype=np.int64))
                ).filter(pa.array(mask))
                for old in table.to_pylist():
                    position = int(old.pop("__original_train_row_index"))
                    role_id = int(roles[position])
                    role = part["role_names"][role_id]
                    if role not in PARTITION_ROLE_IDS or PARTITION_ROLE_IDS[role] != role_id:
                        raise ValueError("Source row role differs from selected partition")
                    split = "train" if role == "train" else "val"
                    row = reencode_row(old, decoder, encoder, vocabulary, registry,
                                       SEMANTIC_COLUMNS, SLOT_NAMES,
                                       split=split, role=role, position=position)
                    bucket = split if row["target_expressible"] else split + "_unexpressible"
                    for name in (bucket, split + "_verified"):
                        writers[name].add(row)
                        by_family[name][row["constraint_type"]] += 1
                    counts[role] += 1
                    counts["unexpressible_" + split] += int(not row["target_expressible"])
            scanned = end
            if scanned % 100000 < len(batch):
                write_json(destination / "build_status.json", {
                    "status": "reencoding", "source_rows_scanned": scanned,
                    "rows_reencoded": sum(counts[role] for role in PARTITION_ROLE_IDS),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
        if scanned != file.metadata.num_rows or sum(counts[role] for role in PARTITION_ROLE_IDS) != expected:
            raise ValueError("Grouped re-encoding did not cover exact selected source rows")
        if len(encoder._encoding) != semantic_terms_before_registry:
            raise ValueError("Row re-encoding extended the frozen semantic interner")
        if not args.train_limit and counts["train"] != part["row_counts_by_role"]["train"]:
            raise ValueError("Full train role count differs from partition")
        if not args.selection_limit and sum(counts[role] for role in (
                "selection_event", "selection_ordinary")) != (
                    part["row_counts_by_role"]["selection_event"]
                    + part["row_counts_by_role"]["selection_ordinary"]):
            raise ValueError("Full selection role count differs from partition")
        splits = {name: writer.finish() for name, writer in writers.items()}
        if splits["train"] is None or splits["val"] is None:
            raise ValueError("Fresh historical train or checkpoint-selection split is empty")
        identity = json.loads((destination / "identity_contract.json").read_text())
        contract = {"identity": identity, "semantic_contracts": expected_semantic_contracts(),
                    "source_partition_summary_sha256": sha256(part_summary_path),
                    "source_interner_summary_sha256": sha256(interner_summary_path)}
        label = {
            "contract": contract, "stage": "grouped_train_selection_reencoding",
            "copied_validator_labels_from_verified_corrected_training_source": True,
            "source_parquet_sha256": sha256(source_path),
            "source_builder_sha256": sha256(original_builder_path),
            "materializer_source_sha256": sha256(Path(__file__).resolve()),
            "partition_summary_sha256": sha256(part_summary_path),
            "rows_by_role": {role: counts[role] for role in PARTITION_ROLE_IDS},
            "confirmation_rows_materialized": 0,
        }
        write_json(destination / "label_manifest.json", label)
        write_json(destination / "dataset_manifest.json", {
            "contract": contract, "splits": splits,
            "training_performed": False, "confirmation_rows_materialized": 0,
            "train_limit": args.train_limit, "selection_limit": args.selection_limit,
        })
        summary = {
            "stage": "grouped_train_selection_identity_row_materialization",
            "interpretation_limit": (
                "Only permitted train and checkpoint-selection rows were converted to Python "
                "from mixed corrected Parquet batches. Original corrected validator labels "
                "were copied only for those rows after factor-order checks. Confirmation "
                "rows remain absent. This does not itself train or evaluate a model."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "source_builder_sha256": sha256(original_builder_path),
            "partition_summary_sha256": sha256(part_summary_path),
            "interner_summary_sha256": sha256(interner_summary_path),
            "output_vocabulary_summary_sha256": sha256(vocab_summary_path),
            "source_parquet_sha256": sha256(source_path),
            "source_rows_scanned": scanned,
            "rows_by_role": {role: counts[role] for role in PARTITION_ROLE_IDS},
            "unexpressible_train_rows": counts["unexpressible_train"],
            "unexpressible_val_rows": counts["unexpressible_val"],
            "family_counts_by_split": {name: dict(value) for name, value in by_family.items()},
            "identity_contract_sha256": sha256(destination / "identity_contract.json"),
            "dataset_manifest_sha256": sha256(destination / "dataset_manifest.json"),
            "label_manifest_sha256": sha256(destination / "label_manifest.json"),
            "registry_sha256": sha256(registry_link),
            "splits": splits, "variant": args.variant,
            "smoke_only": bool(args.train_limit or args.selection_limit),
            "confirmation_rows_materialized": 0,
        }
        write_json(destination / "build_summary.json", summary)
        write_json(destination / "build_status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(destination / "build_summary.json"),
        })
        print(json.dumps({"status": "complete", "rows_by_role": summary["rows_by_role"],
                          "unexpressible_train_rows": summary["unexpressible_train_rows"]},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(destination / "build_status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--study-root", required=True)
    result.add_argument("--variant", required=True)
    result.add_argument("--train-limit", type=int, default=0)
    result.add_argument("--selection-limit", type=int, default=0)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
