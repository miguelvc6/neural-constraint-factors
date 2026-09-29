#!/usr/bin/env python3
"""Build graph shards only for explicitly permitted grouped train/selection splits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import multiprocessing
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


def run(args: argparse.Namespace) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    repo = Path(args.repository_root).resolve()
    dataset_path = (repo / "data/interim" / args.variant).resolve()
    graph_output = (repo / "data/processed" / args.variant).resolve()
    if not dataset_path.is_relative_to(repo / "data/interim"):
        raise ValueError("Dataset path escapes repository")
    if not graph_output.is_relative_to(repo / "data/processed"):
        raise ValueError("Graph output escapes repository")
    splits = tuple(dict.fromkeys(args.splits.split(",")))
    representations = tuple(dict.fromkeys(args.representations.split(",")))
    if not splits or not set(splits).issubset({"train", "val", "val_verified"}):
        raise ValueError("Only grouped train and checkpoint-selection graph splits are allowed")
    if not representations or not set(representations).issubset({"eswc_passive", "factorized"}):
        raise ValueError("Unknown graph representation")
    if args.workers < 1 or args.row_groups_per_shard < 1:
        raise ValueError("Worker and shard sizes must be positive")
    graph_output.mkdir(parents=True, exist_ok=True)
    status_path = graph_output / "grouped_generation_status.json"
    write_json(status_path, {"status": "verifying", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        sys.path.insert(0, str(repo / "src"))
        original_path = repo / "scripts/build_identity_dataset.py"
        spec = importlib.util.spec_from_file_location("grouped_original_graph_builder", original_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load audited graph builder")
        builder = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = builder
        spec.loader.exec_module(builder)
        if builder.ROOT != repo:
            raise ValueError("Audited graph builder belongs to another repository")
        from modules.class_hierarchy import load_hierarchy_artifact
        from modules.data_encoders import graph_dataset_filename
        from modules.identity_encoding import IdentityEncoder, REPRESENTATION_VERSION
        from modules.identity_pipeline import load_raw_registry, prepare_registry
        from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
        from modules.semantics_provenance import expected_semantic_contracts

        torch.set_num_threads(1)
        pa.set_cpu_count(1)
        row_status = json.loads((dataset_path / "build_status.json").read_text())
        row_summary_path = dataset_path / "build_summary.json"
        if (row_status.get("status") != "complete"
                or row_status.get("summary_sha256") != sha256(row_summary_path)):
            raise ValueError("Grouped row materialization is incomplete or changed")
        row_summary = json.loads(row_summary_path.read_text())
        if row_summary["smoke_only"] and not args.allow_smoke:
            raise ValueError("Smoke-only rows require --allow-smoke")
        if row_summary["confirmation_rows_materialized"] != 0:
            raise ValueError("Grouped source includes confirmation rows")
        identity = builder.authenticated_identity(dataset_path)
        encoder = IdentityEncoder.load(dataset_path / "globalintencoder.txt")
        semantic_terms_before_registry = len(encoder._encoding)
        registry = prepare_registry(encoder, load_raw_registry(builder.REGISTRY))
        if len(encoder._encoding) != semantic_terms_before_registry:
            raise ValueError("Graph registry extended the frozen semantic interner")
        dataset = json.loads((dataset_path / "dataset_manifest.json").read_text())
        if dataset["contract"]["identity"] != identity:
            raise ValueError("Dataset and graph identity contracts differ")
        label_path = dataset_path / "label_manifest.json"
        if (sha256(label_path) != row_summary["label_manifest_sha256"]
                or sha256(dataset_path / "dataset_manifest.json") != row_summary["dataset_manifest_sha256"]):
            raise ValueError("Grouped dataset/label manifests changed")
        _, hierarchy = load_hierarchy_artifact(builder.HIERARCHY)
        hierarchy_provenance = {**hierarchy.__dict__, "path": str(builder.HIERARCHY.relative_to(repo))}
        provenance = {
            "semantic_contracts": expected_semantic_contracts(),
            "hierarchy": hierarchy_provenance,
            "identity": identity,
            "labels": {"path": str(label_path.relative_to(repo)), "sha256": sha256(label_path)},
        }
        builder.write_json(graph_output / "target_vocabs.json", encoder.output_vocab_payload)
        if json.loads((graph_output / "target_vocabs.json").read_text()) != json.loads(
                (dataset_path / "target_vocabs.json").read_text()):
            raise ValueError("Graph output class sets differ from grouped train-only fit")
        tasks, build_hashes, source_rows = [], {}, {}
        for split in splits:
            entry = dataset["splits"].get(split)
            if not entry or entry["rows"] < 1:
                raise ValueError(f"Grouped split is empty or absent: {split}")
            source = dataset_path / f"df_{split}.parquet"
            if entry["sha256"] != sha256(source):
                raise ValueError(f"Grouped split changed: {split}")
            source_rows[split] = entry["rows"]
            parquet = pq.ParquetFile(source)
            if parquet.metadata.num_rows != entry["rows"]:
                raise ValueError(f"Grouped Parquet row count differs: {split}")
            for representation in representations:
                base = graph_output / graph_dataset_filename(
                    split, "node_id", constraint_representation=representation
                )
                contract_path = base.with_suffix(base.suffix + ".build_contract.json")
                contract = {
                    "schema_version": 3,
                    "identity_representation_version": REPRESENTATION_VERSION,
                    "split": split,
                    "source_parquet": entry,
                    "validator_provenance": provenance,
                    "constraint_representation": representation,
                    "encoding": "node_id",
                    "compression": "gzip-1",
                    "graph_builder_sha256": sha256(repo / "src/06_graph.py"),
                    "graph_encoding_sha256": sha256(repo / "src/modules/data_encoders.py"),
                    "graph_audit_sha256": sha256(repo / "src/modules/identity_graph_audit.py"),
                    "pipeline_sha256": sha256(original_path),
                    "grouped_graph_driver_sha256": sha256(Path(__file__).resolve()),
                    "grouped_row_summary_sha256": sha256(row_summary_path),
                    "row_groups_per_shard": args.row_groups_per_shard,
                }
                if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
                    raise ValueError(f"Graph build contract changed: {contract_path}")
                builder.write_json(contract_path, contract)
                build_hashes[(split, representation)] = sha256(contract_path)
                for shard, start in enumerate(range(
                        0, parquet.num_row_groups, args.row_groups_per_shard)):
                    groups = list(range(start, min(parquet.num_row_groups,
                                                   start + args.row_groups_per_shard)))
                    tasks.append((split, representation, shard, groups))
        builder._CONTEXT.update(encoder=encoder, registry=registry, output=dataset_path,
                                graph_output=graph_output, builder=builder.graph_builder(),
                                build_hashes=build_hashes)
        started = time.monotonic()
        results = []
        write_json(status_path, {"status": "building", "tasks": len(tasks),
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            futures = [pool.submit(builder._graph_chunk, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 20 == 0 or len(results) == len(tasks):
                    write_json(status_path, {
                        "status": "building", "tasks_complete": len(results),
                        "tasks_total": len(tasks),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    })
        for split in splits:
            for representation in representations:
                ordered = sorted((item for item in results if item["split"] == split
                                  and item["constraint_representation"] == representation),
                                 key=lambda item: item["shard_index"])
                count = sum(item["graph_count"] for item in ordered)
                if count != source_rows[split]:
                    raise ValueError(f"Graph count differs from rows: {split}/{representation}")
                base = graph_output / graph_dataset_filename(
                    split, "node_id", constraint_representation=representation
                )
                contract_path = base.with_suffix(base.suffix + ".build_contract.json")
                builder.write_json(base.with_suffix(base.suffix + ".manifest.json"), {
                    "schema_version": 3,
                    "identity_representation_version": REPRESENTATION_VERSION,
                    "validator_semantics_version": VALIDATOR_SEMANTICS_VERSION,
                    "validator_provenance": provenance,
                    "split": split,
                    "constraint_representation": representation,
                    "persistence_profile": "research_safe",
                    "sharded": True,
                    "graph_count": count,
                    "ordered_shards": ordered,
                    "build_contract": {"path": str(contract_path.relative_to(repo)),
                                       "sha256": sha256(contract_path)},
                })
        summary = {
            "stage": "grouped_train_selection_graph_shards",
            "interpretation_limit": "No confirmation graph or semantic identity was constructed.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "row_summary_sha256": sha256(row_summary_path),
            "splits": source_rows,
            "representations": representations,
            "shards": len(results),
            "graph_counts": {split: source_rows[split] for split in splits},
            "runtime_seconds": time.monotonic() - started,
            "training_performed": False,
        }
        write_json(graph_output / "grouped_generation_summary.json", summary)
        write_json(status_path, {"status": "complete",
                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                 "summary_sha256": sha256(graph_output / "grouped_generation_summary.json")})
        print(json.dumps({"status": "complete", "shards": len(results),
                          "graph_counts": summary["graph_counts"]}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(status_path, {"status": "failed", "error_type": type(error).__name__,
                                 "error": str(error),
                                 "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--variant", required=True)
    result.add_argument("--splits", default="train,val")
    result.add_argument("--representations", default="eswc_passive,factorized")
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--row-groups-per-shard", type=int, default=2)
    result.add_argument("--allow-smoke", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
