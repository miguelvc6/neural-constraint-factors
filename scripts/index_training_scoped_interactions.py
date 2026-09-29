#!/usr/bin/env python3
"""Index label-blind factor-scope interactions across corrected training graphs.

The row-aligned bitmaps let a later, predeclared grouped partition be built
without rescanning graphs or using validator outcomes. The source is the
original corrected training graph/parquet pair only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys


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


def save_array(path: Path, value) -> None:
    import numpy as np

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def family_type_map(parquet) -> dict[str, int]:
    mapping = {}
    reverse = {}
    for batch in parquet.iter_batches(
        batch_size=4096, columns=["constraint_type", "factor_types", "primary_factor_index"]
    ):
        columns = batch.to_pydict()
        for family, factors, primary in zip(
            columns["constraint_type"], columns["factor_types"], columns["primary_factor_index"]
        ):
            primary = int(primary)
            if not factors or primary < 0 or primary >= len(factors):
                raise ValueError("Invalid factor type vector or primary index")
            type_id = int(factors[primary])
            if family in mapping and mapping[family] != type_id:
                raise ValueError(f"Family {family} has inconsistent type IDs")
            if type_id in reverse and reverse[type_id] != family:
                raise ValueError(f"Type ID {type_id} maps to multiple families")
            mapping[family] = type_id
            reverse[type_id] = family
    if len(mapping) < 2:
        raise ValueError("Training data has too few factor families")
    return mapping


def graph_masks(graph, *, type_to_name: dict[int, str],
                pair_bit: dict[tuple[str, str], int]) -> tuple[int, int, int]:
    """Return any-scope, focus-scope and primary-focus family-pair bits."""
    factor_nodes = tuple(int(value) for value in graph.factor_node_index.tolist())
    factor_types = tuple(int(value) for value in graph.factor_types.tolist())
    if len(factor_nodes) != len(factor_types) or len(set(factor_nodes)) != len(factor_nodes):
        raise ValueError("Invalid factor nodes/types")
    families = [type_to_name[type_id] for type_id in factor_types]
    factor_position = {node: position for position, node in enumerate(factor_nodes)}
    focus = ((graph.role_flags & 2) != 0).nonzero(as_tuple=True)[0].tolist()
    if len(focus) != 1:
        raise ValueError("Expected one focus predicate node")
    by_predicate = defaultdict(set)
    mask = graph.edge_type == 4
    for source, target in zip(
        graph.edge_index[0, mask].tolist(), graph.edge_index[1, mask].tolist()
    ):
        if source not in factor_position:
            raise ValueError("Scope edge starts at unknown factor node")
        by_predicate[int(target)].add(factor_position[int(source)])
    any_bits = 0
    for factors in by_predicate.values():
        names = sorted({families[position] for position in factors})
        for pair in itertools.combinations(names, 2):
            any_bits |= pair_bit[pair]
    focus_factors = by_predicate.get(int(focus[0]), set())
    focus_names = sorted({families[position] for position in focus_factors})
    focus_bits = 0
    for pair in itertools.combinations(focus_names, 2):
        focus_bits |= pair_bit[pair]
    primary = int(graph.primary_factor_index)
    if primary < 0 or primary >= len(families):
        raise ValueError("Invalid primary factor index")
    primary_bits = 0
    if primary in focus_factors:
        for family in focus_names:
            if family != families[primary]:
                primary_bits |= pair_bit[tuple(sorted((family, families[primary])))]
    if focus_bits & ~any_bits or primary_bits & ~focus_bits:
        raise AssertionError("Focus interaction is absent from broader scope")
    return any_bits, focus_bits, primary_bits


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        sys.path.insert(0, str(repository / "src"))
        from modules.data_encoders import _torch_load_trusted

        interim = repository / "data/interim" / args.dataset_variant
        processed = repository / "data/processed" / args.dataset_variant
        parquet_path = interim / "df_train.parquet"
        graph_manifest_path = processed / "train_graph-node_id.pkl.manifest.json"
        parquet = pq.ParquetFile(parquet_path)
        manifest = json.loads(graph_manifest_path.read_text())
        if (manifest.get("split") != "train"
                or manifest.get("constraint_representation") != "factorized"
                or manifest.get("graph_count") != parquet.metadata.num_rows):
            raise ValueError("Training graph/parquet population or representation differs")
        family_to_type = family_type_map(parquet)
        type_to_family = {value: key for key, value in family_to_type.items()}
        pairs = list(itertools.combinations(sorted(family_to_type), 2))
        if len(pairs) > 64:
            raise ValueError("More than 64 family pairs require a wider bitmap")
        bit_by_pair = {pair: 1 << index for index, pair in enumerate(pairs)}
        count = int(manifest["graph_count"])
        any_bitmap = np.zeros(count, dtype=np.uint64)
        focus_bitmap = np.zeros(count, dtype=np.uint64)
        primary_bitmap = np.zeros(count, dtype=np.uint64)
        pair_counts = {name: Counter() for name in ("any", "focus", "primary_focus")}
        verified_shards = []
        offset = 0
        for shard_number, entry in enumerate(manifest["ordered_shards"]):
            shard_count = int(entry["graph_count"])
            path = (repository / entry["path"]).resolve()
            if not path.is_relative_to(repository) or not path.is_file():
                raise ValueError(f"Invalid graph shard path: {path}")
            if path.stat().st_size != int(entry["size_bytes"]) or sha256(path) != entry["sha256"]:
                raise ValueError(f"Graph shard checksum mismatch: {path}")
            groups = entry["inputs"]["row_groups"]
            source = parquet.read_row_groups(
                groups,
                columns=["source_key", "constraint_type", "factor_types",
                         "primary_factor_index", "subject", "predicate", "object"],
            ).to_pylist()
            graphs = _torch_load_trusted(path)
            if len(source) != shard_count or not isinstance(graphs, list) or len(graphs) != shard_count:
                raise ValueError("Shard and source row counts differ")
            for local_index, (row, graph) in enumerate(zip(source, graphs)):
                index = offset + local_index
                if (str(graph.source_key) != row["source_key"]
                        or str(graph.constraint_type) != row["constraint_type"]
                        or int(graph.primary_factor_index) != int(row["primary_factor_index"])
                        or graph.factor_types.tolist() != row["factor_types"]
                        or graph.focus_triple.tolist() !=
                            [int(row["subject"]), int(row["predicate"]), int(row["object"])]):
                    raise ValueError(f"Graph/parquet identity mismatch at train index {index}")
                any_bits, focus_bits, primary_bits = graph_masks(
                    graph, type_to_name=type_to_family, pair_bit=bit_by_pair
                )
                any_bitmap[index] = any_bits
                focus_bitmap[index] = focus_bits
                primary_bitmap[index] = primary_bits
                for name, bits in (
                    ("any", any_bits), ("focus", focus_bits), ("primary_focus", primary_bits)
                ):
                    for pair in pairs:
                        if bits & bit_by_pair[pair]:
                            pair_counts[name]["|".join(pair)] += 1
            verified_shards.append((entry["path"], entry["sha256"]))
            offset += shard_count
            del graphs, source
            if (shard_number + 1) % 25 == 0:
                write_json(output / "status.json", {
                    "status": "running", "shards_verified": shard_number + 1,
                    "rows_indexed": offset, "updated_at": datetime.now(timezone.utc).isoformat()
                })
        if offset != count:
            raise ValueError("Incomplete graph census")
        save_array(output / "any_scope_pair_bits.npy", any_bitmap)
        save_array(output / "focus_scope_pair_bits.npy", focus_bitmap)
        save_array(output / "primary_focus_pair_bits.npy", primary_bitmap)
        summary = {
            "stage": "full_corrected_training_structural_scope_index_only",
            "interpretation_limit": (
                "Membership is based on exact graph-local predicate wiring, not validator "
                "outcomes or a proof of causal interaction. This is an index for designing "
                "a future training-origin grouped holdout; no validation/test rows or "
                "candidate outcomes were read."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "train_parquet_sha256": sha256(parquet_path),
            "graph_manifest_sha256": sha256(graph_manifest_path),
            "rows": count,
            "family_to_type_id": family_to_type,
            "pair_order": ["|".join(pair) for pair in pairs],
            "pair_counts": {name: dict(counter) for name, counter in pair_counts.items()},
            "shards_verified": len(verified_shards),
            "verified_shard_list_sha256": hashlib.sha256(
                "\n".join(f"{path}\t{digest}" for path, digest in verified_shards).encode()
            ).hexdigest(),
            "bitmaps": {
                name: {"sha256": sha256(output / name)}
                for name in ("any_scope_pair_bits.npy", "focus_scope_pair_bits.npy",
                             "primary_focus_pair_bits.npy")
            },
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json")
        })
        print(json.dumps({"status": "complete", "rows": count,
                          "top_focus_pairs": pair_counts["focus"].most_common(10)},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--dataset-variant", default="bounded_identity_v2_minocc100")
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
