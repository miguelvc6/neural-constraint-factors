#!/usr/bin/env python3
"""Audit exact factor-scope overlaps in the verified training sample only.

This is a resource audit for choosing a future grouped holdout. Membership
uses graph wiring, never candidate or validator outcomes. Outcome counts are
training-only support diagnostics computed after membership is determined.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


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


def pair_key(left: str, right: str) -> str:
    return "|".join(sorted((left, right)))


def compact_training_row(row: dict) -> dict:
    """Retain identities and pair-specific outcomes without cached embeddings."""
    primary = int(row["primary_factor_index"])
    factor_ids = tuple(int(value) for value in row["factor_ids"].tolist())
    families = tuple(str(factor["constraint_type"]) for factor in row["factor_metadata_raw"])
    pre = row["pre_outcome"].tolist()
    outcomes = row["candidate_outcome"]
    applicable = row["edit_applicable"].bool().tolist()
    base_preserved = row["base_preserved"].bool().tolist()
    if len(factor_ids) != len(families) or len(pre) != len(families):
        raise ValueError("Cached factor identity/outcome length mismatch")
    if families[primary] != str(row["identity"]["constraint_type"]):
        raise ValueError("Primary family and row identity differ")
    primary_fixes = [
        candidate for candidate, (valid, base) in enumerate(zip(applicable, base_preserved))
        if valid and base and int(outcomes[candidate, primary]) == 1
    ]
    preserved, harmed = set(), set()
    for factor, prior in enumerate(pre):
        if factor == primary or int(prior) != 1:
            continue
        post = [int(outcomes[candidate, factor]) for candidate in primary_fixes]
        if 1 in post:
            preserved.add(factor)
        if any(value != 1 for value in post):
            harmed.add(factor)
    return {
        "source_key": str(row["identity"]["source_key"]),
        "primary": primary,
        "factor_ids": factor_ids,
        "families": families,
        "pre_satisfied": {factor for factor, value in enumerate(pre) if int(value) == 1},
        "preserved": preserved,
        "harmed": harmed,
        "primary_fixes": len(primary_fixes),
    }


def graph_scope_pairs(graph, cached: dict) -> dict:
    """Use exact factor-to-local-predicate edges (type 4), not family co-occurrence."""
    factor_nodes = tuple(int(value) for value in graph.factor_node_index.tolist())
    graph_ids = tuple(int(value) for value in graph.factor_constraint_ids.tolist())
    if graph_ids != cached["factor_ids"] or int(graph.primary_factor_index) != cached["primary"]:
        raise ValueError("Graph/cache factor identities or primary index differ")
    if str(graph.source_key) != cached["source_key"]:
        raise ValueError("Graph/cache source key differs")
    if str(graph.constraint_type) != cached["families"][cached["primary"]]:
        raise ValueError("Graph/cache primary family differs")
    focus_nodes = ((graph.role_flags & 2) != 0).nonzero(as_tuple=True)[0].tolist()
    if len(focus_nodes) != 1:
        raise ValueError(f"Expected one focus predicate node, found {len(focus_nodes)}")
    factor_position = {node: position for position, node in enumerate(factor_nodes)}
    if len(factor_position) != len(factor_nodes):
        raise ValueError("Duplicate factor nodes")
    by_predicate = defaultdict(set)
    mask = graph.edge_type == 4
    sources = graph.edge_index[0, mask].tolist()
    targets = graph.edge_index[1, mask].tolist()
    for source, target in zip(sources, targets):
        if source not in factor_position:
            raise ValueError("Scope edge starts at an unknown factor node")
        by_predicate[int(target)].add(factor_position[int(source)])
    families = cached["families"]
    any_overlap = set()
    for positions in by_predicate.values():
        names = sorted({families[position] for position in positions})
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                any_overlap.add(pair_key(names[left], names[right]))
    focus_positions = by_predicate.get(int(focus_nodes[0]), set())
    names = sorted({families[position] for position in focus_positions})
    focus_overlap = {
        pair_key(names[left], names[right])
        for left in range(len(names))
        for right in range(left + 1, len(names))
    }
    primary = cached["primary"]
    primary_focus = primary in focus_positions
    primary_secondary = defaultdict(set)
    if primary_focus:
        for factor in focus_positions:
            if factor != primary and families[factor] != families[primary]:
                primary_secondary[pair_key(families[primary], families[factor])].add(factor)
    return {
        "any_overlap": any_overlap,
        "focus_overlap": focus_overlap,
        "primary_focus": primary_focus,
        "primary_secondary": primary_secondary,
        "factors_with_scope": len({position for positions in by_predicate.values() for position in positions}),
    }


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    repository = Path(args.repository_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        probe = load_module("scoped_support_probe", source / "scripts/train_factor_consequence_probe.py")
        from modules.data_encoders import _torch_load_trusted

        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        compact = {}
        source_keys = set()
        for row in cache.rows("train"):
            identity = row["identity"]
            index = int(identity["split_row_index"])
            key = str(identity["source_key"])
            if index in compact or key in source_keys:
                raise ValueError("Duplicate training split index or source key")
            compact[index] = compact_training_row(row)
            source_keys.add(key)
        selected = sorted(compact)
        if not selected:
            raise ValueError("No selected training rows")

        variant = json.loads((study / "cache_train_v2/manifest.json").read_text())["dataset_variant"]
        graph_manifest_path = repository / "data/processed" / variant / "train_graph-node_id.pkl.manifest.json"
        graph_manifest = json.loads(graph_manifest_path.read_text())
        if graph_manifest.get("split") != "train" or graph_manifest.get("constraint_representation") != "factorized":
            raise ValueError("Expected corrected factorized training graph manifest")
        ordered = graph_manifest["ordered_shards"]
        if sum(int(item["graph_count"]) for item in ordered) != graph_manifest["graph_count"]:
            raise ValueError("Graph manifest count mismatch")
        counters = {name: Counter() for name in (
            "any_scope_overlap", "focus_scope_overlap", "primary_focus_overlap",
            "primary_focus_pre_satisfied", "primary_focus_with_primary_fix",
            "primary_focus_preserved", "primary_focus_harmed",
            "primary_focus_same_factor_contrast",
        )}
        totals = Counter()
        selected_shards = []
        start = 0
        for shard_number, entry in enumerate(ordered):
            count = int(entry["graph_count"])
            lower = bisect_left(selected, start)
            upper = bisect_left(selected, start + count)
            indices = selected[lower:upper]
            if indices:
                path = (repository / entry["path"]).resolve()
                if not path.is_relative_to(repository) or not path.is_file():
                    raise ValueError(f"Invalid training graph shard path: {path}")
                if path.stat().st_size != int(entry["size_bytes"]) or sha256(path) != entry["sha256"]:
                    raise ValueError(f"Training graph shard checksum mismatch: {path}")
                graphs = _torch_load_trusted(path)
                if not isinstance(graphs, list) or len(graphs) != count:
                    raise ValueError(f"Graph shard row count mismatch: {path}")
                selected_shards.append((entry["path"], entry["sha256"]))
                for index in indices:
                    cached = compact[index]
                    scoped = graph_scope_pairs(graphs[index - start], cached)
                    totals["graphs"] += 1
                    totals["factor_instances"] += len(cached["families"])
                    totals["factor_instances_with_predicate_scope"] += scoped["factors_with_scope"]
                    totals["primary_missing_focus_scope"] += int(not scoped["primary_focus"])
                    totals["graphs_with_any_scope_pair"] += int(bool(scoped["any_overlap"]))
                    totals["graphs_with_focus_scope_pair"] += int(bool(scoped["focus_overlap"]))
                    for pair in scoped["any_overlap"]:
                        counters["any_scope_overlap"][pair] += 1
                    for pair in scoped["focus_overlap"]:
                        counters["focus_scope_overlap"][pair] += 1
                    for pair, factors in scoped["primary_secondary"].items():
                        counters["primary_focus_overlap"][pair] += 1
                        if any(factor in cached["pre_satisfied"] for factor in factors):
                            counters["primary_focus_pre_satisfied"][pair] += 1
                        if cached["primary_fixes"]:
                            counters["primary_focus_with_primary_fix"][pair] += 1
                        if any(factor in cached["preserved"] for factor in factors):
                            counters["primary_focus_preserved"][pair] += 1
                        if any(factor in cached["harmed"] for factor in factors):
                            counters["primary_focus_harmed"][pair] += 1
                        if any(factor in cached["preserved"] and factor in cached["harmed"]
                               for factor in factors):
                            counters["primary_focus_same_factor_contrast"][pair] += 1
                del graphs
            start += count
            if (shard_number + 1) % 25 == 0:
                write_json(output / "status.json", {
                    "status": "running", "shards_seen": shard_number + 1,
                    "selected_shards_verified": len(selected_shards), "graphs": totals["graphs"],
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
        if totals["graphs"] != len(selected) or start != graph_manifest["graph_count"]:
            raise ValueError("Incomplete training graph/sample join")
        selected_shard_receipt = hashlib.sha256(
            "\n".join(f"{path}\t{digest}" for path, digest in selected_shards).encode()
        ).hexdigest()
        summary = {
            "stage": "training_sample_exact_factor_predicate_scope_support",
            "interpretation_limit": (
                "Scope overlap is shared graph-local predicate occurrence, not proof of "
                "causal interaction. The candidate contrast is pair-specific, base-preserving "
                "and training-only; it does not certify full safety or factual truth. "
                "No validation or test outcomes or source identities were used."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "train_root_manifest_sha256": cache.provenance["train_root_manifest_sha256"],
            "train_manifest_sha256": cache.provenance["train_manifest_sha256"],
            "train_source_keys_sha256": hashlib.sha256("\n".join(sorted(source_keys)).encode()).hexdigest(),
            "graph_manifest_sha256": sha256(graph_manifest_path),
            "selected_shards_verified": len(selected_shards),
            "selected_shards_path_hash_sha256": selected_shard_receipt,
            "totals": dict(totals),
            "pair_graph_counts": {name: dict(counter) for name, counter in counters.items()},
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json")
        })
        print(json.dumps({"status": "complete", "totals": dict(totals),
                          "top_focus_pairs": counters["focus_scope_overlap"].most_common(10)},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--study-root", required=True)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
