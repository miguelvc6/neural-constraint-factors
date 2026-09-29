#!/usr/bin/env python3
"""Count conflicting symbolic labels for identical grouped probe inputs.

The cache builder reports within-chunk collisions. This receipt-bound audit
also detects conflicts across chunks and between training and validation.
It reads development caches only and never changes the frozen experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def example(row: dict, split: str, factor: int, candidate: int, label: int) -> dict:
    identity = row["identity"]
    return {"split": split, "source_key": identity["source_key"],
            "source_index": int(identity["source_index"]),
            "split_row_index": int(identity["split_row_index"]),
            "constraint_type": identity["constraint_type"],
            "factor_index": factor, "factor_id": int(row["factor_ids"][factor]),
            "factor_type": int(row["factor_type"][factor]),
            "primary": factor == int(row["primary_factor_index"]),
            "candidate": row["candidates"][candidate].tolist(),
            "outcome": label,
            "post_applicable": bool(row["candidate_applicable"][candidate, factor]),
            "unknown_reasons": row["candidate_unknown_reasons"][candidate][factor]}


def run(args: argparse.Namespace) -> None:
    source = Path(args.repository_root).resolve()
    cache_root = Path(args.cache_directory).resolve()
    output = Path(args.output).resolve()
    if not cache_root.is_relative_to(source) or not output.is_relative_to(source):
        raise ValueError("Cache and output must be inside the repository")
    if output.exists() or args.max_examples < 0:
        raise ValueError("Output must be new and max-examples nonnegative")
    sys.path.insert(0, str(source / "scripts"))
    from train_factor_consequence_probe import Cache

    cache = Cache(directory=cache_root)
    split_summaries = {}
    for split in ("train", "val"):
        path = cache_root / split / "summary.json"
        summary = json.loads(path.read_text())
        split_summaries[split] = {
            "summary_sha256": sha256(path), "rows": summary["rows"],
            "within_chunk_collision_keys":
                summary["exact_ordered_input_label_collisions_within_chunks"]}

    # A first streaming pass retains only input hashes. The second pass keeps
    # candidate/factor labels only for inputs that occur at least twice.
    input_counts = Counter()
    rows_by_split = Counter()
    for split in ("train", "val"):
        for row in cache.rows(split):
            input_counts[row["model_input_sha256"]] += 1
            rows_by_split[split] += 1
    if any(rows_by_split[split] != split_summaries[split]["rows"]
           for split in ("train", "val")):
        raise ValueError("Cache row iteration differs from completed summaries")
    repeated = {key for key, count in input_counts.items() if count > 1}
    observed = {}
    repeat_rows = Counter()
    for split in ("train", "val"):
        for row in cache.rows(split):
            input_hash = row["model_input_sha256"]
            if input_hash not in repeated:
                continue
            repeat_rows[split] += 1
            candidates = row["candidates"].tolist()
            outcomes = row["candidate_outcome"].tolist()
            for candidate, slots in enumerate(candidates):
                for factor, label in enumerate(outcomes[candidate]):
                    key = (input_hash, factor, tuple(slots))
                    record = observed.setdefault(key, {
                        "masks": {"train": 0, "val": 0},
                        "occurrences": Counter(), "examples": {}})
                    label = int(label)
                    record["masks"][split] |= 1 << label
                    record["occurrences"][split] += 1
                    record["examples"].setdefault((split, label),
                                                  example(row, split, factor, candidate, label))

    collision_scopes = Counter()
    collision_families = Counter()
    examples = []
    for (input_hash, factor, slots), record in sorted(observed.items()):
        train_mask, val_mask = record["masks"]["train"], record["masks"]["val"]
        if (train_mask | val_mask).bit_count() < 2:
            continue
        collision_scopes["all"] += 1
        if train_mask.bit_count() > 1:
            collision_scopes["within_train"] += 1
        if val_mask.bit_count() > 1:
            collision_scopes["within_val"] += 1
        if train_mask and val_mask and any(
            left != right for left in range(3) if train_mask & (1 << left)
            for right in range(3) if val_mask & (1 << right)):
            collision_scopes["across_splits"] += 1
        family = next(iter(record["examples"].values()))["constraint_type"]
        collision_families[family] += 1
        if len(examples) < args.max_examples:
            examples.append({"model_input_sha256": input_hash,
                             "factor_index": factor, "candidate": list(slots),
                             "label_masks": record["masks"],
                             "occurrences": dict(record["occurrences"]),
                             "examples": [value for _, value in
                                          sorted(record["examples"].items())]})

    result = {"status": "complete", "stage": "grouped_cache_input_collision_audit",
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
              "source_sha256": sha256(Path(__file__).resolve()),
              "cache_directory": str(cache_root.relative_to(source)),
              "cache_provenance": cache.provenance,
              "split_summaries": split_summaries,
              "rows_by_split": dict(rows_by_split),
              "distinct_graph_inputs": len(input_counts),
              "repeated_graph_inputs": len(repeated),
              "rows_with_repeated_graph_input": dict(repeat_rows),
              "candidate_factor_keys_on_repeated_inputs": len(observed),
              "conflicting_label_keys": dict(collision_scopes),
              "conflicting_label_families": dict(collision_families),
              "collision_examples": examples,
              "interpretation_limit": "Exact ordered saved graph-input equality only. This is not a graph-isomorphism or semantic-sufficiency proof; symbolic outcomes use lossless semantic IDs that may be aliased in neural features."}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": dict(rows_by_split),
                      "repeated_graph_inputs": len(repeated),
                      "conflicting_label_keys": dict(collision_scopes)},
                     sort_keys=True), flush=True)


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--cache-directory", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--max-examples", type=int, default=20)
    return result.parse_args()


if __name__ == "__main__":
    run(parser())
