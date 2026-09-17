#!/usr/bin/env python3
"""Compare stored v1/v2 labels on common selected source rows, without replay.

Each generation is authenticated before reading. Registry constraint identities
are decoded independently from its trusted local interner; integer equality
across generations is never assumed. Verified evaluation files concatenate core
and unexpressible strata. Their separately checked sorted streams are merged
before joining generations, so changes in V1 expressibility cannot hide a common
row. Memory is bounded by Parquet batches plus the registry identity maps; only
one full interner pickle is loaded at a time and then released.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import heapq
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Iterable, Iterator, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pyarrow as pa
import pyarrow.parquet as pq

from modules.semantic_identity import canonical_term


SPLITS = ("train", "val_verified", "test_verified")
OUTCOMES = {"satisfied", "violated", "unknown"}
COLUMNS = ("source_index", "source_key", "constraint_id", "constraint_type", "core_eligible",
           "factor_constraint_ids", "factor_outcome_pre", "factor_outcome_post_gold")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_identity_map(dataset: Path, registry_path: Path | None = None):
    contract = json.loads((dataset / "identity_contract.json").read_text())
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    if manifest["contract"]["identity"] != contract:
        raise ValueError(f"Dataset identity manifests disagree: {dataset}")
    interner = dataset / "globalintencoder.txt"
    if sha256(interner) != contract["semantic_interner_sha256"]:
        raise ValueError(f"Unauthenticated semantic interner: {interner}")
    registry = registry_path or dataset.parent / f"constraint_registry_{dataset.name}.parquet"
    if not registry.exists() and registry_path is None:
        registry = ROOT / "data/provenance/identity_v1/data/interim/constraint_registry_full.parquet"
    if sha256(registry) != contract["registry_sha256"]:
        raise ValueError(f"Unauthenticated registry: {registry}")
    raw = pq.read_table(registry, columns=["registry_json"])["registry_json"][0].as_py()
    raw = json.loads(raw) if isinstance(raw, str) else raw
    families = {canonical_term(key): value.get("constraint_family", "unsupported") for key, value in raw.items()}
    # These are trusted, checksummed local generation artifacts. Loading the
    # plain payload read-only permits v1 without relaxing production v2 loaders.
    with interner.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("identity_encoder_version") not in (1, 2):
        raise ValueError(f"Unexpected audited interner format: {interner}")
    state = payload["state"]
    encoded, decoded = state["_encoding"], state["_decoding"]
    terms = {}
    for term in families:
        index = encoded.get(term)
        if index is None or decoded[index] != term:
            raise ValueError(f"Constraint identity absent or non-bijective: {term}")
        terms[int(index)] = term
    if len(terms) != len(families):
        raise ValueError("Registry definitions share a semantic identity")
    metadata = {"dataset": str(dataset), "representation_version": contract["representation_version"],
                "semantic_interner_sha256": contract["semantic_interner_sha256"],
                "registry_path": str(registry), "registry_sha256": contract["registry_sha256"],
                "constraint_identities_decoded": len(terms), "dataset_manifest_sha256": sha256(dataset / "dataset_manifest.json")}
    del state, encoded, decoded, payload, raw
    gc.collect()
    return terms, families, manifest, metadata


def _stratum_rows(path: Path, eligible: bool | None) -> Iterator[dict]:
    file = pq.ParquetFile(path)
    groups = list(range(file.num_row_groups))
    if eligible is not None:
        column = file.schema.names.index("core_eligible")
        groups = [group for group in groups if not (
            (stats := file.metadata.row_group(group).column(column).statistics)
            and stats.has_min_max and stats.min == stats.max and bool(stats.min) != eligible)]
    previous = -1
    for batch in file.iter_batches(batch_size=1024, row_groups=groups, columns=list(COLUMNS), use_threads=False):
        for row in batch.to_pylist():
            if eligible is not None and bool(row["core_eligible"]) != eligible:
                continue
            index = int(row["source_index"])
            if index <= previous:
                raise ValueError(f"Source rows are not strictly ordered within stratum {eligible}: {path}, {index} <= {previous}")
            previous = index
            yield row


def selected_rows(path: Path, *, split: str, expected_rows: int) -> Iterator[dict]:
    streams = (_stratum_rows(path, True), _stratum_rows(path, False)) if split.endswith("_verified") else (_stratum_rows(path, None),)
    previous, count = -1, 0
    for row in heapq.merge(*streams, key=lambda value: int(value["source_index"])):
        index = int(row["source_index"])
        if index <= previous:
            raise ValueError(f"Duplicate source index across strata: {path}: {index}")
        previous = index
        count += 1
        yield row
    if count != expected_rows:
        raise ValueError(f"Incomplete selected-row scan: {path}: {count} != {expected_rows}")


def row_labels(row: Mapping, terms: Mapping[int, str]):
    ids = row["factor_constraint_ids"]
    pre, post = row["factor_outcome_pre"], row["factor_outcome_post_gold"]
    if len(ids) != len(pre) or len(ids) != len(post) or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid selected label vector: {row['source_key']}")
    primary = terms[int(row["constraint_id"])]
    if ids.count(row["constraint_id"]) != 1:
        raise ValueError(f"Primary not unique in label vector: {row['source_key']}")
    labels = {}
    for index, before, after in zip(ids, pre, post):
        if before not in OUTCOMES or after not in OUTCOMES:
            raise ValueError(f"Invalid three-valued label: {row['source_key']}")
        labels[terms[int(index)]] = (before, after)
    return primary, labels.pop(primary), labels


def _transition_summary(counter: Counter) -> dict:
    transitions = {f"{before}->{after}": int(counter[(before, after)])
                   for before in sorted(OUTCOMES) for after in sorted(OUTCOMES)}
    return {"matched_checks": sum(counter.values()),
            "changed_checks": sum(count for (before, after), count in counter.items() if before != after),
            "transitions": transitions}


def compare_rows(old_rows: Iterable[Mapping], new_rows: Iterable[Mapping], *, old_terms, new_terms, families):
    row_counts = Counter({key: 0 for key in ("old", "new", "common", "added", "removed",
        "common_with_changed_primary_label", "common_with_changed_secondary_label",
        "common_with_changed_secondary_selection", "common_with_changed_expressibility")})
    vector_counts = Counter({key: 0 for key in ("matched_secondary_definitions", "secondary_definitions_added_on_common_rows",
        "secondary_definitions_removed_on_common_rows", "secondary_definitions_on_added_rows", "secondary_definitions_on_removed_rows")})
    transitions = {state: Counter() for state in ("pre", "post")}
    by_family = {state: defaultdict(Counter) for state in ("pre", "post")}
    changed_primary_families = Counter()
    unmatched_primary_families = {kind: Counter() for kind in ("added", "removed")}
    expressibility = Counter()
    examples = {kind: [] for kind in ("secondary_label_changes", "secondary_selection_changes", "added_rows", "removed_rows")}
    old_iterator, new_iterator = iter(old_rows), iter(new_rows)
    old, new = next(old_iterator, None), next(new_iterator, None)
    while old is not None or new is not None:
        if new is None or (old is not None and old["source_index"] < new["source_index"]):
            primary, _, labels = row_labels(old, old_terms)
            row_counts["old"] += 1
            row_counts["removed"] += 1
            vector_counts["secondary_definitions_on_removed_rows"] += len(labels)
            unmatched_primary_families["removed"][families[primary]] += 1
            if len(examples["removed_rows"]) < 30:
                examples["removed_rows"].append({"source_index": old["source_index"], "source_key": old["source_key"], "primary_family": families[primary]})
            old = next(old_iterator, None)
            continue
        if old is None or new["source_index"] < old["source_index"]:
            primary, _, labels = row_labels(new, new_terms)
            row_counts["new"] += 1
            row_counts["added"] += 1
            vector_counts["secondary_definitions_on_added_rows"] += len(labels)
            unmatched_primary_families["added"][families[primary]] += 1
            if len(examples["added_rows"]) < 30:
                examples["added_rows"].append({"source_index": new["source_index"], "source_key": new["source_key"], "primary_family": families[primary]})
            new = next(new_iterator, None)
            continue
        if old["source_key"] != new["source_key"]:
            raise ValueError(f"Source index {old['source_index']} has different keys across generations")
        old_primary, old_primary_labels, old_labels = row_labels(old, old_terms)
        new_primary, new_primary_labels, new_labels = row_labels(new, new_terms)
        if old_primary != new_primary:
            raise ValueError(f"Primary constraint identity changed: {old['source_key']}")
        row_counts.update(("old", "new", "common"))
        row_counts["common_with_changed_primary_label"] += old_primary_labels != new_primary_labels
        eligible_before, eligible_after = bool(old["core_eligible"]), bool(new["core_eligible"])
        expressibility[f"{eligible_before}->{eligible_after}"] += 1
        row_counts["common_with_changed_expressibility"] += eligible_before != eligible_after
        common = old_labels.keys() & new_labels.keys()
        added, removed = new_labels.keys() - old_labels.keys(), old_labels.keys() - new_labels.keys()
        vector_counts["matched_secondary_definitions"] += len(common)
        vector_counts["secondary_definitions_added_on_common_rows"] += len(added)
        vector_counts["secondary_definitions_removed_on_common_rows"] += len(removed)
        selection_changed = bool(added or removed)
        row_counts["common_with_changed_secondary_selection"] += selection_changed
        if selection_changed and len(examples["secondary_selection_changes"]) < 30:
            examples["secondary_selection_changes"].append({"source_key": old["source_key"], "added": sorted(added), "removed": sorted(removed)})
        changed = []
        for constraint in sorted(common):
            family = families[constraint]
            before, after = old_labels[constraint], new_labels[constraint]
            for position, state in enumerate(("pre", "post")):
                pair = before[position], after[position]
                transitions[state][pair] += 1
                by_family[state][family][pair] += 1
            if before != after:
                changed.append({"constraint": constraint, "family": family,
                                "old_pre": before[0], "new_pre": after[0], "old_post": before[1], "new_post": after[1]})
        if changed:
            row_counts["common_with_changed_secondary_label"] += 1
            changed_primary_families[families[old_primary]] += 1
            if len(examples["secondary_label_changes"]) < 30:
                examples["secondary_label_changes"].append({"source_index": old["source_index"], "source_key": old["source_key"],
                    "primary_family": families[old_primary], "changes": changed})
        old, new = next(old_iterator, None), next(new_iterator, None)
    return {"rows": dict(row_counts), "secondary_vectors": dict(vector_counts),
        "secondary_outcomes": {state: {**_transition_summary(transitions[state]),
            "by_constraint_family": {family: _transition_summary(counter) for family, counter in sorted(by_family[state].items())}}
            for state in ("pre", "post")},
        "common_row_expressibility_transitions": dict(expressibility),
        "changed_secondary_rows_by_primary_family": dict(changed_primary_families),
        "unmatched_rows_by_primary_family": {kind: dict(counter) for kind, counter in unmatched_primary_families.items()},
        "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=ROOT / "data/interim/bounded_identity_v1_minocc100")
    parser.add_argument("--new", type=Path, default=ROOT / "data/interim/bounded_identity_v2_minocc100")
    parser.add_argument("--old-registry", type=Path)
    parser.add_argument("--new-registry", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("secondary_label_impact.json"))
    args = parser.parse_args()
    old_dataset, new_dataset = args.old.resolve(), args.new.resolve()
    # Refuse partial materializations before paying the cost of decoding interners.
    for dataset in (old_dataset, new_dataset):
        for name in ("dataset_manifest.json", *(f"df_{split}.parquet" for split in SPLITS)):
            if not (dataset / name).is_file():
                raise FileNotFoundError(f"Complete materialization required: {dataset / name}")
    pa.set_cpu_count(1)
    started = time.monotonic()
    old_terms, old_families, old_manifest, old_metadata = load_identity_map(old_dataset, args.old_registry)
    new_terms, new_families, new_manifest, new_metadata = load_identity_map(new_dataset, args.new_registry)
    if old_families != new_families:
        raise ValueError("Registry constraint identities/families differ; a definition-change study is required")
    result = {"scope": "stored secondary labels on common selected source rows; no symbolic reevaluation",
        "cohorts": list(SPLITS), "old_generation": old_metadata, "new_generation": new_metadata,
        "script_sha256": sha256(Path(__file__)), "splits": {}}
    for split in SPLITS:
        paths = [dataset / f"df_{split}.parquet" for dataset in (old_dataset, new_dataset)]
        manifests = [old_manifest, new_manifest]
        streams = []
        artifacts = []
        for path, manifest in zip(paths, manifests):
            entry = manifest["splits"][split]
            digest = sha256(path)
            if digest != entry["sha256"]:
                raise ValueError(f"Unauthenticated selected rows: {path}")
            streams.append(selected_rows(path, split=split, expected_rows=int(entry["rows"])))
            artifacts.append({"path": str(path), "sha256": digest, "rows": entry["rows"]})
        comparison = compare_rows(*streams, old_terms=old_terms, new_terms=new_terms, families=old_families)
        result["splits"][split] = {"artifacts": artifacts, **comparison}
        print(json.dumps({"split": split, "rows": comparison["rows"],
                          "secondary_changed": {state: comparison["secondary_outcomes"][state]["changed_checks"] for state in ("pre", "post")}}), flush=True)
    row_fields = next(iter(result["splits"].values()))["rows"]
    result["total_rows"] = {name: sum(item["rows"][name] for item in result["splits"].values()) for name in row_fields}
    result["total_secondary_outcomes"] = {}
    for state in ("pre", "post"):
        pooled, pooled_families = Counter(), defaultdict(Counter)
        for split_result in result["splits"].values():
            labels = split_result["secondary_outcomes"][state]
            pooled.update({tuple(key.split("->")): value for key, value in labels["transitions"].items()})
            for family, item in labels["by_constraint_family"].items():
                pooled_families[family].update({tuple(key.split("->")): value for key, value in item["transitions"].items()})
        result["total_secondary_outcomes"][state] = {**_transition_summary(pooled),
            "by_constraint_family": {family: _transition_summary(counter) for family, counter in sorted(pooled_families.items())}}
    result["runtime_seconds"] = time.monotonic() - started
    write_json(args.output, result)


if __name__ == "__main__":
    main()
