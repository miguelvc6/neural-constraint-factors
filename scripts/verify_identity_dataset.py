#!/usr/bin/env python3
"""Reconcile the full identity generation and install authenticated runtime inputs.

No models are trained. Every row/shard is checked; audit counts are observations,
not conditions that override recomputed semantic outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from build_identity_dataset import (ROOT, IMPORT, AUDIT, FOLLOWUP, REGISTRY, HIERARCHY,
    IdentityEncoder, OutputVocabulary, SLOT_NAMES, ROLE_NAMES, SEMANTIC_COLUMNS, REPRESENTATION_VERSION,
    load_raw_registry, prepare_registry, records, semantic_paths, sha256, write_json)


_ROW_CONTEXT = {}


def read_rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        yield from batch.to_pylist()


def check_artifact(item):
    path = (ROOT / item["path"]).resolve()
    assert path.is_relative_to(ROOT) and path.is_file(), path
    assert path.stat().st_size == item["size_bytes"] and sha256(path) == item["sha256"], path
    return path


def install_runtime_inputs(dataset):
    contract = json.loads((dataset / "identity_contract.json").read_text())
    result = []
    for source, target, key in (
        (REGISTRY, ROOT / "data/interim" / f"constraint_registry_{dataset.name}.parquet", "registry_sha256"),
        (HIERARCHY, ROOT / "data/static/wikidata-p279-2018-07-01.v2.json", "hierarchy_sha256"),
    ):
        assert target.resolve().is_relative_to(ROOT / "data")
        assert sha256(source) == contract[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha256(target) == contract[key], f"Incompatible runtime input: {target}"
        else:
            shutil.copyfile(source, target)
        assert sha256(target) == contract[key]
        result.append({"path": str(target.relative_to(ROOT)), "sha256": contract[key]})
    return result


def verify_selected_chunk(item):
    encoder, vocabulary = _ROW_CONTEXT["encoder"], _ROW_CONTEXT["vocabulary"]
    verified, core = _ROW_CONTEXT["verified"], _ROW_CONTEXT["core"]
    path = ROOT / item["path"]
    source_name = path.name.removesuffix(".selected.parquet")
    source_path = _ROW_CONTEXT["source_paths"][source_name]
    assert sha256(source_path) == _ROW_CONTEXT["source_hashes"][source_name]
    source = iter(records(source_path))
    raw = next(source)
    support, balances, checked = Counter(), defaultdict(Counter), 0
    for row in read_rows(path):
        index = row["source_index"]
        while raw["source_index"] < index:
            raw = next(source)
        assert raw["source_index"] == index and raw["source_key"] == row["source_key"]
        assert verified[index] and (row["split"] != "train" or core[index])
        for column in SEMANTIC_COLUMNS:
            if column not in raw or column in ("constraint_predicates", "constraint_objects", "local_constraint_ids_focus", "factor_constraint_ids"):
                continue
            value = row[column]
            decoded = [encoder.decode(v) for v in value] if isinstance(value, list) else encoder.decode(value)
            assert decoded == raw[column], (row["source_key"], column)
        roles = [row[name] for name in ROLE_NAMES]
        history = tuple(row["historical_" + name] for name in SLOT_NAMES)
        assert [encoder.decode(value) for value in history] == [raw[name] for name in SLOT_NAMES]
        targets = [row[name] for name in SLOT_NAMES]
        if row["target_expressible"]:
            grounded = vocabulary.ground(targets, roles)
            assert grounded.fully_grounded and grounded.semantic_slots == history
        else:
            assert -1 in targets and row["split"] != "train"
        assert row["factor_constraint_ids"] == row["local_constraint_ids"]
        primary = row["primary_factor_index"]
        ids = row["factor_constraint_ids"]
        assert ids[primary] == row["constraint_id"] and len(ids) == len(set(ids))
        for state, suffix in (("pre", "pre"), ("post", "post_gold")):
            outcomes = row["factor_outcome_" + suffix]
            checkable = row["factor_checkable_" + suffix]
            satisfied = row["factor_satisfied_" + suffix]
            assert len(outcomes) == len(ids) == len(checkable) == len(satisfied)
            assert outcomes[primary] == ("violated" if state == "pre" else "satisfied")
            for position, (outcome, c, s) in enumerate(zip(outcomes, checkable, satisfied)):
                assert c == (outcome != "unknown") and bool(s) == (outcome == "satisfied")
                role = "primary" if position == primary else "secondary"
                balances[row["split"] + ":" + role + ":" + state][outcome] += 1
        if row["split"] == "train":
            for slot, target in enumerate(targets):
                if target and target not in vocabulary.roles:
                    support[("predicate" if slot in (1, 4) else "entity", target)] += 1
        checked += 1
    assert checked == item["rows"]
    return checked, support, balances


def verify_rows(dataset, workers=8):
    started = time.monotonic()
    pa.set_cpu_count(1)
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    labels = json.loads((dataset / "label_manifest.json").read_text())
    code_sources = {}
    for name, expected_hash in labels["contract"]["code"].items():
        source = ROOT / name
        if sha256(source) != expected_hash:
            source = dataset / "source_snapshots" / expected_hash / name
        assert source.is_file() and sha256(source) == expected_hash, f"Missing executed label code: {name}"
        code_sources[name] = str(source.relative_to(ROOT))
    identity = manifest["contract"]["identity"]
    assert identity == json.loads((dataset / "identity_contract.json").read_text())
    assert sha256(dataset / "globalintencoder.txt") == identity["semantic_interner_sha256"]
    encoder = IdentityEncoder.load(dataset / "globalintencoder.txt")
    vocabulary = OutputVocabulary(encoder.output_vocab_payload, encoder)
    registry = prepare_registry(encoder, load_raw_registry(REGISTRY))
    assert len(encoder._encoding) == identity["semantic_terms"]
    assert encoder.input_feature_count == 98873 and encoder.unknown_feature_id == 98872
    reference = pq.read_table(FOLLOWUP / "row_level_followup.parquet", columns=["F", "A_V1"])
    audit_verified, audit_expressible = (reference[name].to_numpy() for name in ("F", "A_V1"))
    total = len(audit_verified)
    assert total == identity["source_rows_interned"]
    split_codes = np.load(AUDIT / "source_to_split_code.npy", allow_pickle=False)
    seen = np.zeros(total, dtype=bool)
    core, verified = np.zeros(total, dtype=bool), np.zeros(total, dtype=bool)
    parent = Counter()
    family, action, split, transitions = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter()
    family_split, action_split = defaultdict(Counter), defaultdict(Counter)
    changes = []
    outputs = [item for chunk in labels["chunks"] for item in chunk["outputs"] if item]
    for item in outputs:
        path = check_artifact(item)
        if not path.name.endswith(".outcomes.parquet"):
            continue
        count = 0
        for row in read_rows(path):
            count += 1
            index = row["source_index"]
            assert 0 <= index < total and not seen[index]
            seen[index] = True
            assert row["split"] == ("train", "val", "test")[split_codes[index]]
            pre, post = row["primary_pre_outcome"], row["primary_post_outcome"]
            assert row["verified_fix"] == (pre == "violated" and post == "satisfied")
            assert row["core_eligible"] == (row["verified_fix"] and row["target_expressible"])
            # The output policy is refitted after corrected primary verification;
            # old V1 membership is a comparison, never an acceptance condition.
            parent["expressibility_changed_from_audit"] += int(row["target_expressible"] != audit_expressible[index])
            core[index], verified[index] = row["core_eligible"], row["verified_fix"]
            parent["rows"] += 1
            parent["previously_sampled" if row["existing_sample"] else "previously_discarded"] += 1
            parent["primary_pre_violated"] += pre == "violated"
            parent["verified_fix"] += row["verified_fix"]
            parent["core"] += row["core_eligible"]
            parent["outcomes_changed_from_audit"] += row["changed_from_audit"]
            parent["membership_changed_from_audit"] += int(row["verified_fix"] != audit_verified[index])
            transitions[pre + "->" + post] += 1
            for bucket in (family[row["constraint_type"]], action[row["edit_kind"]], split[row["split"]],
                           family_split[row["split"] + ":" + row["constraint_type"]],
                           action_split[row["split"] + ":" + row["edit_kind"]]):
                bucket["parent"] += 1
                bucket["verified"] += row["verified_fix"]
                bucket["core"] += row["core_eligible"]
                bucket["verified_base_preserving"] += row["verified_fix"] and row["historical_base_preserved"]
                bucket["core_base_preserving"] += row["core_eligible"] and row["historical_base_preserved"]
                bucket["verified_replacement"] += row["verified_fix"] and row["same_subject_property_replacement"]
                bucket["core_replacement"] += row["core_eligible"] and row["same_subject_property_replacement"]
            if row["changed_from_audit"]:
                changes.append(row)
        assert count == item["rows"]
    assert seen.all() and parent["rows"] == total

    # Check each selected row against authenticated lossless source fields.
    source_paths = {path.stem: path for path in semantic_paths(dataset)}
    source_hashes = {Path(chunk["outputs"][0]["path"]).name.removesuffix(".outcomes.parquet"):
                     chunk["inputs"]["semantic_sha256"] for chunk in labels["chunks"]}
    _ROW_CONTEXT.update(encoder=encoder, vocabulary=vocabulary, verified=verified, core=core,
                        source_paths=source_paths, source_hashes=source_hashes)
    support, balances = Counter(), defaultdict(Counter)
    checked = 0
    selected = [item for item in outputs if item["path"].endswith(".selected.parquet")]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(verify_selected_chunk, item) for item in selected]):
            count, chunk_support, chunk_balances = future.result()
            checked += count
            support.update(chunk_support)
            for key, values in chunk_balances.items():
                balances[key].update(values)
            print(json.dumps({"selected_rows_verified": checked}), flush=True)

    split_identities, membership = {}, {}
    for name, item in manifest["splits"].items():
        path = check_artifact(item)
        indices = pq.read_table(path, columns=["source_index"])["source_index"].to_numpy()
        assert len(indices) == item["rows"] and len(np.unique(indices)) == len(indices)
        base = name.split("_", 1)[0]
        expected = split_codes == ("train", "val", "test").index(base)
        expected &= verified if name.endswith("_verified") else verified & ~core if name.endswith("_unexpressible") else core
        assert np.array_equal(np.sort(indices), np.flatnonzero(expected)), name
        split_identities[name] = {"rows": len(indices), "sha256": item["sha256"]}
        membership[name] = indices
    for base in ("val", "test"):
        assert np.array_equal(membership[base + "_verified"], np.concatenate((membership[base], membership[base + "_unexpressible"])))
    assert checked == sum(split_identities[name]["rows"] for name in ("train", "val_verified", "test_verified"))
    histogram = Counter()
    for kind, payload_key in (("entity", "entity_constant_classes"), ("predicate", "predicate_constant_classes")):
        for constant in vocabulary.payload[payload_key]:
            count = support[(kind, constant["encoder_id"])]
            histogram["0" if count == 0 else "1-9" if count < 10 else "10-99" if count < 100 else ">=100"] += 1
    report = {"status": "passed", "identity_contract": identity, "parent": dict(parent), "transitions": dict(transitions),
        "by_family": {k: dict(v) for k,v in family.items()}, "by_action": {k: dict(v) for k,v in action.items()},
        "by_split": {k: dict(v) for k,v in split.items()}, "splits": split_identities,
        "by_family_and_split": {k: dict(v) for k,v in family_split.items()},
        "by_action_and_split": {k: dict(v) for k,v in action_split.items()},
        "selected_raw_rows_verified": checked, "output_constant_support": dict(histogram),
        "primary_secondary_label_balance": {k: dict(v) for k,v in balances.items()},
        "changes_from_audit": changes, "runtime_inputs": install_runtime_inputs(dataset),
        "executed_label_code": code_sources,
        "dataset_manifest_sha256": sha256(dataset / "dataset_manifest.json"),
        "verifier_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.monotonic()-started, "sampling_performed": False, "training_performed": False}
    write_json(ROOT / "reports/identity_dataset_statistics.json", report)
    write_json(dataset / "row_verification.json", report)
    return report


def verify_graph_shard(task):
    import torch
    from modules.data_encoders import _torch_load_trusted
    torch.set_num_threads(1)
    dataset, item, input_features = task
    path = check_artifact(item)
    contract_path = path.with_suffix(path.suffix + ".json")
    local = json.loads(contract_path.read_text())
    assert local == item
    columns = ["source_index", "source_key", "constraint_id", "subject", "predicate", "object",
               "factor_constraint_ids", "primary_factor_index", "factor_checkable_pre", "factor_satisfied_pre",
               "factor_checkable_post_gold", "factor_satisfied_post_gold", *SLOT_NAMES]
    rows = pq.ParquetFile(dataset / f"df_{item['split']}.parquet").read_row_groups(item["inputs"]["row_groups"], columns=columns).to_pylist()
    graphs = _torch_load_trusted(path)
    assert len(graphs) == len(rows) == item["graph_count"]
    for row, graph in zip(rows, graphs):
        assert graph.representation_version == REPRESENTATION_VERSION and graph.source_key == row["source_key"]
        assert int(graph.source_index) == row["source_index"]
        assert int(graph.shape_id) == row["constraint_id"]
        assert graph.focus_triple.tolist() == [row[name] for name in ("subject", "predicate", "object")]
        assert graph.y.tolist() == [[row[name] for name in SLOT_NAMES]]
        assert int(graph.x.min()) >= 0 and int(graph.x.max()) < input_features
        assert int(graph.edge_index.min()) >= 0 and int(graph.edge_index.max()) < graph.num_nodes
        assert int(graph.edge_index_non_flattened.min()) >= 0 and int(graph.edge_index_non_flattened.max()) < graph.num_nodes
        assert int(graph.edge_attr_non_flattened.min()) >= 0 and int(graph.edge_attr_non_flattened.max()) < graph.num_nodes
        if item["constraint_representation"] == "factorized":
            for name in ("factor_constraint_ids", "factor_checkable_pre", "factor_satisfied_pre", "factor_checkable_post_gold", "factor_satisfied_post_gold"):
                assert getattr(graph, name).tolist() == row[name]
            assert int(graph.primary_factor_index) == row["primary_factor_index"]
        else:
            assert graph.factor_constraint_ids.tolist() == [row["constraint_id"]]
            assert int(graph.primary_factor_index) == 0
    assert sum(g.num_nodes for g in graphs) == item["nodes"]
    assert sum(g.num_edges for g in graphs) == item["edges"]
    return item


def verify_graphs(dataset, workers):
    from modules.data_encoders import graph_dataset_filename, discover_graph_artifacts
    from modules.semantics_provenance import validate_graph_semantics
    started = time.monotonic()
    output = ROOT / "data/processed" / dataset.name
    generation = json.loads((output / "generation_manifest.json").read_text())
    rows = json.loads((dataset / "dataset_manifest.json").read_text())
    assert generation["dataset"] == str(dataset.relative_to(ROOT))
    by_path = {item["path"]: item for item in generation["shards"]}
    assert len(by_path) == len(generation["shards"]), "Duplicate stored graph shards"
    code = {name: sha256(ROOT / path) for name, path in {
        "graph_builder_sha256": "src/06_graph.py",
        "graph_encoding_sha256": "src/modules/data_encoders.py",
        "graph_audit_sha256": "src/modules/identity_graph_audit.py",
        "pipeline_sha256": "scripts/build_identity_dataset.py",
    }.items()}
    views, covered = {}, set()
    for split, row_item in rows["splits"].items():
        check_artifact(row_item)
        parts = [split] if not split.endswith("_verified") else [split.removesuffix("_verified"), split.removesuffix("_verified") + "_unexpressible"]
        for representation in ("eswc_passive", "factorized"):
            base = output / graph_dataset_filename(split, "node_id", constraint_representation=representation)
            validate_graph_semantics([base])
            manifest = json.loads(base.with_suffix(base.suffix + ".manifest.json").read_text())
            assert manifest["split"] == split and manifest["constraint_representation"] == representation
            provenance = manifest["validator_provenance"]
            assert provenance["identity"] == rows["contract"]["identity"]
            assert provenance["labels"]["sha256"] == sha256(dataset / "label_manifest.json")
            contract_path = ROOT / manifest["build_contract"]["path"]
            contract = json.loads(contract_path.read_text())
            assert contract["source_parquet"] == row_item
            if not split.endswith("_verified"):
                assert all(contract[name] == expected for name, expected in code.items())
            ordered = manifest["ordered_shards"]
            assert all(item == by_path[item["path"]] for item in ordered)
            expected_order = []
            for part in parts:
                part_items = sorted((item for item in generation["shards"]
                                     if item["split"] == part and item["constraint_representation"] == representation),
                                    key=lambda item: item["shard_index"])
                assert [item["shard_index"] for item in part_items] == list(range(len(part_items)))
                groups = [group for item in part_items for group in item["inputs"]["row_groups"]]
                assert groups == list(range(pq.ParquetFile(dataset / f"df_{part}.parquet").num_row_groups))
                part_base = output / graph_dataset_filename(part, "node_id", constraint_representation=representation)
                contract_hash = sha256(part_base.with_suffix(part_base.suffix + ".build_contract.json"))
                assert all(item["inputs"]["build_contract_sha256"] == contract_hash for item in part_items)
                expected_order.extend(part_items)
            assert ordered == expected_order
            artifacts = discover_graph_artifacts(base)
            assert [entry.path for entry in artifacts] == [ROOT / item["path"] for item in ordered]
            assert sum(item["graph_count"] for item in ordered) == row_item["rows"]
            covered.update(item["path"] for item in ordered)
            views[split + ":" + representation] = row_item["rows"]
    assert covered == set(by_path)
    tasks = [(dataset, item, rows["contract"]["identity"]["input_features"]) for item in generation["shards"]]
    count, summaries = 0, defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(verify_graph_shard, task) for task in tasks]
        for future in as_completed(futures):
            item = future.result()
            bucket = summaries[item["split"] + ":" + item["constraint_representation"]]
            for key in ("graph_count", "nodes", "edges", "size_bytes"):
                bucket[key] += item[key]
            count += 1
            if count % 100 == 0 or count == len(tasks):
                print(json.dumps({"persisted_graph_shards_verified": count, "total": len(tasks)}), flush=True)
    result = {"status": "passed", "shards_verified": count, "stored": {k: dict(v) for k,v in summaries.items()},
        "views": views, "executed_graph_code": code,
        "dataset_manifest_sha256": sha256(dataset / "dataset_manifest.json"),
        "generation_manifest_sha256": sha256(output / "generation_manifest.json"),
        "verifier_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.monotonic()-started, "training_performed": False}
    write_json(output / "verification.json", result)
    write_json(ROOT / "reports/identity_graph_verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/interim/bounded_identity_v2_minocc100")
    parser.add_argument("--stage", choices=("rows", "graphs", "runtime", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    assert args.dataset.is_relative_to(ROOT / "data/interim")
    if args.stage in ("rows", "all"):
        report = verify_rows(args.dataset, args.workers)
        print(json.dumps({"parent": report["parent"], "splits": report["splits"], "constant_support": report["output_constant_support"]}), flush=True)
    if args.stage == "runtime":
        print(json.dumps(install_runtime_inputs(args.dataset)), flush=True)
    if args.stage in ("graphs", "all"):
        print(json.dumps(verify_graphs(args.dataset, args.workers)), flush=True)


if __name__ == "__main__":
    main()
