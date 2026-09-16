#!/usr/bin/env python3
"""Regenerate the bounded identity dataset from authenticated semantic records.

This entry point never trains models. Each generation has its own interner,
rows, labels, cohort ledger, and graph contracts. Pilot runs are named separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/tmp/matplotlib"))
os.environ.setdefault("TMPDIR", str(ROOT / "data/tmp"))

import pyarrow as pa
import pyarrow.parquet as pq

from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SEMANTIC_COLUMNS, SLOT_NAMES
from modules.identity_pipeline import encode_record, intern_record, label_record, load_raw_registry, prepare_registry
from modules.identity_graph_audit import audit_identity_graph
from modules.semantic_identity import ROLE_NAMES, parse_raw_record, other_entity
from modules.reranker_eval import CandidateConstraintEvaluator

IMPORT = ROOT / "data/provenance/identity_v1"
AUDIT = IMPORT / "audits/decoder_verified_fix_2026-09-16"
FOLLOWUP = IMPORT / "audits/verified_train_vocab_followup_2026-09-16"
FEATURES = IMPORT / "data/interim/full_strat1m_minocc100/globalintencoder.txt"
REGISTRY = IMPORT / "data/interim/constraint_registry_full.parquet"
HIERARCHY = IMPORT / "deprecated/post-validator-conversation-2026-09-15/data/static/wikidata-p279-2018-07-01.v2.json"
RECORD_COLUMNS = tuple(dict.fromkeys(("source_index", "source_key", "source_file", "source_line", "parent_row",
                                    "split", "existing_sample", "edit_kind", "same_subject_property_replacement",
                                    "family", "R", *SEMANTIC_COLUMNS, *SLOT_NAMES)))
_CONTEXT = {}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def semantic_paths() -> list[Path]:
    manifest = json.loads((AUDIT / "semantic_manifest.json").read_text())
    return [AUDIT / "semantic_chunks" / Path(chunk["path"]).name for chunk in manifest["chunks"]]


def records(path: Path):
    file = pq.ParquetFile(path)
    columns = [name for name in RECORD_COLUMNS if name in file.schema_arrow.names]
    for batch in file.iter_batches(batch_size=2048, columns=columns):
        yield from batch.to_pylist()


def make_encoder(rows, destination: Path):
    encoder = IdentityEncoder.from_feature_file(FEATURES)
    registry = prepare_registry(encoder, load_raw_registry(REGISTRY))
    hierarchy = json.loads(HIERARCHY.read_text())
    for node in hierarchy["records"]:
        # Hierarchy schema v2 stores a mapping from class IDs to evidence records.
        encoder.encode(node, add_new=True)
    interned_rows = 0
    for row in rows:
        intern_record(encoder, row)
        interned_rows += 1
        if interned_rows % 100000 == 0:
            print(json.dumps({"interned_rows": interned_rows, "semantic_terms": len(encoder._encoding)}), flush=True)
    encoder.output_vocab_payload = json.loads((FOLLOWUP / "verified_train_vocab.json").read_text())
    encoder.freeze()
    destination.mkdir(parents=True, exist_ok=True)
    encoder.save(destination / "globalintencoder.txt")
    write_json(destination / "target_vocabs.json", encoder.output_vocab_payload)
    write_json(destination / "identity_contract.json", {
        "representation_version": 1, "grounding_version": 1,
        "validator_profile": "audited_v3_bounded", "validator_reference_revision": "018e2845de43bdb9480a1aa9a7791befb8b317ee",
        "input_features": encoder.input_feature_count, "semantic_terms": len(encoder._encoding),
        "source_rows_interned": interned_rows,
        "input_vocabulary_sha256": sha256(FEATURES), "output_vocabulary_sha256": sha256(FOLLOWUP / "verified_train_vocab.json"),
        "semantic_interner_sha256": sha256(destination / "globalintencoder.txt"),
        "registry_sha256": sha256(REGISTRY), "hierarchy_sha256": sha256(HIERARCHY),
        "evidence_policy": "bounded closed world on supplied role fact maps and explicit witness subjects",
        "unknown_input_feature": encoder.unknown_feature_id, "padding_and_absent_operation": 0,
        "unexpressible_historical_output_component": -1,
    })
    return encoder, registry


def make_evaluator(encoder):
    return CandidateConstraintEvaluator(str(REGISTRY), encoder=encoder, assume_complete=True,
                                        constraint_scope="local", use_encoded_ids=True,
                                        hierarchy_path=HIERARCHY, require_hierarchy=True)


def trace_raw(rows):
    by_file = {}
    for row in rows:
        by_file.setdefault(row["source_file"], {})[row["source_line"]] = row
    checked = 0
    for name, wanted in by_file.items():
        with gzip.open(ROOT / "data/raw/full" / name, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line_number not in wanted:
                    if line_number > max(wanted):
                        break
                    continue
                row = wanted[line_number]
                parsed = parse_raw_record(line.rstrip("\n").split("\t"), source_key=row["source_key"])
                assert parsed.roles == tuple(row[name] for name in ROLE_NAMES)
                assert parsed.six_slots() == tuple(row[name] for name in SLOT_NAMES)
                assert parsed.constraint_id == row["constraint_id"]
                assert parsed.described_owners == set(row["described_owners"])
                for prefix, owner in (("subject", parsed.roles[0]), ("object", parsed.roles[2]),
                                      ("other_entity", other_entity(parsed.roles))):
                    facts = parsed.facts_by_owner.get(owner, [])
                    assert [p for p,o in facts] == row[f"{prefix}_predicates"]
                    assert [o for p,o in facts] == row[f"{prefix}_objects"]
                checked += 1
    return checked


def graph_builder():
    spec = importlib.util.spec_from_file_location("identity_graph_builder", ROOT / "src/06_graph.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_graph(row, encoder, registry, representation, builder):
    graph_row = dict(row)
    if representation == "eswc_passive":
        graph_row["primary_factor_index"] = 0
    graph = builder.create_graph(graph_row, None, encoder, registry, encoding="node_id",
                                 constraint_representation=representation, include_debug_fields=False)
    audit_identity_graph(row, graph, encoder, registry, representation)
    # Configured models consume the non-flattened edge view. Its attributes
    # refer to predicate nodes and IdentityGraphData offsets them during batching.
    return graph


def row_schema(row):
    """Prevent an all-empty first batch from fixing a list column to null."""
    fields = []
    for name, value in row.items():
        if isinstance(value, list):
            if name.startswith("factor_checkable"):
                datatype = pa.list_(pa.bool_())
            elif name.startswith("factor_outcome"):
                datatype = pa.list_(pa.string())
            else:
                datatype = pa.list_(pa.int64())
        else:
            datatype = pa.array([value]).type
        fields.append(pa.field(name, datatype))
    return pa.schema(fields)


class RowWriter:
    def __init__(self, path):
        self.path, self.writer, self.schema, self.rows = path, None, None, 0
        self.temp = path.with_suffix(".tmp.parquet")
        self.buffer = []

    def add(self, row):
        self.buffer.append(row)
        if len(self.buffer) >= 512:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.schema = row_schema(self.buffer[0])
            self.writer = pq.ParquetWriter(self.temp, self.schema, compression="zstd")
        self.writer.write_table(pa.Table.from_pylist(self.buffer, schema=self.schema))
        self.rows += len(self.buffer)
        self.buffer.clear()

    def finish(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()
            self.temp.replace(self.path)
            return {"path": str(self.path.relative_to(ROOT)), "rows": self.rows,
                    "sha256": sha256(self.path), "size_bytes": self.path.stat().st_size}
        return None


def _label_chunk(path_string):
    started = time.monotonic()
    path = Path(path_string)
    ctx = _CONTEXT
    output = ctx["output"] / "labeled_chunks"
    output.mkdir(exist_ok=True)
    manifest_path = output / (path.stem + ".json")
    source_identity = {"semantic_sha256": ctx["source_hashes"][path.name],
                       "generation_contract": ctx["contract"]}
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        if cached["inputs"] == source_identity and all(
                sha256(ROOT / item["path"]) == item["sha256"] for item in cached["outputs"] if item):
            return cached
        raise ValueError(f"Existing chunk has incompatible inputs: {manifest_path}")
    ledger = RowWriter(output / (path.stem + ".outcomes.parquet"))
    selected = RowWriter(output / (path.stem + ".selected.parquet"))
    reference_file = AUDIT / "profile_chunks/audited_v3_bounded" / path.name
    references = pq.read_table(reference_file, columns=["source_index", "pre_outcome", "post_outcome"]).to_pydict()
    codes = {"satisfied": 0, "violated": 1, "unknown": 2}
    counts = Counter()
    for position, record in enumerate(records(path)):
        if not record["R"]:
            raise ValueError(f"Unsupported historical source shape: {record['source_key']}")
        row = encode_record(record, ctx["encoder"], ctx["vocabulary"], ctx["registry"])
        details = ctx["evaluator"].evaluate_historical(SimpleNamespace(**row),
                    primary_factor_index=0, factor_constraint_ids=[row["constraint_id"]])
        pre, post = details["pre_outcomes"][0], details["post_outcomes"][0]
        verified = pre == "violated" and post == "satisfied"
        core = verified and row["target_expressible"]
        index = row["source_index"]
        assert references["source_index"][position] == index
        changed = (codes[pre], codes[post]) != (references["pre_outcome"][position], references["post_outcome"][position])
        if row["target_expressible"] != bool(ctx["audit_expressible"][index]):
            raise ValueError(f"Frozen V1 coverage disagrees with the authenticated audit: {row['source_key']}")
        ledger.add({"source_index": index, "source_key": row["source_key"], "split": row["split"],
                    "parent_row": row["parent_row"], "existing_sample": row["existing_sample"],
                    "constraint_type": row["constraint_type"], "primary_pre_outcome": pre,
                    "primary_post_outcome": post, "verified_fix": verified, "target_expressible": row["target_expressible"],
                    "core_eligible": core, "historical_base_preserved": bool(details["focus_preserved"]),
                    "edit_kind": row["edit_kind"], "same_subject_property_replacement": row["same_subject_property_replacement"],
                    "edit_applicable": details["edit_applicable"], "changed_from_audit": changed,
                    "audited_pre_outcome": references["pre_outcome"][position],
                    "audited_post_outcome": references["post_outcome"][position]})
        counts["parent_rows"] += 1
        counts[f"transition:{pre}->{post}"] += 1
        counts[f"verified:{row['split']}"] += int(verified)
        counts[f"core:{row['split']}"] += int(core)
        counts["changed_from_audit"] += int(changed)
        if verified and (row["split"] != "train" or core):
            labeled = label_record(row, ctx["evaluator"])
            assert (labeled["primary_pre_outcome"], labeled["primary_post_outcome"]) == (pre, post)
            selected.add(labeled)
    assert counts["parent_rows"] == len(references["source_index"])
    result = {"inputs": source_identity, "outputs": [ledger.finish(), selected.finish()], "counts": dict(counts),
              "runtime_seconds": time.monotonic()-started, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write_json(manifest_path, result)
    return result


def label_all(args):
    encoder = IdentityEncoder.load(args.output / "globalintencoder.txt")
    registry = prepare_registry(encoder, load_raw_registry(REGISTRY))
    vocabulary = OutputVocabulary(encoder.output_vocab_payload, encoder)
    audit = pq.read_table(FOLLOWUP / "row_level_followup.parquet", columns=["source_index", "A_V1"]).to_pydict()
    if audit["source_index"] != list(range(len(audit["source_index"]))):
        raise ValueError("Follow-up rows are not in canonical source order")
    import_manifest = json.loads((IMPORT / "import_manifest.json").read_text())
    hashes = {Path(item["path"]).name: item["sha256"] for item in import_manifest["artifacts"].values()
              if "/semantic_chunks/" in item["path"]}
    from modules.semantics_provenance import expected_semantic_contracts
    code = {str(path.relative_to(ROOT)): sha256(path) for path in
            [ROOT / "scripts/build_identity_dataset.py", *(ROOT / "src/modules" / name for name in
             ("identity_encoding.py", "identity_pipeline.py", "semantic_identity.py", "evidence_state.py",
              "constraint_checkers.py", "constraint_identity.py", "reranker_eval.py", "class_hierarchy.py"))]}
    contract = {"identity": json.loads((args.output / "identity_contract.json").read_text()),
                "semantic_contracts": expected_semantic_contracts(), "code": code}
    _CONTEXT.update(encoder=encoder, registry=registry, vocabulary=vocabulary, evaluator=make_evaluator(encoder),
                    output=args.output, source_hashes=hashes, audit_expressible=audit["A_V1"], contract=contract)
    started, completed, total = time.monotonic(), [], Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        from concurrent.futures import as_completed
        futures = [pool.submit(_label_chunk, str(path)) for path in semantic_paths()]
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            total.update(result["counts"])
            print(json.dumps({"chunks_completed": len(completed), "rows": total["parent_rows"],
                              "changed_from_audit": total["changed_from_audit"],
                              "elapsed_seconds": round(time.monotonic()-started, 1)}), flush=True)
    report = {"contract": contract, "chunks": completed, "counts": dict(total),
              "runtime_seconds": time.monotonic()-started, "training_performed": False}
    write_json(args.output / "label_manifest.json", report)


def materialize(args):
    manifest = json.loads((args.output / "label_manifest.json").read_text())
    outputs = [item for chunk in manifest["chunks"] for item in chunk["outputs"] if item]
    selected = sorted((ROOT / item["path"] for item in outputs if item["path"].endswith(".selected.parquet")))
    writers = {split: RowWriter(args.output / f"df_{split}.parquet") for split in
               ("train", "val", "test", "val_unexpressible", "test_unexpressible")}
    for path in selected:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                split = row["split"] if row["core_eligible"] else row["split"] + "_unexpressible"
                writers[split].add(row)
    identities = {name: writer.finish() for name, writer in writers.items()}
    # Broader evaluation orders the same core rows first, then the unexpressible
    # stratum. Its graph manifests can reuse those exact graph shards.
    for split in ("val", "test"):
        writer = RowWriter(args.output / f"df_{split}_verified.parquet")
        for part in (split, split + "_unexpressible"):
            for batch in pq.ParquetFile(args.output / f"df_{part}.parquet").iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    writer.add(row)
        identities[split + "_verified"] = writer.finish()
    write_json(args.output / "dataset_manifest.json", {"contract": manifest["contract"], "splits": identities,
                "parent_counts": manifest["counts"], "sampling_performed": False, "training_performed": False})
    print(json.dumps({name: item["rows"] if item else 0 for name, item in identities.items()}), flush=True)


def _graph_chunk(task):
    import io
    import torch
    split, representation, shard_index, groups = task
    ctx = _CONTEXT
    from modules.data_encoders import graph_dataset_filename
    base = ctx["graph_output"] / graph_dataset_filename(split, "node_id", constraint_representation=representation)
    output = base.with_name(f"{base.stem}-shard{shard_index:06d}.pt.gz")
    manifest_path = output.with_suffix(output.suffix + ".json")
    expected = {"build_contract_sha256": ctx["build_hashes"][(split, representation)], "row_groups": groups}
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        if cached["inputs"] != expected or sha256(output) != cached["sha256"]:
            raise ValueError(f"Graph shard resume contract mismatch: {output}")
        return cached
    source = ctx["output"] / f"df_{split}.parquet"
    table = pq.ParquetFile(source).read_row_groups(groups)
    objects = [build_graph(row, ctx["encoder"], ctx["registry"], representation, ctx["builder"])
               for row in table.to_pylist()]
    if not objects:
        raise ValueError("Empty graph shard")
    stream = io.BytesIO()
    torch.save(objects, stream)
    compressed = gzip.compress(stream.getvalue(), compresslevel=1, mtime=0)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_bytes(compressed)
    temp.replace(output)
    result = {"inputs": expected, "path": str(output.relative_to(ROOT)), "sha256": sha256(output),
              "size_bytes": output.stat().st_size, "graph_count": len(objects), "shard_index": shard_index,
              "split": split, "constraint_representation": representation,
              "nodes": sum(g.num_nodes for g in objects), "edges": sum(g.num_edges for g in objects),
              "first_source_index": int(objects[0].source_index), "last_source_index": int(objects[-1].source_index)}
    write_json(manifest_path, result)
    return result


def graphs_all(args):
    import torch
    from modules.class_hierarchy import load_hierarchy_artifact
    from modules.data_encoders import graph_dataset_filename
    from modules.semantics_provenance import expected_semantic_contracts
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    encoder = IdentityEncoder.load(args.output / "globalintencoder.txt")
    registry = prepare_registry(encoder, load_raw_registry(REGISTRY))
    dataset = json.loads((args.output / "dataset_manifest.json").read_text())
    graph_output = (ROOT / "data/processed" / args.output.name).resolve()
    if not graph_output.is_relative_to(ROOT / "data/processed"):
        raise ValueError("Graph output escapes this checkout")
    graph_output.mkdir(parents=True, exist_ok=True)
    write_json(graph_output / "target_vocabs.json", encoder.output_vocab_payload)
    _, hierarchy = load_hierarchy_artifact(HIERARCHY)
    hierarchy_provenance = {**hierarchy.__dict__, "path": str(HIERARCHY.relative_to(ROOT))}
    provenance = {"semantic_contracts": expected_semantic_contracts(), "hierarchy": hierarchy_provenance,
                  "identity": dataset["contract"]["identity"],
                  "labels": {"path": str((args.output / "label_manifest.json").relative_to(ROOT)),
                             "sha256": sha256(args.output / "label_manifest.json")}}
    tasks, build_hashes = [], {}
    for split in ("train", "val", "test", "val_unexpressible", "test_unexpressible"):
        source = args.output / f"df_{split}.parquet"
        file = pq.ParquetFile(source)
        if sha256(source) != dataset["splits"][split]["sha256"]:
            raise ValueError(f"Dataset changed after materialization: {source}")
        for representation in ("eswc_passive", "factorized"):
            base = graph_output / graph_dataset_filename(split, "node_id", constraint_representation=representation)
            contract_path = base.with_suffix(base.suffix + ".build_contract.json")
            contract = {"schema_version": 3, "identity_representation_version": 1, "split": split,
                        "source_parquet": dataset["splits"][split], "validator_provenance": provenance,
                        "constraint_representation": representation, "encoding": "node_id", "compression": "gzip-1",
                        "graph_builder_sha256": sha256(ROOT / "src/06_graph.py"),
                        "graph_encoding_sha256": sha256(ROOT / "src/modules/data_encoders.py"),
                        "graph_audit_sha256": sha256(ROOT / "src/modules/identity_graph_audit.py"),
                        "pipeline_sha256": sha256(ROOT / "scripts/build_identity_dataset.py"),
                        "row_groups_per_shard": args.row_groups_per_shard}
            if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
                raise ValueError(f"Incompatible graph build already exists: {contract_path}")
            write_json(contract_path, contract)
            build_hashes[(split, representation)] = sha256(contract_path)
            for shard, start in enumerate(range(0, file.num_row_groups, args.row_groups_per_shard)):
                tasks.append((split, representation, shard, list(range(start, min(file.num_row_groups, start + args.row_groups_per_shard)))))
    _CONTEXT.update(encoder=encoder, registry=registry, output=args.output, graph_output=graph_output,
                    builder=graph_builder(), build_hashes=build_hashes)
    results, started = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        from concurrent.futures import as_completed
        futures = [pool.submit(_graph_chunk, task) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 20 == 0 or len(results) == len(tasks):
                print(json.dumps({"graph_shards": len(results), "total_shards": len(tasks),
                                  "elapsed_seconds": round(time.monotonic()-started, 1)}), flush=True)
    for split in dataset["splits"]:
        for representation in ("eswc_passive", "factorized"):
            parts = [split] if not split.endswith("_verified") else [split.removesuffix("_verified"), split.removesuffix("_verified") + "_unexpressible"]
            ordered = [entry for part in parts for entry in sorted(results, key=lambda r:r["shard_index"])
                       if entry["split"] == part and entry["constraint_representation"] == representation]
            base = graph_output / graph_dataset_filename(split, "node_id", constraint_representation=representation)
            contract_path = base.with_suffix(base.suffix + ".build_contract.json")
            if split.endswith("_verified"):
                write_json(contract_path, {"schema_version": 3, "identity_representation_version": 1,
                            "source_parquet": dataset["splits"][split], "validator_provenance": provenance,
                            "parts": parts, "constraint_representation": representation})
            count = sum(r["graph_count"] for r in ordered)
            if count != dataset["splits"][split]["rows"]:
                raise ValueError(f"Graph count differs from rows for {split}/{representation}")
            write_json(base.with_suffix(base.suffix + ".manifest.json"), {
                "schema_version": 3, "identity_representation_version": 1, "validator_semantics_version": 3,
                "validator_provenance": provenance, "split": split, "constraint_representation": representation,
                "persistence_profile": "research_safe", "sharded": True, "graph_count": count,
                "ordered_shards": ordered, "build_contract": {"path": str(contract_path.relative_to(ROOT)),
                                                               "sha256": sha256(contract_path)}})
    write_json(graph_output / "generation_manifest.json", {"dataset": str(args.output.relative_to(ROOT)),
                "shards": results, "runtime_seconds": time.monotonic()-started, "training_performed": False})


def pilot(args):
    import torch
    from torch_geometric.data import Batch
    started = time.monotonic()
    selected, counts = [], Counter()
    paths = semantic_paths()
    if args.sample_size:
        import numpy as np
        flags = pq.read_table(FOLLOWUP / "row_level_followup.parquet", columns=["F", "A_V1"])
        verified, expressible = (flags[name].to_numpy() for name in ("F", "A_V1"))
        splits = np.load(AUDIT / "source_to_split_code.npy", allow_pickle=False)
        eligible = np.flatnonzero(verified & (expressible | (splits != 0)))
        chosen = np.sort(np.random.default_rng(20260916).choice(eligible, size=min(args.sample_size, len(eligible)), replace=False))
        for path in paths:
            file = pq.ParquetFile(path)
            # Arrow applies the selected source IDs; no target expands a feature
            # or output vocabulary. This pilot changes execution scope only.
            subset = pq.read_table(path, columns=[name for name in RECORD_COLUMNS if name in file.schema_arrow.names],
                                   filters=[("source_index", "in", chosen.tolist())]).to_pylist()
            selected.extend(subset)
            counts.update(row["family"] for row in subset)
        paths = []
    for path in paths:
        source_family = path.name.split("constraint-corrections-", 1)[1].split(".tsv", 1)[0]
        needed = ["inverse", "symmetric"] if source_family == "inverse" else [source_family]
        if all(counts[family] >= args.rows_per_family for family in needed):
            continue
        for row in records(path):
            family = row["family"]
            if counts[family] < args.rows_per_family:
                selected.append(row)
                counts[family] += 1
            if all(counts[family] >= args.rows_per_family for family in needed):
                break
        if len(counts) == 10 and min(counts.values()) >= args.rows_per_family:
            break
    raw_checked = 0 if args.sample_size else trace_raw(selected)
    encoder, registry = make_encoder(selected, args.output)
    vocabulary = OutputVocabulary(encoder.output_vocab_payload, encoder)
    evaluator = make_evaluator(encoder)
    builder = graph_builder()
    stats, labeled, graphs = Counter(), [], {name: [] for name in ("eswc_passive", "factorized")}
    for record in selected:
        row = encode_record(record, encoder, vocabulary, registry)
        row = label_record(row, evaluator)
        labeled.append(row)
        stats[f'{row["constraint_type"]}:{row["primary_pre_outcome"]}->{row["primary_post_outcome"]}'] += 1
        if row["target_expressible"]:
            details = evaluator.evaluate_full(SimpleNamespace(**row), candidate_slots=[row[name] for name in SLOT_NAMES])
            assert details["post_outcomes"] == row["factor_outcome_post_gold"]
            assert details["pre_outcomes"] == row["factor_outcome_pre"]
        for representation in graphs:
            graph = build_graph(row, encoder, registry, representation, builder)
            assert graph.x.min() >= 0 and graph.x.max() < encoder.input_feature_count
            graphs[representation].append(graph)
    pq.write_table(pa.Table.from_pylist(labeled), args.output / "pilot_rows.parquet", compression="zstd")
    measurements = {}
    for representation, objects in graphs.items():
        # Verify index increments and save/reload through the actual PyG format.
        for start in range(0, len(objects), 4):
            batch = Batch.from_data_list(objects[start:start + 4])
            recovered = batch.to_data_list()
            for original, replay in zip(objects[start:start + 4], recovered):
                assert torch.equal(original.edge_index, replay.edge_index)
                assert torch.equal(original.factor_constraint_ids, replay.factor_constraint_ids)
                assert torch.equal(original.y, replay.y)
        target = args.output / f"pilot_{representation}.pt"
        torch.save(objects, target)
        loaded = torch.load(target, map_location="cpu", weights_only=False)
        assert len(loaded) == len(labeled)
        measurements[representation] = {"graphs": len(objects), "nodes": sum(g.num_nodes for g in objects),
                                        "edges": sum(g.num_edges for g in objects), "bytes": target.stat().st_size,
                                        "sha256": sha256(target)}

    # Exercise the final evaluation and persistence paths, including raw slots.
    # These are synthetic historical/no-op replay inputs, not model predictions.
    spec = importlib.util.spec_from_file_location("identity_pilot_eval", ROOT / "src/09_eval.py")
    evaluation = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluation
    spec.loader.exec_module(evaluation)
    rows = [SimpleNamespace(**row) for row in labeled]
    support = evaluation.GlobalMetricsSupport(rows=rows, evaluator=evaluator)
    predictions = torch.tensor([[row[name] for name in SLOT_NAMES] if row["target_expressible"] else [0]*6
                                for row in labeled], dtype=torch.long)
    postprocess, state = support.build_postprocess()
    final_metrics = evaluation.eval(None, graphs["factorized"], precomputed_predictions=predictions,
                                    postprocess=postprocess, fidelity_support=support, batch_size=4)
    from modules.evaluation_artifacts import build_predictions_frame, write_prediction_artifacts, load_and_validate_predictions
    frame = build_predictions_frame(predictions, rows=rows, kinds=[row["constraint_type"] for row in labeled],
                                    metric_instances=state["paper_metric_instances"])
    dataset_path = args.output / "pilot_rows.parquet"
    graph_paths = [args.output / "pilot_factorized.pt"]
    prediction_path, _, _ = write_prediction_artifacts(args.output / "historical_replay", frame,
        config_path=None, checkpoint_path=None, dataset_path=dataset_path, graph_paths=graph_paths,
        dataset_variant=args.output.name, hierarchy_identity=evaluator.hierarchy_identity)
    replay, _ = load_and_validate_predictions(prediction_path, rows=rows, dataset_path=dataset_path,
        graph_paths=graph_paths, dataset_variant=args.output.name, hierarchy_identity=evaluator.hierarchy_identity)
    assert torch.equal(replay, predictions)
    for index, row in enumerate(rows):
        details = evaluator.evaluate_full(row, candidate_slots=replay[index].tolist())
        assert details["post_checkable"] == state["paper_metric_instances"][index]["post_checkable"]
        assert details["post_satisfied"] == state["paper_metric_instances"][index]["post_satisfied"]
    write_json(args.output / "historical_replay/metrics.json", {"fidelity": final_metrics, "paper_metrics": state["paper_metrics"]})
    report = {"source_rows": len(selected), "raw_traces_checked": raw_checked, "family_rows": dict(counts),
              "transitions": dict(stats), "graphs": measurements, "runtime_seconds": time.monotonic()-started,
              "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "scope": "uniform selected-population resource pilot, seed 20260916" if args.sample_size else
                       "small end-to-end correctness pilot; not an unbiased resource estimate",
              "synthetic_replay_rows": len(rows), "model_predictions": False,
              "training_performed": False}
    write_json(args.output / "pilot_report.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "prepare", "label", "materialize", "graphs"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-per-family", type=int, default=4)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--row-groups-per-shard", type=int, default=2)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "data"):
        raise ValueError("Generation outputs must stay under this repository's data directory")
    if args.stage == "pilot":
        pilot(args)
    elif args.stage == "prepare":
        make_encoder((row for path in semantic_paths() for row in records(path)), args.output)
    elif args.stage == "label":
        label_all(args)
    elif args.stage == "materialize":
        materialize(args)
    elif args.stage == "graphs":
        graphs_all(args)


if __name__ == "__main__":
    main()
