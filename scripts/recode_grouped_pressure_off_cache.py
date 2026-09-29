#!/usr/bin/env python3
"""Re-extract pressure-off A1 features on a verified, fixed candidate cache.

The source cache supplies the ordered candidate pool and all symbolic labels.
This script never calls a validator or regenerates a candidate. It reloads the
same A1 graphs and the independently trained pressure-off parent, then replaces
only A1-model-dependent features. Train and val may have separate source roots;
run this once per split with the same output root.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

import torch
from torch_geometric.data import Batch


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = SCRIPT_ROOT if (SCRIPT_ROOT / "src").is_dir() else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from modules.candidates import score_candidates_from_logits
from modules.config import ModelConfig
from modules.inference_policy import InferencePolicy
from modules.study_sample import sample_split

import build_factor_consequence_cache as cache_builder


RECODED = frozenset({
    "a1_factor_states", "a1_graph", "factor_metadata", "candidate_edit",
    "a1_existing_post_logits", "a1_scores",
})
REQUIRED_FIXED = frozenset({
    "identity", "candidates", "candidate_sources", "candidate_pool_sha256",
    "b0_graph", "b0_scope_features", "b0_scores", "factor_definition_features",
    "factor_type", "factor_ids", "model_input_sha256", "factor_metadata_raw",
    "primary_factor_index", "pre_outcome", "candidate_outcome",
    "pre_applicable", "candidate_applicable", "edit_applicable",
    "base_preserved", "candidate_events", "candidate_fidelity",
    "candidate_unknown_reasons",
})


def stable_digest(value) -> str:
    """Hash nested cache fields without depending on pickle object layout."""
    digest = hashlib.sha256()

    def update(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0")
            digest.update(str(tensor.dtype).encode() + b"\0")
            digest.update(repr(tuple(tensor.shape)).encode() + b"\0")
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"list\0" if isinstance(item, list) else b"tuple\0")
            digest.update(struct.pack("<Q", len(item)))
            for child in item:
                update(child)
        elif item is None:
            digest.update(b"none\0")
        elif isinstance(item, bool):
            digest.update(b"true\0" if item else b"false\0")
        elif isinstance(item, int):
            digest.update(b"int\0" + str(item).encode() + b"\0")
        elif isinstance(item, float):
            digest.update(b"float\0" + struct.pack("<d", item))
        elif isinstance(item, str):
            encoded = item.encode()
            digest.update(b"str\0" + struct.pack("<Q", len(encoded)) + encoded)
        else:
            raise TypeError(f"Unsupported preserved cache field: {type(item)!r}")

    update(value)
    return digest.hexdigest()


def fixed_fields(row: dict) -> dict:
    if set(row) != RECODED | REQUIRED_FIXED:
        raise ValueError(f"Unexpected cache row fields: {sorted(set(row) ^ (RECODED | REQUIRED_FIXED))}")
    return {key: row[key] for key in sorted(REQUIRED_FIXED)}


def verified_source(source: Path, split: str) -> tuple[dict, dict, dict]:
    root_path = source / "manifest.json"
    split_path = source / split / "manifest.json"
    summary_path = source / split / "summary.json"
    root = json.loads(root_path.read_text())
    manifest = json.loads(split_path.read_text())
    summary = json.loads(summary_path.read_text())
    if (root.get("schema_version") != 1 or manifest.get("schema_version") != 1 or
            manifest.get("split") != split or summary.get("schema_version") != 1 or
            summary.get("split") != split or summary.get("status") != "complete" or
            manifest.get("cache_contract_sha256") != cache_builder.digest_json(root) or
            summary.get("manifest_sha256") != cache_builder.sha256_file(split_path)):
        raise ValueError("Incomplete or inconsistent source cache contract")
    position = 0
    chunks = summary.get("chunks", [])
    if not chunks or [item["path"] for item in chunks] != [
            path.name for path in sorted((source / split).glob("chunk-*.pt"))]:
        raise ValueError("Source chunk list differs from actual cache")
    for item in chunks:
        path = source / split / item["path"]
        receipt = json.loads(path.with_suffix(".json").read_text())
        actual = cache_builder.sha256_file(path)
        if (receipt.get("schema_version") != 1 or
                receipt.get("split_manifest_sha256") != cache_builder.digest_json(manifest) or
                receipt.get("begin") != position or
                receipt.get("end") != position + item["rows"] or
                receipt.get("bytes") != path.stat().st_size or
                receipt.get("sha256") != actual or item["sha256"] != actual):
            raise ValueError(f"Source chunk receipt mismatch: {path}")
        position = receipt["end"]
    if position != summary["rows"]:
        raise ValueError("Source row total mismatch")
    return root, manifest, summary


def matching_models(source_root: dict, on_dir: Path, off_dir: Path) -> tuple[ModelConfig, dict]:
    on_config_path = on_dir / "config.json"
    off_config_path = off_dir / "config.json"
    on_checkpoint = on_dir / "checkpoint.pth"
    off_checkpoint = off_dir / "checkpoint.pth"
    if source_root["parents"]["a1"] != {
            "config_sha256": cache_builder.sha256_file(on_config_path),
            "checkpoint_sha256": cache_builder.sha256_file(on_checkpoint)}:
        raise ValueError("Pressure-on A1 parent differs from source cache")
    on_cfg = json.loads(on_config_path.read_text())
    off_cfg = json.loads(off_config_path.read_text())
    on_model = ModelConfig.from_mapping(on_cfg["model_config"])
    off_model = ModelConfig.from_mapping(off_cfg["model_config"])
    left, right = on_model.to_dict(), off_model.to_dict()
    if left.pop("pressure_enabled") is not True or right.pop("pressure_enabled") is not False or left != right:
        raise ValueError("Pressure parents differ in more than the pressure pathway")
    if off_model.constraint_representation != "factorized":
        raise ValueError("Pressure-off parent is not factorized A1")
    receipt_path = off_dir / "training_complete.json"
    receipt = json.loads(receipt_path.read_text())
    for name in ("config.json", "checkpoint.pth"):
        path = off_dir / name
        artifact = receipt.get("artifacts", {}).get(name, {})
        if (receipt.get("status") != "complete" or
                artifact.get("sha256") != cache_builder.sha256_file(path) or
                artifact.get("size_bytes") != path.stat().st_size):
            raise ValueError(f"Incomplete pressure-off parent receipt: {name}")
    return off_model, {
        "config_sha256": cache_builder.sha256_file(off_config_path),
        "checkpoint_sha256": cache_builder.sha256_file(off_checkpoint),
    }


def derived_root(source_root: dict, source_path: Path, off_hashes: dict) -> dict:
    manifest = json.loads(json.dumps(source_root))
    manifest["parents"]["a1"] = off_hashes
    manifest["features"].update({
        "a1_factor_states": "Pressure-off parent typed factor executor states on the original A1 graph",
        "a1_graph": "Pressure-off parent graph embedding",
        "factor_metadata": "Pressure-off parent input embeddings on identical symbolic factor definitions",
        "candidate_edit": "Pressure-off parent ordered six-slot edit embedding for the fixed candidate pool",
        "a1_existing_post_logits": "Pressure-off parent post-head logits for the fixed candidate pool",
        "a1_scores": "Pressure-off parent proposal scores for the fixed candidate pool",
    })
    manifest["derived_cache"] = {
        "kind": "pressure_off_fixed_candidate_reextraction_v1",
        "source_root_manifest_sha256": cache_builder.sha256_file(source_path / "manifest.json"),
        "recoder_sha256": cache_builder.sha256_file(Path(__file__).resolve()),
        "candidate_pool_origin": "pressure-on A1/B0/deterministic proposals, fixed conditional comparison",
        "preserved_fields": sorted(REQUIRED_FIXED),
        "recomputed_fields": sorted(RECODED),
        "validators_reexecuted": False,
    }
    return manifest


def atomic_torch(path: Path, value) -> None:
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def recode_rows(rows: list[dict], graphs: list, model, device, policy,
                batch_size: int) -> tuple[list[dict], str]:
    if len(rows) != len(graphs):
        raise ValueError("Graph/cache row count differs")
    out_rows = []
    preserved = hashlib.sha256()
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            section = rows[offset:offset + batch_size]
            a_graphs = graphs[offset:offset + batch_size]
            batch = Batch.from_data_list(a_graphs).to(device)
            with policy.autocast(device):
                output = model.forward_for_evaluation(batch)
            logits = output["edit_logits"].float().cpu()
            for local, (row, graph) in enumerate(zip(section, a_graphs)):
                fixed = fixed_fields(row)
                before = stable_digest(fixed)
                expected_input = cache_builder.tensor_hash(
                    graph.x, graph.edge_index, graph.edge_type,
                    graph.edge_index_non_flattened, graph.edge_attr_non_flattened,
                    graph.role_flags, graph.factor_node_index, graph.factor_types)
                if (row["model_input_sha256"] != expected_input or
                        not torch.equal(row["factor_type"], graph.factor_types.cpu()) or
                        not torch.equal(row["factor_ids"], graph.factor_constraint_ids.cpu()) or
                        row["candidate_pool_sha256"] != cache_builder.digest_json(row["candidates"].tolist())):
                    raise ValueError("Cached row and A1 graph/candidate identity differ")
                start, end = batch.ptr[local:local + 2].tolist()
                node_states = output["node_emb"][start:end]
                single = Batch.from_data_list([graph]).to(device)
                with policy.autocast(device):
                    runtime = model._build_factor_scope_runtime(node_states, single)
                    if runtime is None:
                        raise ValueError("A1 factor runtime missing")
                    states, _ = model._run_per_type_factor_executors(runtime)
                    candidates = row["candidates"].to(device)
                    edit = model._gold_edit_representation(
                        candidates, torch.arange(len(candidates), device=device))
                    post = torch.stack([
                        model._run_per_type_post_heads(
                            states, runtime, edit[i:i + 1].expand(len(states), -1))
                        for i in range(len(candidates))])
                metadata, definitions = cache_builder.shared_metadata(graph, model)
                if definitions != row["factor_definition_features"]:
                    raise ValueError("Factor definition changed under pressure control")
                replacement = {
                    "a1_factor_states": states.float().cpu(),
                    "a1_graph": output["graph_emb"][local].float().cpu(),
                    "factor_metadata": metadata,
                    "candidate_edit": edit.float().cpu(),
                    "a1_existing_post_logits": post.float().cpu(),
                    "a1_scores": score_candidates_from_logits(logits[local], row["candidates"]),
                }
                if any(not bool(torch.isfinite(value).all()) for value in replacement.values()):
                    raise ValueError("Nonfinite pressure-off feature")
                derived = {**row, **replacement}
                if stable_digest(fixed_fields(derived)) != before:
                    raise ValueError("Pressure-off recoding changed a fixed field")
                out_rows.append(derived)
                preserved.update(bytes.fromhex(before))
    return out_rows, preserved.hexdigest()


def recode(args: argparse.Namespace) -> None:
    source = Path(args.source_cache).resolve()
    output = Path(args.output_dir).resolve()
    repository = Path(args.repository_root).resolve()
    on_dir = Path(args.on_a1_parent).resolve()
    off_dir = Path(args.off_a1_parent).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and derived cache directories must be distinct")
    source_root, source_split, source_summary = verified_source(source, args.split)
    os.chdir(repository)
    off_cfg, off_hashes = matching_models(source_root, on_dir, off_dir)
    manifest = derived_root(source_root, source, off_hashes)
    policy = InferencePolicy(source_split["inference"]["precision"],
                             source_split["inference"]["deterministic_requested"])
    policy.prepare_environment()
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    policy.configure(device)
    evaluation = cache_builder.load_module("pressure_off_eval", repository / "src/09_eval.py")
    model = evaluation.load_trained_model_for_eval(
        run_directory=off_dir, model_cfg=off_cfg, device=device).eval()
    if getattr(model, "_pressure_enabled", True):
        raise ValueError("Loaded pressure-off parent still has pressure enabled")
    graphs, sampled, sample_receipt = sample_split(
        repository, off_cfg, args.split, source_split["per_family"], source_split["seed"])
    sampled = [{key: value for key, value in row.items() if key != "gold_edit_slots"}
               for row in sampled]
    if (sample_receipt != source_split["samples"]["a1"] or
            cache_builder.digest_json(sampled) != source_split["row_identities_sha256"] or
            len(graphs) != source_summary["rows"]):
        raise ValueError("Pressure-off graph sample differs from source cache")
    split_dir = output / args.split
    if split_dir.exists() and not args.resume:
        raise FileExistsError(f"Derived split exists; pass --resume after inspecting it: {split_dir}")
    split_dir.mkdir(parents=True, exist_ok=True)
    cache_builder.ensure_manifest(output / "manifest.json", manifest)
    new_split = {**source_split,
        "cache_contract_sha256": cache_builder.digest_json(manifest),
        "derived_from_split_manifest_sha256": cache_builder.sha256_file(source / args.split / "manifest.json"),
        "derived_from_summary_sha256": cache_builder.sha256_file(source / args.split / "summary.json"),
        "reextraction_inference": policy.provenance(device, args.batch_size)}
    cache_builder.ensure_manifest(split_dir / "manifest.json", new_split)
    started = time.monotonic()
    receipts = []
    for item in source_summary["chunks"]:
        name = item["path"]
        source_path = source / args.split / name
        source_receipt = json.loads(source_path.with_suffix(".json").read_text())
        begin, end = source_receipt["begin"], source_receipt["end"]
        path = split_dir / name
        expected = {
            "schema_version": 1,
            "split_manifest_sha256": cache_builder.digest_json(new_split),
            "begin": begin, "end": end,
            "row_identities_sha256": source_receipt["row_identities_sha256"],
            "derived_from_chunk_sha256": item["sha256"],
        }
        if path.exists() or path.with_suffix(".json").exists():
            if not (path.exists() and path.with_suffix(".json").exists()):
                raise ValueError(f"Partial derived chunk: {path}")
            prior = json.loads(path.with_suffix(".json").read_text())
            if (any(prior.get(key) != value for key, value in expected.items()) or
                    prior.get("sha256") != cache_builder.sha256_file(path) or
                    prior.get("bytes") != path.stat().st_size):
                raise ValueError(f"Existing derived chunk differs: {path}")
            receipts.append({"path": name, "sha256": prior["sha256"], "rows": end - begin})
            print(json.dumps({"stage": "resume_verified", "split": args.split, "rows": end}), flush=True)
            continue
        payload = torch.load(source_path, map_location="cpu", weights_only=False)
        rows = payload.get("rows", [])
        if (payload.get("schema_version") != 1 or len(rows) != end - begin or
                cache_builder.digest_json([row["identity"] for row in rows]) !=
                source_receipt["row_identities_sha256"] or
                [row["identity"] for row in rows] != sampled[begin:end]):
            raise ValueError(f"Source payload rows differ: {source_path}")
        new_rows, fixed_digest = recode_rows(
            rows, graphs[begin:end], model, device, policy, args.batch_size)
        if cache_builder.summary_for_rows(new_rows) != source_receipt["summary"]:
            raise ValueError(f"Symbolic summary changed in derived cache: {name}")
        atomic_torch(path, {"schema_version": 1, "rows": new_rows})
        new_receipt = {**expected, "sha256": cache_builder.sha256_file(path),
            "bytes": path.stat().st_size, "summary": source_receipt["summary"],
            "fixed_fields_sha256": fixed_digest}
        cache_builder.atomic_json(path.with_suffix(".json"), new_receipt)
        receipts.append({"path": name, "sha256": new_receipt["sha256"], "rows": end - begin})
        print(json.dumps({"stage": "chunk_complete", "split": args.split,
                          "rows": end, "total": len(graphs),
                          "elapsed_seconds": time.monotonic() - started}), flush=True)
    summary = {**source_summary,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": cache_builder.sha256_file(split_dir / "manifest.json"),
        "chunks": receipts,
        "derived_from_summary_sha256": cache_builder.sha256_file(source / args.split / "summary.json"),
        "elapsed_seconds_this_invocation": time.monotonic() - started}
    summary_path = split_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text())
        if (prior.get("status") != "complete" or prior.get("chunks") != receipts or
                prior.get("manifest_sha256") != summary["manifest_sha256"] or
                prior.get("derived_from_summary_sha256") != summary["derived_from_summary_sha256"]):
            raise ValueError("Existing derived summary differs")
    else:
        cache_builder.atomic_json(summary_path, summary)
    print(json.dumps({"status": "complete", "split": args.split,
                      "rows": len(graphs), "output": str(output)}), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=str(ROOT))
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--on-a1-parent", required=True)
    parser.add_argument("--off-a1-parent", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("Batch size and CPU thread count must be positive")
    return args


if __name__ == "__main__":
    recode(parse_args())
