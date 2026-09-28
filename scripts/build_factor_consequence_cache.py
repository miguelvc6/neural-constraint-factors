#!/usr/bin/env python3
"""Cache frozen, shared-pool candidate/constraint probes; never select with labels.

Run separately for original train and val partitions. Chunk receipts permit safe
restart. Targets and symbolic diagnostics are deliberately separate from features.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SCHEMA_VERSION = 1
OUTCOMES = {"violated": 0, "satisfied": 1, "unknown": 2}


def jsonable(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(jsonable(v) for v in value)
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if hasattr(value, "value"):
        return value.value
    return value


def digest_json(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(jsonable(payload), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def ensure_manifest(path, payload):
    if Path(path).exists():
        if json.loads(Path(path).read_text()) != jsonable(payload):
            raise ValueError(f"Immutable cache manifest differs: {path}")
    else:
        atomic_json(path, payload)


def merge_candidate_sources(deterministic, a1, b0, *, cap=8, reverse=False):
    """Two deterministic, three per model, then balanced unused-source fill.

    No gold labels or validator outputs are accepted by this function. Reversing
    model visitation by stable row hash avoids a universal duplicate tie priority.
    """
    if cap != 8:
        raise ValueError("This registered probe uses exactly an eight-candidate cap")
    sources = {"deterministic": list(deterministic), "a1": list(a1), "b0": list(b0)}
    order = ["deterministic", *(('b0', 'a1') if reverse else ('a1', 'b0'))]
    quotas = {"deterministic": 2, "a1": 3, "b0": 3}
    selected, provenance, seen = [], [], set()
    positions = dict.fromkeys(order, 0)

    def take(name):
        while positions[name] < len(sources[name]):
            candidate = tuple(map(int, sources[name][positions[name]]))
            positions[name] += 1
            if len(candidate) != 6:
                raise ValueError("Candidate must contain six ordered slots")
            if candidate in seen:
                continue
            selected.append(candidate)
            provenance.append(name)
            seen.add(candidate)
            return True
        return False

    for round_index in range(3):
        for name in order:
            if round_index < quotas[name]:
                take(name)
    while len(selected) < cap:
        progress = False
        for name in order:
            if len(selected) < cap:
                progress = take(name) or progress
        if not progress:
            break
    return selected[:cap], provenance[:cap]


def encode_outcomes(checkable, satisfied):
    if len(checkable) != len(satisfied):
        raise ValueError("Checkability/satisfaction vector lengths differ")
    return [int(bool(s)) if bool(c) else 2 for c, s in zip(checkable, satisfied)]


def entropy(counts):
    total = sum(counts)
    return -sum((c / total) * math.log2(c / total) for c in counts if c) if total else None


def valid_chunk(path, expected):
    receipt_path = Path(path).with_suffix(".json")
    if not Path(path).exists() or not receipt_path.exists():
        return False
    receipt = json.loads(receipt_path.read_text())
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Chunk contract mismatch: {path}")
    if receipt.get("sha256") != sha256_file(path):
        raise ValueError(f"Chunk checksum mismatch: {path}")
    return True


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _worker_details(payload):
    from modules import parallel_candidate_metrics as parallel
    row, candidates = payload
    return parallel._evaluator.evaluate_candidates(SimpleNamespace(**row), candidates=candidates,
                                                   primary_factor_index=None)


def tensor_hash(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def assert_base_alignment(a1, b0):
    import torch
    a_count = int(a1.factor_node_index.min())
    b_count = int(b0.factor_node_index.min())
    if a_count != b_count or not torch.equal(a1.x[:a_count], b0.x[:b_count]):
        raise ValueError("A1/B0 base-node feature prefix differs")
    if not torch.equal(a1.role_flags[:a_count], b0.role_flags[:b_count]):
        raise ValueError("A1/B0 base-node role prefix differs")
    for field in ("edge_index", "edge_index_non_flattened"):
        left, right = getattr(a1, field), getattr(b0, field)
        left = left[:, (left < a_count).all(0)]
        right = right[:, (right < b_count).all(0)]
        if not torch.equal(left, right):
            raise ValueError(f"A1/B0 base-node {field} differs")
    return a_count


def extract_scope_features(graph, b0_nodes, base_count):
    """Use identical symbolic scopes with B0's corresponding base embeddings."""
    import torch
    width = b0_nodes.shape[-1]
    features = []
    edges, types = graph.edge_index, graph.edge_type
    for factor in graph.factor_node_index.tolist():
        means, counts = [], []
        for role in (4, 5, 6):
            destinations = edges[1, (edges[0] == factor) & (types == role)]
            if destinations.numel() and int(destinations.max()) >= base_count:
                raise ValueError("Factor scope reaches beyond the aligned base-node prefix")
            means.append(b0_nodes[destinations].mean(0) if destinations.numel()
                         else b0_nodes.new_zeros(width))
            counts.append(math.log1p(destinations.numel()))
        features.append(torch.cat([*means, b0_nodes.new_tensor(counts)]))
    return torch.stack(features)


def shared_metadata(graph, model):
    """Fixed, pre-state parameter features shared unchanged by every probe."""
    import torch
    device = next(model.parameters()).device
    node_features = model.node_embeddings(graph.x.to(device)).float().cpu()
    edges, types = graph.edge_index, graph.edge_type
    result, definitions = [], []
    for factor in graph.factor_node_index.tolist():
        predicates = edges[1, (edges[0] == factor) & (types == 2)]
        objects = []
        for predicate in predicates.tolist():
            destinations = edges[1, (edges[0] == predicate) & (types == 3)]
            if destinations.numel() != 1:
                raise ValueError("Constraint parameter predicate must have one definition object")
            objects.append(int(destinations.item()))
        width = node_features.shape[-1]
        result.append(torch.cat([node_features[factor],
            node_features[predicates].mean(0) if predicates.numel() else node_features.new_zeros(width),
            node_features[objects].mean(0) if objects else node_features.new_zeros(width),
            node_features.new_tensor([math.log1p(len(objects))])]))
        definitions.append({"factor_feature_id": int(graph.x[factor]),
            "parameter_predicate_feature_ids": graph.x[predicates].tolist(),
            "parameter_object_feature_ids": graph.x[objects].tolist()})
    return torch.stack(result), definitions


def build_shared_candidates(context, heuristics, logits_a, logits_b, *, reverse=False):
    import torch
    from modules.candidates import CandidateConfig, build_candidates, score_candidates_from_logits
    common = dict(context=context, heuristics=heuristics,
        placeholder_ids=set(heuristics.placeholder_ids.values()), num_target_ids=logits_a.shape[-1])
    deterministic, gold = build_candidates(**common, proposal_logits=torch.zeros_like(logits_a),
        cfg=CandidateConfig(topk_candidates=0, heuristic_max_candidates=30, include_gold=False,
                            max_candidates_total=80))
    assert gold is None
    lists = []
    for logits in (logits_a, logits_b):
        candidates, gold = build_candidates(**common, proposal_logits=logits,
            cfg=CandidateConfig(topk_candidates=20, heuristic_max_candidates=0, include_gold=False,
                                max_candidates_total=80))
        assert gold is None
        scores = score_candidates_from_logits(logits, torch.tensor(candidates, dtype=torch.long))
        lists.append([candidates[i] for i in sorted(range(len(candidates)),
                     key=lambda i: (-float(scores[i]), candidates[i]))])
    vocabulary = getattr(heuristics, "output_vocabulary", None)
    if vocabulary is None:
        raise ValueError("This cache requires the corrected identity output vocabulary")
    from modules.semantic_identity import ROLE_NAMES
    roles = [vocabulary.encoder.decode(getattr(context, name)) for name in ROLE_NAMES]
    # This API encodes arbitrary raw actions; the supplied action uses only the
    # observed pre-state focus triple, never the row's historical target.
    focus_delete = vocabulary.encode_historical(["", "", "", *roles[:3]], roles)
    if any(value is None for value in focus_delete):
        raise ValueError("Observed focus deletion must be expressible via role references")
    return merge_candidate_sources([(0,) * 6, tuple(focus_delete), *deterministic], *lists, reverse=reverse)


def summary_for_rows(rows):
    counts, support, contributions = defaultdict(Counter), Counter(), Counter()
    collision_labels = defaultdict(set)
    pair_counts = Counter()
    for row in rows:
        family = row["identity"]["constraint_type"]
        support[family] += 1
        contributions.update(row["candidate_sources"])
        primary = row["primary_factor_index"]
        for factor in range(len(row["factor_ids"])):
            role = "primary" if factor == primary else "secondary"
            values = row["candidate_outcome"][:, factor].tolist()
            counts[f"{family}/{role}/candidate"].update(map(str, values))
            counts[f"{family}/{role}/pre"].update([str(int(row["pre_outcome"][factor]))])
            pair_counts["factors_with_candidate_label_variation"] += int(len(set(values)) > 1)
            pair_counts["factors"] += 1
            for candidate, value in enumerate(values):
                key = (row["model_input_sha256"], factor,
                       tuple(row["candidates"][candidate].tolist()))
                collision_labels[key].add(value)
    return {"rows": len(rows), "family_support": dict(support),
        "candidate_source_counts": dict(contributions), "contrast_support": dict(pair_counts),
        "labels": {k: {"counts": dict(v), "entropy_bits": entropy(list(v.values()))}
                   for k, v in sorted(counts.items())},
        "exact_ordered_input_label_collisions": sum(len(v) > 1 for v in collision_labels.values()),
        "collision_audit_limitation": "Exact ordered model-input equality only; no graph-isomorphism or hierarchy sufficiency proof."}


def run(args):
    import torch
    from torch_geometric.data import Batch
    from modules.candidates import score_candidates_from_logits
    from modules.config import ModelConfig
    from modules.identity_metrics import semantic_fidelity
    from modules.inference_policy import InferencePolicy
    from modules.repair_eval import evaluate_paper_metric_instance
    from modules.semantics_provenance import load_dataset_identity_contract
    from modules.study_sample import sample_split
    from modules import parallel_candidate_metrics as parallel

    repository = Path(args.repository_root).resolve()
    os.chdir(repository)
    output = Path(args.output_dir).resolve()
    split_dir = output / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    policy = InferencePolicy(args.precision, True)
    policy.prepare_environment()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    policy.configure(device)
    evaluation = load_module("factor_consequence_eval", ROOT / "src/09_eval.py")
    paths = {name: Path(getattr(args, name + "_run_directory")).resolve() for name in ("a1", "b0")}
    configs = {name: ModelConfig.from_mapping(json.loads((path / "config.json").read_text())["model_config"])
               for name, path in paths.items()}
    if configs["a1"].constraint_representation != "factorized" or configs["b0"].constraint_representation != "eswc_passive":
        raise ValueError("Expected corrected A1 factorized and B0 passive parent configurations")
    if (configs["a1"].dataset_variant, configs["a1"].min_occurrence) != (configs["b0"].dataset_variant, configs["b0"].min_occurrence):
        raise ValueError("Parents must use exactly the same dataset generation")
    source_names = ("scripts/build_factor_consequence_cache.py", "src/modules/models.py",
                    "src/modules/candidates.py", "src/modules/reranker_eval.py", "src/06_graph.py",
                    "src/modules/study_sample.py", "src/modules/repair_eval.py")
    try:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        source_commit = None
    manifest = {"schema_version": SCHEMA_VERSION, "outcome_encoding": OUTCOMES,
        "extract_source_commit": source_commit,
        "parents": {name: {"checkpoint_sha256": sha256_file(path / "checkpoint.pth"),
                           "config_sha256": sha256_file(path / "config.json")} for name, path in paths.items()},
        "extract_source_sha256": {name: sha256_file(ROOT / name) for name in source_names},
        "dataset_variant": configs["a1"].dataset_variant, "min_occurrence": configs["a1"].min_occurrence,
        "candidate_policy": {"cap": 8, "deterministic_quota": 2, "per_model_quota": 3,
            "deterministic_first": ["noop", "prestate_focus_deletion"],
            "gold_injection": False, "validator_selection": False, "duplicate_priority": "source-key SHA parity"},
        "features": {"factor_metadata": "shared frozen A1 input embeddings: factor ID, mean parameter predicate/value, log count",
            "candidate_edit": "shared frozen A1 ordered six-slot edit embedding",
            "b0_scope_features": "B0 base embeddings pooled on identical A1 typed scopes; alignment asserted",
            "targets_are_not_features": True}}
    ensure_manifest(output / "manifest.json", manifest)
    graphs, identities, samples = {}, {}, {}
    for name in ("a1", "b0"):
        graphs[name], identities[name], samples[name] = sample_split(repository, configs[name], args.split,
                                                                    args.per_family, args.seed)
    if identities["a1"] != identities["b0"]:
        raise ValueError("A1/B0 samples differ")
    identities = [{k: v for k, v in identity.items() if k != "gold_edit_slots"}
                  for identity in identities["a1"]]
    inference = policy.provenance(device, args.batch_size)
    split_manifest = {"schema_version": SCHEMA_VERSION, "split": args.split,
        "cache_contract_sha256": digest_json(manifest), "samples": samples,
        "row_identities_sha256": digest_json(identities), "seed": args.seed,
        "per_family": args.per_family, "chunk_size": args.chunk_size, "inference": inference}
    ensure_manifest(split_dir / "manifest.json", split_manifest)
    models = {name: evaluation.load_trained_model_for_eval(run_directory=paths[name], model_cfg=configs[name],
              device=device).eval() for name in ("a1", "b0")}
    repair = evaluation._maybe_prepare_repair_support(configs["a1"].dataset_variant,
               configs["a1"].min_occurrence, split=args.split, none_class=0)
    symbolic = evaluation._maybe_prepare_global_support(configs["a1"].dataset_variant,
               configs["a1"].min_occurrence, split=args.split, none_class=0, strict=True, registry_dataset="full")
    if repair is None or symbolic is None:
        raise RuntimeError("Corrected repair and symbolic support are required")
    pool = None
    if args.validator_workers:
        interim = symbolic.dataset_path.parent
        pool = ProcessPoolExecutor(max_workers=args.validator_workers,
            mp_context=multiprocessing.get_context("spawn"), initializer=parallel._initialize,
            initargs=(str(symbolic.evaluator.registry_path), str(interim / "globalintencoder.txt"),
                      load_dataset_identity_contract(interim)))
    started = time.monotonic()
    chunk_paths = []
    try:
        with torch.inference_mode():
            for begin in range(0, len(identities), args.chunk_size):
                end = min(begin + args.chunk_size, len(identities))
                path = split_dir / f"chunk-{begin // args.chunk_size:05d}.pt"
                chunk_paths.append(path)
                expected = {"schema_version": SCHEMA_VERSION, "split_manifest_sha256": digest_json(split_manifest),
                    "begin": begin, "end": end, "row_identities_sha256": digest_json(identities[begin:end])}
                if valid_chunk(path, expected):
                    print(json.dumps({"stage": "resume_verified", "begin": begin, "end": end}), flush=True)
                    continue
                rows = []
                for offset in range(begin, end, args.batch_size):
                    stop = min(offset + args.batch_size, end)
                    batches = {name: Batch.from_data_list(graphs[name][offset:stop]).to(device) for name in models}
                    with policy.autocast(device):
                        outs = {name: models[name].forward_for_evaluation(batches[name]) for name in models}
                    logits = {name: outs[name]["edit_logits"].float().cpu() for name in models}
                    pending = []
                    for local, index in enumerate(range(offset, stop)):
                        identity = identities[index]
                        a_graph, b_graph = graphs["a1"][index], graphs["b0"][index]
                        base_count = assert_base_alignment(a_graph, b_graph)
                        row_index = identity["split_row_index"]
                        source_row = symbolic.rows[row_index]
                        candidates, origins = build_shared_candidates(repair.contexts[row_index], repair.heuristics,
                            logits["a1"][local], logits["b0"][local],
                            reverse=bool(int(hashlib.sha256(identity["source_key"].encode()).hexdigest()[-1], 16) % 2))
                        if not candidates:
                            raise ValueError("Empty candidate pool")
                        future = pool.submit(_worker_details, (dict(source_row._asdict()), candidates)) if pool else None
                        a_start, a_stop = batches["a1"].ptr[local:local+2].tolist()
                        b_start, b_stop = batches["b0"].ptr[local:local+2].tolist()
                        a_nodes = outs["a1"]["node_emb"][a_start:a_stop]
                        b_nodes = outs["b0"]["node_emb"][b_start:b_stop].float().cpu()
                        local_batch = Batch.from_data_list([a_graph]).to(device)
                        with policy.autocast(device):
                            runtime = models["a1"]._build_factor_scope_runtime(a_nodes, local_batch)
                            factor_states, _ = models["a1"]._run_per_type_factor_executors(runtime)
                            candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device)
                            edit = models["a1"]._gold_edit_representation(candidate_tensor,
                                                                        torch.arange(len(candidates), device=device))
                            post = torch.stack([models["a1"]._run_per_type_post_heads(factor_states, runtime,
                                               edit[i:i+1].expand(len(factor_states), -1)) for i in range(len(candidates))])
                        metadata, definitions = shared_metadata(a_graph, models["a1"])
                        cached = {"identity": identity, "candidates": candidate_tensor.cpu(),
                            "candidate_sources": origins, "candidate_pool_sha256": digest_json(candidates),
                            "a1_factor_states": factor_states.float().cpu(),
                            "a1_graph": outs["a1"]["graph_emb"][local].float().cpu(),
                            "b0_graph": outs["b0"]["graph_emb"][local].float().cpu(),
                            "b0_scope_features": extract_scope_features(a_graph, b_nodes, base_count),
                            "factor_metadata": metadata, "factor_definition_features": definitions,
                            "factor_type": a_graph.factor_types.clone().cpu(),
                            "factor_ids": a_graph.factor_constraint_ids.clone().cpu(),
                            "candidate_edit": edit.float().cpu(), "a1_existing_post_logits": post.float().cpu(),
                            "a1_scores": score_candidates_from_logits(logits["a1"][local], candidate_tensor.cpu()),
                            "b0_scores": score_candidates_from_logits(logits["b0"][local], candidate_tensor.cpu()),
                            "model_input_sha256": tensor_hash(a_graph.x, a_graph.edge_index,
                                a_graph.edge_type, a_graph.edge_index_non_flattened, a_graph.edge_attr_non_flattened,
                                a_graph.role_flags, a_graph.factor_node_index, a_graph.factor_types),
                            "factor_metadata_raw": [jsonable(symbolic.evaluator._get_constraint_instance(int(cid)))
                                                    for cid in a_graph.factor_constraint_ids]}
                        if any(not torch.isfinite(v).all() for v in cached.values() if torch.is_tensor(v) and v.is_floating_point()):
                            raise ValueError("Nonfinite frozen features")
                        pending.append((cached, source_row, future))
                    for cached, source_row, future in pending:
                        candidates = cached["candidates"].tolist()
                        details = future.result() if future else symbolic.evaluator.evaluate_candidates(source_row,
                                                    candidates=candidates, primary_factor_index=None)
                        factor_ids = cached["factor_ids"].tolist()
                        for detail in details:
                            if list(detail["local_constraint_ids"]) != factor_ids:
                                raise ValueError("Symbolic constraint identities/order differ from graph factors")
                        first = details[0]
                        for detail in details[1:]:
                            if any(detail[k] != first[k] for k in ("pre_checkable", "pre_satisfied", "pre_applicable", "primary_factor_index")):
                                raise ValueError("Candidate-dependent pre-state metadata")
                        paper = [evaluate_paper_metric_instance(row=source_row, evaluator=symbolic.evaluator,
                            candidate_slots=c, constraint_type=cached["identity"]["constraint_type"],
                            row_index=cached["identity"]["split_row_index"], none_class=0, details=d)
                            for c, d in zip(candidates, details)]
                        cached.update(primary_factor_index=int(first["primary_factor_index"]),
                            pre_outcome=torch.tensor(encode_outcomes(first["pre_checkable"], first["pre_satisfied"])),
                            candidate_outcome=torch.tensor([encode_outcomes(d["post_checkable"], d["post_satisfied"]) for d in details]),
                            pre_applicable=torch.tensor(first["pre_applicable"], dtype=torch.bool),
                            candidate_applicable=torch.tensor([d["post_applicable"] for d in details], dtype=torch.bool),
                            edit_applicable=torch.tensor([d["edit_applicable"] for d in details], dtype=torch.bool),
                            base_preserved=torch.tensor([bool(d["post_base_present"]) for d in paper]),
                            candidate_events=[d["events"] for d in paper],
                            candidate_fidelity=[semantic_fidelity(source_row, c, symbolic.evaluator.output_vocabulary) for c in candidates],
                            candidate_unknown_reasons=[d["post_unknown_reasons"] for d in details])
                        rows.append(cached)
                    del outs, batches
                temporary = path.with_suffix(".pt.tmp")
                torch.save({"schema_version": SCHEMA_VERSION, "rows": rows}, temporary)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                atomic_json(path.with_suffix(".json"), {**expected, "sha256": sha256_file(path),
                    "bytes": path.stat().st_size, "summary": summary_for_rows(rows)})
                print(json.dumps({"stage": "chunk_complete", "rows": end, "total": len(identities),
                                  "elapsed_seconds": time.monotonic() - started}), flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True)
    # One-chunk-at-a-time receipt aggregation; no duplicate full-cache allocation.
    supports, contributions, labels, contrast = Counter(), Counter(), defaultdict(Counter), Counter()
    collisions = 0
    receipts = []
    for path in chunk_paths:
        receipt = json.loads(path.with_suffix(".json").read_text())
        receipts.append({"path": path.name, "sha256": receipt["sha256"], "rows": receipt["end"] - receipt["begin"]})
        s = receipt["summary"]
        supports.update(s["family_support"])
        contributions.update(s["candidate_source_counts"])
        contrast.update(s["contrast_support"])
        collisions += s["exact_ordered_input_label_collisions"]
        for key, value in s["labels"].items():
            labels[key].update(value["counts"])
    atomic_json(split_dir / "summary.json", {"status": "complete", "schema_version": SCHEMA_VERSION,
        "completed_at": datetime.now(timezone.utc).isoformat(), "split": args.split,
        "manifest_sha256": sha256_file(split_dir / "manifest.json"), "rows": len(identities),
        "family_support": dict(supports), "candidate_source_counts": dict(contributions),
        "contrast_support": dict(contrast), "labels": {k: {"counts": dict(v), "entropy_bits": entropy(list(v.values()))} for k, v in labels.items()},
        "exact_ordered_input_label_collisions_within_chunks": collisions,
        "collision_audit_limitation": "Within-chunk exact ordered equality only; zero collisions does not establish sufficient information.",
        "chunks": receipts, "elapsed_seconds_this_invocation": time.monotonic() - started})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=str(ROOT))
    parser.add_argument("--a1-run-directory", required=True)
    parser.add_argument("--b0-run-directory", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--per-family", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validator-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.per_family is None:
        args.per_family = 1000 if args.split == "train" else 128
    if min(args.per_family, args.chunk_size, args.batch_size) < 1 or args.validator_workers < 0:
        parser.error("Sizes must be positive and validator-workers nonnegative")
    return args


if __name__ == "__main__":
    run(parse_args())
