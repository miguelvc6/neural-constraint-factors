#!/usr/bin/env python3
"""Warm-start pilot: train proposal encoders on the shared validator outcome cache.

This development run deliberately reuses the frozen-screen parents and heads.
It tests gradient flow and short-run feasibility, not a clean architecture claim.
Only the supplied train/selection cache rows and their matching graph shards
are read. Artifact roots can be supplied explicitly for a fresh grouped cohort.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_torch(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def artifact_directory(study: Path, explicit: str | None, default: str) -> Path:
    return (Path(explicit) if explicit else study / default).resolve()


def select_rows(cache, split: str, per_family: int, seed: int,
                *, allow_capped: bool = False):
    if per_family < 1:
        raise ValueError("per_family must be positive")
    groups = defaultdict(list)
    for row in cache.rows(split):
        groups[str(row["identity"]["constraint_type"])].append(row)
    selected = []
    selected_counts = {}
    capped_families = {}
    for family in sorted(groups):
        ordered = sorted(
            groups[family],
            key=lambda row: hashlib.sha256(
                f"{seed}:{split}:{row['identity']['source_key']}".encode()
            ).hexdigest(),
        )
        if len(ordered) < per_family and not allow_capped:
            raise ValueError(f"Only {len(ordered)} {split} rows for {family}")
        count = min(len(ordered), per_family)
        selected.extend(ordered[:count])
        selected_counts[family] = count
        if count < per_family:
            capped_families[family] = count
    selected.sort(key=lambda row: int(row["identity"]["split_row_index"]))
    identity_digest = hashlib.sha256(
        "\n".join(str(row["identity"]["source_key"]) for row in selected).encode()
    ).hexdigest()
    return selected, {
        "split": split,
        "rows": len(selected),
        "per_family": per_family,
        "actual_per_family": selected_counts,
        "capped_families": capped_families,
        "small_family_policy": "use_all_available" if allow_capped else "require_full_quota",
        "families": sorted(groups),
        "selection": "SHA256(seed:split:source_key) rank within family, independent of labels",
        "source_keys_sha256": identity_digest,
    }


def load_selected_graphs(source: Path, model_cfg, split: str, rows):
    """Read only shards containing selected original-data row indices."""
    import pyarrow.parquet as pq
    from modules.data_encoders import (
        _torch_load_trusted,
        dataset_variant_name,
        discover_graph_artifacts,
        graph_dataset_filename,
    )

    variant = dataset_variant_name(model_cfg.dataset_variant, model_cfg.min_occurrence)
    parquet = source / "data/interim" / variant / f"df_{split}.parquet"
    table = pq.read_table(parquet, columns=["constraint_type", "source_index", "source_key"])
    expected = {int(row["identity"]["split_row_index"]): row for row in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate selected row index")
    for index, row in expected.items():
        observed = table.slice(index, 1).to_pylist()[0]
        for field in ("constraint_type", "source_index", "source_key"):
            if observed[field] != row["identity"][field]:
                raise ValueError(f"Cache/parquet mismatch at {split}:{index}:{field}")
    graph_path = source / "data/processed" / variant / graph_dataset_filename(
        split, model_cfg.encoding, constraint_representation=model_cfg.constraint_representation
    )
    manifest_path = graph_path.with_suffix(graph_path.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    artifacts = discover_graph_artifacts(graph_path)
    if len(artifacts) != len(manifest["ordered_shards"]) or manifest["graph_count"] != table.num_rows:
        raise ValueError("Graph-shard and parquet counts differ")
    selected, checked, start = {}, [], 0
    for artifact, entry in zip(artifacts, manifest["ordered_shards"]):
        count = int(entry["graph_count"])
        wanted = [index for index in expected if start <= index < start + count]
        if wanted:
            actual_hash = sha256(artifact.path)
            if actual_hash != entry["sha256"]:
                raise ValueError(f"Graph shard checksum mismatch: {artifact.path}")
            graphs = _torch_load_trusted(artifact.path)
            if not isinstance(graphs, list) or len(graphs) != count:
                raise ValueError(f"Unexpected graph shard structure: {artifact.path}")
            for index in wanted:
                graph = graphs[index - start]
                identity = expected[index]["identity"]
                for field in ("constraint_type", "source_index", "source_key"):
                    observed = getattr(graph, field)
                    if hasattr(observed, "numel") and observed.numel() == 1:
                        observed = observed.item()
                    if observed != identity[field]:
                        raise ValueError(f"Graph/cache identity mismatch at {split}:{index}:{field}")
                graph.context_index = index
                selected[index] = graph
            checked.append({"path": str(artifact.path.relative_to(source)), "sha256": actual_hash})
            del graphs
            if len(checked) % 25 == 0:
                print(json.dumps({"stage": "graph_shards", "split": split,
                                  "checked": len(checked), "selected": len(selected)}), flush=True)
        start += count
    if start != table.num_rows or set(selected) != set(expected):
        raise ValueError("Selected graph rows are incomplete")
    return selected, {"graph_manifest_sha256": sha256(manifest_path), "checked_shards": checked}


def differentiable_b0_scope(a1_graph, b0_nodes, base_count: int):
    width = b0_nodes.shape[-1]
    edges = a1_graph.edge_index
    types = a1_graph.edge_type
    features = []
    for factor in a1_graph.factor_node_index.tolist():
        means, counts = [], []
        for role in (4, 5, 6):
            destinations = edges[1, (edges[0] == factor) & (types == role)]
            if destinations.numel() and int(destinations.max()) >= base_count:
                raise ValueError("Factor scope exceeds aligned B0 base graph")
            means.append(b0_nodes.index_select(0, destinations.to(b0_nodes.device)).mean(0)
                         if destinations.numel() else b0_nodes.new_zeros(width))
            counts.append(math.log1p(int(destinations.numel())))
        features.append(torch.cat([*means, b0_nodes.new_tensor(counts)]))
    if not features:
        raise ValueError("Selected graph has no factors")
    return torch.stack(features)


def model_features(model, kind: str, a1_graph, b0_graph, device, cache_builder):
    graph = a1_graph if kind == "a1" else b0_graph
    batch = Batch.from_data_list([graph]).to(device)
    output = model.forward_for_evaluation(batch)
    if kind == "a1":
        runtime = model._build_factor_scope_runtime(output["node_emb"], batch)
        if runtime is None:
            raise ValueError("A1 graph has no factor runtime")
        factor_states, _ = model._run_per_type_factor_executors(runtime)
        return output, {"a1_factor_states": factor_states.float()}
    base_count = cache_builder.assert_base_alignment(a1_graph, b0_graph)
    b0_nodes = output["node_emb"][:base_count]
    return output, {
        "b0_graph": output["graph_emb"][0].float(),
        "b0_scope_features": differentiable_b0_scope(a1_graph, b0_nodes, base_count).float(),
    }


def prepare_joint_row(row, kind: str, statistics, device):
    """Match the frozen head input contract while preserving live GPU gradients."""
    c, f = row["candidate_outcome"].shape
    normalized = {}
    names = ("factor_metadata", "candidate_edit") + (
        ("a1_factor_states",) if kind == "a1" else ("b0_scope_features", "b0_graph")
    )
    low_variance_threshold = float(statistics.get("mask_std_at_or_below", 0.0))
    for name in names:
        feature = row[name].float().to(device)
        normalizer = statistics["normalizers"][name]
        mean = normalizer["mean"].to(device)
        std = normalizer["std"].to(device)
        value = (feature - mean) / std
        if low_variance_threshold > 0:
            value = value.masked_fill(std <= low_variance_threshold, 0.0)
        normalized[name] = value
    lookup = {family: index for index, family in enumerate(statistics["types"])}
    family = torch.tensor([lookup[int(value)] for value in row["factor_type"].tolist()],
                          dtype=torch.long, device=device)
    parts = [normalized["factor_metadata"].unsqueeze(0).expand(c, -1, -1),
             normalized["candidate_edit"].unsqueeze(1).expand(-1, f, -1)]
    if kind == "a1":
        parts.append(normalized["a1_factor_states"].unsqueeze(0).expand(c, -1, -1))
    elif kind == "b0":
        parts.extend([
            normalized["b0_scope_features"].unsqueeze(0).expand(c, -1, -1),
            normalized["b0_graph"].reshape(1, 1, -1).expand(c, f, -1),
            F.one_hot(family, len(lookup)).float().unsqueeze(0).expand(c, -1, -1),
        ])
    else:
        raise ValueError(kind)
    return torch.cat(parts, dim=-1).reshape(c * f, -1), family.repeat(c), row["candidate_outcome"].reshape(-1).to(device)


def loss_for_row(model, head, kind, row, a1_graph, b0_graph, statistics, device,
                 probe, cache_builder, imitation_weight: float):
    if cache_builder.tensor_hash(
        a1_graph.x, a1_graph.edge_index, a1_graph.edge_type,
        a1_graph.edge_index_non_flattened, a1_graph.edge_attr_non_flattened,
        a1_graph.role_flags, a1_graph.factor_node_index, a1_graph.factor_types,
    ) != row["model_input_sha256"]:
        raise ValueError("A1 graph input differs from candidate-cache extraction")
    if not torch.equal(a1_graph.factor_types.cpu(), row["factor_type"]):
        raise ValueError("Factor type/order differs from cache")
    if not torch.equal(a1_graph.factor_constraint_ids.cpu(), row["factor_ids"]):
        raise ValueError("Constraint identity/order differs from cache")
    output, dynamic = model_features(model, kind, a1_graph, b0_graph, device, cache_builder)
    live_row = dict(row)
    live_row.update(dynamic)
    x, family, labels = prepare_joint_row(live_row, kind, statistics, device)
    logits = head(x, family).float()
    weights = statistics["weights"].to(device)
    consequence = (F.cross_entropy(logits, labels, reduction="none") * weights[family, labels]).mean()
    edit_logits = output["edit_logits"][0].float()
    target = graph_target(a1_graph if kind == "a1" else b0_graph, device)
    imitation = F.cross_entropy(edit_logits, target)
    total = consequence + imitation_weight * imitation
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("Nonfinite joint training loss")
    return total, consequence, imitation, logits, family


def graph_target(graph, device):
    return graph.y.reshape(-1).to(device=device, dtype=torch.long)


def gradient_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum())
    return math.sqrt(total)


def gradient_groups(model, head, kind: str):
    result = {"head": gradient_norm(head.parameters()),
              "proposal_all": gradient_norm(model.parameters()),
              "node_embeddings": gradient_norm(model.node_embeddings.parameters())}
    if kind == "a1":
        result["factor_executors"] = gradient_norm(model._factor_executors.parameters())
        for role in (0, 1, 2):
            result[f"pressure_role_{role}"] = gradient_norm(
                model._pressure_role_modules[str(role)].parameters()
            )
    return result


def set_training_mode(model, head, batchnorm_mode: str) -> None:
    model.train()
    head.train()
    if batchnorm_mode == "frozen":
        # The historical parents used graph batches of 256. One-graph fine-tuning
        # would otherwise rewrite their BatchNorm running statistics on a very
        # different batch distribution. Affine BN weights remain trainable.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    elif batchnorm_mode != "train":
        raise ValueError(batchnorm_mode)


def set_pressure_mode(model, kind: str, mode: str) -> None:
    if mode not in {"on", "off"}:
        raise ValueError(f"Unknown pressure mode: {mode}")
    if kind == "a1":
        if mode == "on" and not getattr(model, "_pressure_enabled", False):
            raise ValueError("Pressure-on A1 run requires a pressure-enabled parent")
        # An independently trained pressure-off parent is already in the
        # requested mode. The older toggle diagnostic starts from an on parent.
        model._pressure_enabled = mode == "on"
    elif mode == "off":
        raise ValueError("Pressure-off ablation requires an A1 parent")


def imitation_weight_for_epoch(epoch: int, consequence_only_epochs: int,
                               joint_weight: float) -> float:
    return 0.0 if epoch <= consequence_only_epochs else joint_weight


@torch.no_grad()
def evaluate(model, head, kind, rows, graphs_a1, graphs_b0, statistics, device,
             probe, cache_builder):
    model.eval()
    head.eval()
    metrics = probe.ClassificationMetrics()
    records = []
    for row in rows:
        index = int(row["identity"]["split_row_index"])
        _, _, _, logits, family = loss_for_row(
            model, head, kind, row, graphs_a1[index], graphs_b0.get(index),
            statistics, device, probe, cache_builder, 0.0,
        )
        c, f = row["candidate_outcome"].shape
        probability = probe.probabilities_checked(
            logits, statistics["weights"].to(device), family
        ).reshape(c, f, 3).cpu()
        metrics.add(probability, row["candidate_outcome"], family[:f].cpu())
        records.append({
            "identity": row["identity"],
            "known_contrast_accuracy": probe.known_contrast_accuracy(
                probability, row["candidate_outcome"]
            ),
            "selection": probe.selection_metrics(probability, row, (0.0,)),
        })
    aggregated = probe.aggregate_rows(records)
    aggregated["classification"] = metrics.summary()
    return aggregated, records


def load_head(probe, kind: str, study: Path, cache, device, *, head_directory: Path | None = None):
    head_dir = head_directory or study / "results_v2" / f"{kind}-seed42"
    config_path = head_dir / "config.json"
    checkpoint_path = head_dir / "best.pt"
    statistics_path = head_dir / "training_statistics.pt"
    config = json.loads(config_path.read_text())
    status = json.loads((head_dir / "status.json").read_text())
    if (config.get("model") != kind or status.get("status") != "complete" or
            status.get("best_checkpoint_sha256") != sha256(checkpoint_path) or
            status.get("summary_sha256") != sha256(head_dir / "summary.json")):
        raise ValueError("Consequence head identity or completion receipt differs")
    for key in ("train_root_manifest_sha256", "train_manifest_sha256",
                "val_root_manifest_sha256", "val_manifest_sha256"):
        if config["cache_provenance"][key] != cache.provenance[key]:
            raise ValueError(f"Head/cache provenance mismatch: {key}")
    if config["cache_provenance"]["chunks"] != cache.provenance["chunks"]:
        raise ValueError("Head/cache chunk checksums differ")
    if sha256(statistics_path) != config["training_statistics_sha256"]:
        raise ValueError("Head training-statistics checksum mismatch")
    statistics = torch.load(statistics_path, map_location="cpu", weights_only=False)
    head = probe.ConsequenceHead(
        kind, config["dimensions"], config["types"],
        config["parameter_budget"], config["dropout"],
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("config") != config:
        raise ValueError("Consequence head checkpoint/config provenance differs")
    head.load_state_dict(checkpoint["model"])
    return head, statistics, {"head_config_sha256": sha256(config_path),
                              "head_checkpoint_sha256": sha256(checkpoint_path),
                              "training_statistics_sha256": sha256(statistics_path),
                              "head_best_epoch": checkpoint["epoch"]}


def run(args) -> None:
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite joint pilot: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                          "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        study = Path(args.study_root).resolve()
        source = artifact_directory(study, args.source_root, "source")
        train_cache = artifact_directory(study, args.train_cache_directory, "cache_train_v2")
        val_cache = artifact_directory(study, args.val_cache_directory, "cache_val_v2")
        parent_dirs = {
            "a1": artifact_directory(study, args.a1_parent_directory, "parents/a1"),
            "b0": artifact_directory(study, args.b0_parent_directory, "parents/b0"),
        }
        head_dir = artifact_directory(study, args.head_directory,
                                      f"results_v2/{args.model}-seed42")
        if not (source / "src/09_eval.py").is_file():
            raise FileNotFoundError(f"Source checkout is missing evaluation code: {source}")
        sys.path.insert(0, str(source / "src"))
        sys.path.insert(0, str(source / "scripts"))
        os.chdir(source)
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy
        probe = load_module("joint_pilot_frozen_head", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("joint_pilot_cache_builder", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("joint_pilot_eval", source / "src/09_eval.py")

        if (args.epochs < 1 or args.batch_graphs < 1 or args.progress_every < 1
                or args.imitation_weight < 0 or not 0 <= args.consequence_only_epochs <= args.epochs):
            raise ValueError("Invalid epoch count, graph batch, progress interval or loss schedule")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=False)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        cache = probe.Cache(train_directory=train_cache, val_directory=val_cache)
        cache_manifests = [json.loads((directory / "manifest.json").read_text())
                           for directory in (train_cache, val_cache)]
        for name, directory in parent_dirs.items():
            actual = {"checkpoint_sha256": sha256(directory / "checkpoint.pth"),
                      "config_sha256": sha256(directory / "config.json")}
            for manifest in cache_manifests:
                if manifest["parents"][name] != actual:
                    raise ValueError(f"{name.upper()} parent differs from consequence cache")
        train_rows, train_selection = select_rows(cache, "train", args.train_per_family, args.seed)
        val_rows, val_selection = select_rows(
            cache, "val", args.val_per_family, args.seed,
            allow_capped=args.allow_capped_val,
        )
        head, statistics, head_receipt = load_head(
            probe, args.model, study, cache, device, head_directory=head_dir
        )
        statistics = dict(statistics)
        if args.mask_std_at_or_below < 0:
            raise ValueError("mask_std_at_or_below must be nonnegative")
        statistics["mask_std_at_or_below"] = args.mask_std_at_or_below
        masked_dimensions = {
            name: int((value["std"] <= args.mask_std_at_or_below).sum())
            for name, value in statistics["normalizers"].items()
        } if args.mask_std_at_or_below > 0 else {}
        parent = parent_dirs[args.model]
        parent_config = parent / "config.json"
        parent_checkpoint = parent / "checkpoint.pth"
        model_cfg = ModelConfig.from_mapping(json.loads(parent_config.read_text())["model_config"])
        model = evaluation.load_trained_model_for_eval(
            run_directory=parent, model_cfg=model_cfg, device=device
        )
        parent_pressure_enabled = bool(getattr(model, "_pressure_enabled", False)) if args.model == "a1" else None
        set_pressure_mode(model, args.model, args.pressure_mode)
        a1_config = ModelConfig.from_mapping(json.loads(
            (parent_dirs["a1"] / "config.json").read_text()
        )["model_config"])
        a1_train, a1_train_receipt = load_selected_graphs(source, a1_config, "train", train_rows)
        a1_val, a1_val_receipt = load_selected_graphs(source, a1_config, "val", val_rows)
        b0_train, b0_val, b0_receipts = {}, {}, {}
        if args.model == "b0":
            b0_train, b0_receipts["train"] = load_selected_graphs(source, model_cfg, "train", train_rows)
            b0_val, b0_receipts["val"] = load_selected_graphs(source, model_cfg, "val", val_rows)
        if set(a1_train) != {int(r["identity"]["split_row_index"]) for r in train_rows}:
            raise ValueError("A1 training graph sample incomplete")
        config = {
            "stage": "warm_start_joint_consequence_development_pilot",
            "args": vars(args), "source_sha256": sha256(Path(__file__).resolve()),
            "source_commit": cache_manifests[0]["extract_source_commit"],
            "artifact_roots": {"source": str(source), "train_cache": str(train_cache),
                               "val_cache": str(val_cache), "head": str(head_dir),
                               "a1_parent": str(parent_dirs["a1"]),
                               "b0_parent": str(parent_dirs["b0"])},
            "cache_provenance": cache.provenance,
            "parent_config_sha256": sha256(parent_config),
            "parent_checkpoint_sha256": sha256(parent_checkpoint),
            "head": head_receipt, "train_selection": train_selection,
            "val_selection": val_selection,
            "masked_train_constant_dimensions": masked_dimensions,
            "graph_receipts": {"a1_train": a1_train_receipt, "a1_val": a1_val_receipt,
                               "b0": b0_receipts},
            "optimizer": "AdamW separate backbone/head learning rates",
            "loss": "weighted three-class candidate/constraint CE; after consequence_only_epochs add imitation_weight * six-slot historical CE",
            "batchnorm_mode": args.batchnorm_mode,
            "parent_pressure_enabled": parent_pressure_enabled,
            "interpretation": "warm-started parents and heads; pressure-off arm changes the loaded A1 parent path and is not a clean full-training mechanism claim",
        }
        atomic_json(output / "config.json", config)
        optimizer = torch.optim.AdamW([
            {"params": model.parameters(), "lr": args.backbone_lr},
            {"params": head.parameters(), "lr": args.head_lr},
        ], weight_decay=args.weight_decay)
        baseline, _ = evaluate(model, head, args.model, val_rows, a1_val, b0_val,
                               statistics, device, probe, cache_builder)
        atomic_json(output / "baseline_validation.json", baseline)
        history = []
        best_nll = math.inf
        started = time.time()
        first_gradients = None
        for epoch in range(1, args.epochs + 1):
            set_training_mode(model, head, args.batchnorm_mode)
            imitation_weight = imitation_weight_for_epoch(
                epoch, args.consequence_only_epochs, args.imitation_weight
            )
            order = list(range(len(train_rows)))
            random.Random(args.seed + 1000 * epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            sums = {"total": 0.0, "consequence": 0.0, "imitation": 0.0}
            for position, index in enumerate(order, 1):
                row = train_rows[index]
                graph_index = int(row["identity"]["split_row_index"])
                total, consequence, imitation, _, _ = loss_for_row(
                    model, head, args.model, row, a1_train[graph_index],
                    b0_train.get(graph_index), statistics, device, probe,
                    cache_builder, imitation_weight,
                )
                (total / args.batch_graphs).backward()
                sums["total"] += float(total.detach())
                sums["consequence"] += float(consequence.detach())
                sums["imitation"] += float(imitation.detach())
                if first_gradients is None:
                    first_gradients = gradient_groups(model, head, args.model)
                    atomic_json(output / "first_graph_gradients.json", first_gradients)
                if position % args.batch_graphs == 0 or position == len(order):
                    nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()),
                                             1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if position % args.progress_every == 0 or position == len(order):
                    print(json.dumps({"epoch": epoch, "processed": position,
                                      "total": len(order), "elapsed_seconds": time.time() - started}), flush=True)
            validation, records = evaluate(model, head, args.model, val_rows,
                                           a1_val, b0_val, statistics, device,
                                           probe, cache_builder)
            nll = validation["classification"]["macro_family"]["nll"]
            record = {"epoch": epoch, "imitation_weight": imitation_weight,
                      "train_mean": {key: value / len(order) for key, value in sums.items()},
                      "validation": validation, "elapsed_seconds": time.time() - started}
            history.append(record)
            atomic_json(output / "learning_curve.json", history)
            checkpoint = {"epoch": epoch, "model": model.state_dict(),
                          "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                          "config_sha256": sha256(output / "config.json"),
                          "validation_macro_family_nll": nll}
            atomic_torch(output / "last.pt", checkpoint)
            if nll < best_nll:
                best_nll = nll
                atomic_torch(output / "best.pt", checkpoint)
                with (output / "best_validation_rows.jsonl").open("w") as stream:
                    for item in records:
                        stream.write(json.dumps(item, allow_nan=False) + "\n")
            atomic_json(output / "status.json", {"status": "running", "epoch": epoch,
                                                  "best_macro_nll": best_nll,
                                                  "elapsed_seconds": time.time() - started})
            print(json.dumps({"epoch": epoch, "train_mean": record["train_mean"],
                              "val_macro_nll": nll, "best_macro_nll": best_nll}), flush=True)
        atomic_json(output / "status.json", {"status": "complete", "epochs": args.epochs,
                                              "best_macro_nll": best_nll,
                                              "config_sha256": sha256(output / "config.json"),
                                              "best_checkpoint_sha256": sha256(output / "best.pt"),
                                              "last_checkpoint_sha256": sha256(output / "last.pt"),
                                              "learning_curve_sha256": sha256(output / "learning_curve.json"),
                                              "best_validation_rows_sha256": sha256(output / "best_validation_rows.jsonl"),
                                              "elapsed_seconds": time.time() - started})
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                              "error_type": type(error).__name__,
                                              "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--source-root", help="Source checkout; default: STUDY_ROOT/source")
    p.add_argument("--train-cache-directory", help="Training cache; default: STUDY_ROOT/cache_train_v2")
    p.add_argument("--val-cache-directory", help="Selection cache; default: STUDY_ROOT/cache_val_v2")
    p.add_argument("--head-directory", help="Completed head; default: STUDY_ROOT/results_v2/MODEL-seed42")
    p.add_argument("--a1-parent-directory", help="A1 run; default: STUDY_ROOT/parents/a1")
    p.add_argument("--b0-parent-directory", help="B0 run; default: STUDY_ROOT/parents/b0")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", required=True, choices=("a1", "b0"))
    p.add_argument("--pressure-mode", choices=("on", "off"), default="on")
    p.add_argument("--train-per-family", type=int, default=100)
    p.add_argument("--val-per-family", type=int, default=32)
    p.add_argument("--allow-capped-val", action="store_true",
                   help="Select every available row in validation families below the quota")
    p.add_argument("--seed", type=int, default=91427)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-graphs", type=int, default=4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--imitation-weight", type=float, default=0.1)
    p.add_argument("--consequence-only-epochs", type=int, default=1)
    p.add_argument("--batchnorm-mode", choices=("frozen", "train"), default="frozen")
    p.add_argument("--mask-std-at-or-below", type=float, default=0.0)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--progress-every", type=int, default=20)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
