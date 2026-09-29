#!/usr/bin/env python3
"""Build hash-bound, full-label validation row patches for expanded oneOf pools."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_expansion(directory: Path) -> tuple[dict, dict[str, dict]]:
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError("Expansion has not completed")
    for name in ("summary.json", "rows.jsonl"):
        if sha256(directory / name) != status[name.split(".")[0] + "_sha256"]:
            raise ValueError(f"Expansion hash mismatch: {name}")
    summary = json.loads((directory / "summary.json").read_text())
    records = [json.loads(line) for line in (directory / "rows.jsonl").open()]
    by_key = {str(record["identity"]["source_key"]): record for record in records}
    if (summary["selection"]["mode"] != "oneof-sha" or summary["cap"] != 16
            or summary["rows"] != 96 or len(by_key) != 96):
        raise ValueError("Expected 96 unique expanded oneOf validation rows at cap 16")
    return summary, by_key


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite oneOf row extension: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        expansion_dir = Path(args.expansion_dir).resolve()
        expansion_summary, expanded = verify_expansion(expansion_dir)
        source = study / "source"
        os.chdir(source)
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        trainer = load_module("oneof_extension_trainer", study / "train_joint_consequence_pilot_v4.py")
        probe = load_module("oneof_extension_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("oneof_extension_cache", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("oneof_extension_evaluation", source / "src/09_eval.py")
        recoder_path = study / "recode_factor_consequence_cache_v1.py"
        recoder = load_module("oneof_extension_recoder", recoder_path)
        from modules.candidates import score_candidates_from_logits
        from modules.config import ModelConfig
        from modules.identity_metrics import semantic_fidelity
        from modules.inference_policy import InferencePolicy
        from modules.repair_eval import evaluate_paper_metric_instance

        torch.set_num_threads(args.cpu_threads)
        inference = InferencePolicy("fp32", deterministic=True)
        inference.prepare_environment()
        device = torch.device(args.device)
        inference.configure(device)
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        cache_manifest = json.loads((study / "cache_val_v2/manifest.json").read_text())
        derived = cache_manifest["derived_cache"]
        parent_checkpoint_path = study / "parents/a1/checkpoint.pth"
        if (derived["feature_dim"] != 412
                or derived["recoder_sha256"] != sha256(recoder_path)
                or derived["frozen_a1_checkpoint_sha256"] != sha256(parent_checkpoint_path)):
            raise ValueError("Frozen action feature recoder differs from cache contract")
        parent_checkpoint = torch.load(parent_checkpoint_path, map_location="cpu", weights_only=False)
        action_features = recoder.DecoderActionFeatures(
            parent_checkpoint, projection_seed=derived["projection_seed"])
        if action_features.projection_sha256 != derived["projection_sha256"]:
            raise ValueError("Frozen action feature projection differs from cache")
        rows = [row for row in cache.rows("val")
                if str(row["identity"]["source_key"]) in expanded]
        rows.sort(key=lambda row: int(row["identity"]["split_row_index"]))
        if (len(rows) != 96 or {str(row["identity"]["source_key"]) for row in rows} != set(expanded)
                or any(row["identity"]["constraint_type"] != "oneOf" for row in rows)):
            raise ValueError("Expansion identities do not match oneOf validation cache")
        configs = {kind: ModelConfig.from_mapping(json.loads(
            (study / "parents" / kind / "config.json").read_text())["model_config"])
            for kind in ("a1", "b0")}
        graphs = {}
        graph_receipts = {}
        models = {}
        for kind in ("a1", "b0"):
            graphs[kind], graph_receipts[kind] = trainer.load_selected_graphs(
                source, configs[kind], "val", rows)
            models[kind] = evaluation.load_trained_model_for_eval(
                run_directory=study / "parents" / kind,
                model_cfg=configs[kind], device=device).eval()
        symbolic = evaluation._maybe_prepare_global_support(
            configs["a1"].dataset_variant, configs["a1"].min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Original symbolic support is unavailable")
        patches = []
        max_edit_prefix_difference = 0.0
        origin_counts = Counter()
        atomic_json(output / "status.json", {"status": "running", "processed": 0,
                                             "total": len(rows)})
        with torch.inference_mode():
            for offset, row in enumerate(rows, 1):
                identity = row["identity"]
                key = str(identity["source_key"])
                expansion = expanded[key]
                if expansion["identity"] != identity:
                    raise ValueError(f"Expansion/cache identity differs: {key}")
                index = int(identity["split_row_index"])
                candidates = [list(map(int, item["slots"]))
                              for item in expansion["candidates"]]
                if len(candidates) != expansion["generated_count"] or not 8 <= len(candidates) <= 16:
                    raise ValueError(f"Unexpected candidate count: {key}")
                old = row["candidates"].tolist()
                if candidates[:len(old)] != old:
                    raise ValueError(f"Registered eight-action prefix changed: {key}")
                candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device)
                edit_recomputed = action_features(candidate_tensor.cpu())
                if edit_recomputed.shape[1:] != row["candidate_edit"].shape[1:]:
                    raise ValueError(f"Candidate edit width differs: {key}")
                max_edit_prefix_difference = max(max_edit_prefix_difference,
                    float((edit_recomputed[:len(old)] - row["candidate_edit"].float()).abs().max()))
                if not torch.equal(edit_recomputed[:len(old)], row["candidate_edit"]):
                    raise ValueError(f"Frozen decoder action features changed for prefix: {key}")
                edit = torch.cat([row["candidate_edit"].float(),
                                  edit_recomputed[len(old):]], dim=0)
                scores = {}
                for kind in ("a1", "b0"):
                    output_logits = models[kind].forward_for_evaluation(
                        Batch.from_data_list([graphs[kind][index]]).to(device)
                    )["edit_logits"][0].float().cpu()
                    new_scores = score_candidates_from_logits(
                        output_logits, candidate_tensor.cpu())
                    scores[kind] = torch.cat([row[f"{kind}_scores"].float(),
                                              new_scores[len(old):]], dim=0)
                source_row = symbolic.rows[index]
                details = symbolic.evaluator.evaluate_candidates(
                    source_row, candidates=candidates, primary_factor_index=None)
                if len(details) != len(candidates):
                    raise ValueError(f"Symbolic candidate count differs: {key}")
                pre = row["pre_outcome"].tolist()
                primary = int(row["primary_factor_index"])
                outcomes, base, events, fidelity = [], [], [], []
                secondary = [j for j, value in enumerate(pre) if j != primary and value == 1]
                for candidate_index, (slots, detail, expanded_item) in enumerate(
                        zip(candidates, details, expansion["candidates"])):
                    if list(detail["local_constraint_ids"]) != row["factor_ids"].tolist():
                        raise ValueError(f"Constraint identities differ: {key}")
                    values = cache_builder.encode_outcomes(
                        detail["post_checkable"], detail["post_satisfied"])
                    if cache_builder.encode_outcomes(
                            detail["pre_checkable"], detail["pre_satisfied"]) != pre:
                        raise ValueError(f"Pre-state labels differ: {key}")
                    paper = evaluate_paper_metric_instance(
                        row=source_row, evaluator=symbolic.evaluator,
                        candidate_slots=slots, constraint_type="oneOf",
                        row_index=index, none_class=0, details=detail)
                    kept = bool(paper["post_base_present"])
                    lost = sum(old != 2 and new == 2 for old, new in zip(pre, values))
                    regressions = sum(values[j] == 0 for j in secondary)
                    if (values[primary] == 1) != expanded_item["primary_fix"] or (
                            kept != expanded_item["base_preserved"]
                            or lost != expanded_item["lost_checkable"]
                            or regressions != expanded_item["secondary_regressions"]):
                        raise ValueError(f"Expanded symbolic audit differs: {key}:{candidate_index}")
                    if candidate_index < len(old) and (
                            values != row["candidate_outcome"][candidate_index].tolist()
                            or kept != bool(row["base_preserved"][candidate_index])):
                        raise ValueError(f"Registered symbolic cache differs: {key}:{candidate_index}")
                    outcomes.append(values)
                    base.append(kept)
                    events.append(paper["events"])
                    fidelity.append(semantic_fidelity(
                        source_row, slots, symbolic.evaluator.output_vocabulary))
                    origin_counts[expanded_item["origin"]] += 1
                patches.append({"identity": identity,
                    "candidate_pool_sha256": cache_builder.digest_json(candidates),
                    "candidates": candidate_tensor.cpu(),
                    "candidate_sources": [item["origin"] for item in expansion["candidates"]],
                    "candidate_outcome": torch.tensor(outcomes, dtype=torch.long),
                    "base_preserved": torch.tensor(base, dtype=torch.bool),
                    "candidate_edit": edit,
                    "a1_scores": scores["a1"], "b0_scores": scores["b0"],
                    "candidate_events": events,
                    "candidate_fidelity": fidelity})
                if offset % 8 == 0 or offset == len(rows):
                    atomic_json(output / "status.json", {"status": "running",
                                                         "processed": offset,
                                                         "total": len(rows),
                                                         "updated_at": datetime.now(timezone.utc).isoformat()})
                    print(json.dumps({"processed": offset, "total": len(rows)}), flush=True)
        patch_path = output / "extensions.pt"
        temporary = output / "extensions.pt.tmp"
        torch.save({"schema_version": 1, "rows": patches}, temporary)
        os.replace(temporary, patch_path)
        summary = {"stage": "oneof_cap16_complete_validation_row_extension",
                   "interpretation_limit": "Already-inspected development validation and unverified factual truth of replacement objects.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "recoder_sha256": sha256(recoder_path),
                   "projection_sha256": action_features.projection_sha256,
                   "expansion_status_sha256": sha256(expansion_dir / "status.json"),
                   "expansion_rows_sha256": sha256(expansion_dir / "rows.jsonl"),
                   "cache_provenance": cache.provenance,
                   "graph_receipts": graph_receipts,
                   "parent_checkpoint_sha256": {kind: sha256(study / "parents" / kind / "checkpoint.pth")
                                                for kind in models},
                   "rows": len(patches),
                   "identity_sha256": hashlib.sha256("\n".join(
                       str(patch["identity"]["source_key"]) for patch in patches).encode()).hexdigest(),
                   "candidate_count_range": [min(patch["candidates"].size(0) for patch in patches),
                                             max(patch["candidates"].size(0) for patch in patches)],
                   "origin_counts": dict(origin_counts),
                   "max_edit_prefix_difference": max_edit_prefix_difference,
                   "device": str(device), "precision": "fp32"}
        atomic_json(output / "summary.json", summary)
        atomic_json(output / "status.json", {"status": "complete",
                                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                                 "summary_sha256": sha256(output / "summary.json"),
                                                 "extensions_sha256": sha256(patch_path)})
        print(json.dumps({"status": "complete", "rows": len(patches),
                          "candidate_count_range": summary["candidate_count_range"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                                 "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--expansion-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    run(parser.parse_args())
