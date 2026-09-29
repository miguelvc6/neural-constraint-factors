#!/usr/bin/env python3
"""Replay the two expanded-oneOf final checkpoints on the same A30 device."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch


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


def write_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite paired replay: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        trainer = load_module("oneof_paired_trainer", study / "train_joint_consequence_pilot_v4.py")
        rank = load_module("oneof_paired_rank", study / "train_oneof_expanded_rank_pilot_v2.py")
        compare = load_module("oneof_paired_compare", study / "compare_oneof_expanded_rank_pilot_v1.py")
        replay = load_module("oneof_paired_replay", study / "evaluate_expanded_oneof_policy_v1.py")
        policy_module = load_module("oneof_paired_policy", study / "audit_oneof_replacement_policy_v1.py")
        probe = load_module("oneof_paired_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("oneof_paired_cache", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("oneof_paired_eval", source / "src/09_eval.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        directories = {"a1": study / args.a1_dir, "b0": study / args.b0_dir}
        runs = {kind: compare.read_run(directory) for kind, directory in directories.items()}
        keys = compare.assert_matched(runs["a1"], runs["b0"])
        torch.set_num_threads(args.cpu_threads)
        inference = InferencePolicy("fp32", deterministic=False)
        inference.prepare_environment()
        device = torch.device(args.device)
        inference.configure(device)
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        selected, receipt = trainer.select_rows(cache, "val", 32, 91427)
        if receipt != runs["a1"]["config"]["selected_val_receipt"]:
            raise ValueError("Checkpoint-selection identities differ")
        excluded = {str(row["identity"]["source_key"]) for row in selected}
        val = [row for row in cache.rows("val")
               if row["identity"]["constraint_type"] == "oneOf"
               and str(row["identity"]["source_key"]) not in excluded]
        val, extension = rank.overlay_rows(
            val, study / "oneof_val_extension_remainder96_cap16_v2",
            cache.provenance, 96)
        if extension != runs["a1"]["config"]["val_extension"] or set(keys) != {
                str(row["identity"]["source_key"]) for row in val}:
            raise ValueError("Replay validation candidate pool differs")
        a1_cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        b0_cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/b0/config.json").read_text())["model_config"])
        a1_graphs, a1_graph_receipt = trainer.load_selected_graphs(source, a1_cfg, "val", val)
        b0_graphs, b0_graph_receipt = trainer.load_selected_graphs(source, b0_cfg, "val", val)
        original_selection = probe.selection_metrics
        probe.selection_metrics = lambda probability, row, weights=(0.0,): replay.replacement_selection_metrics(
            probability, row, probe=probe,
            action_rule=policy_module.structural_replacement,
            original_selection=original_selection)
        results, agreements = {}, {}
        for kind in ("a1", "b0"):
            config = runs[kind]["config"]
            parent = study / "parents" / kind
            parent_config = parent / "config.json"
            parent_checkpoint = parent / "checkpoint.pth"
            if (sha256(parent_config) != config["parent_config_sha256"]
                    or sha256(parent_checkpoint) != config["parent_checkpoint_sha256"]):
                raise ValueError(f"{kind} parent differs")
            model_cfg = a1_cfg if kind == "a1" else b0_cfg
            model = evaluation.load_trained_model_for_eval(
                run_directory=parent, model_cfg=model_cfg, device=device)
            head, statistics, head_receipt = trainer.load_head(probe, kind, study, cache, device)
            if head_receipt != config["head"]:
                raise ValueError(f"{kind} head differs")
            initial_dir = (study / "incoming_h100_joint_v1" / "a1-100x32-seed91427"
                           if kind == "a1" else study / "joint_v1" / "b0-100x32-seed91427")
            initial_config_path = initial_dir / "config.json"
            if sha256(initial_config_path) != config["initial_config_sha256"]:
                raise ValueError(f"{kind} warm-start config differs")
            initial_config = json.loads(initial_config_path.read_text())
            statistics = dict(statistics)
            statistics["mask_std_at_or_below"] = initial_config["args"]["mask_std_at_or_below"]
            checkpoint_path = directories[kind] / f"epoch{runs[kind]['status']['epochs']}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint["config_sha256"] != sha256(directories[kind] / "config.json"):
                raise ValueError(f"{kind} final checkpoint/config mismatch")
            model.load_state_dict(checkpoint["model"])
            head.load_state_dict(checkpoint["head"])
            metrics, rows = trainer.evaluate(model, head, kind, val, a1_graphs, b0_graphs,
                                             statistics, device, probe, cache_builder)
            previous = runs[kind]["final_rows"]
            agreement = sum(previous[str(row["identity"]["source_key"])]["selection"]["replacement"]["candidate_index"]
                            == row["selection"]["replacement"]["candidate_index"] for row in rows)
            agreements[kind] = {"same_selected_candidate_as_original_host": agreement,
                                "rows": len(rows)}
            results[kind] = {"metrics": metrics, "rows": rows}
            atomic_json(output / f"{kind}_metrics.json", metrics)
            write_rows(output / f"{kind}_rows.jsonl", rows)
            atomic_json(output / "status.json", {"status": "running", "completed_model": kind})
            del model, head, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
        summary = {"stage": "common_device_matched_oneof_rank_pilot_replay",
                   "a1": replay.compact_oneof(results["a1"]["rows"], probe),
                   "b0": replay.compact_oneof(results["b0"]["rows"], probe),
                   "original_host_action_agreement": agreements,
                   "interpretation_limit": "Warm-started models and inspected development validation; structural replacement truth is not established."}
        atomic_json(output / "comparison.json", summary)
        provenance = {"source_sha256": sha256(Path(__file__).resolve()),
                      "a1_status_sha256": sha256(directories["a1"] / "status.json"),
                      "b0_status_sha256": sha256(directories["b0"] / "status.json"),
                      "trainer_source_sha256": sha256(study / "train_joint_consequence_pilot_v4.py"),
                      "rank_source_sha256": sha256(study / "train_oneof_expanded_rank_pilot_v2.py"),
                      "policy_source_sha256": sha256(study / "audit_oneof_replacement_policy_v1.py"),
                      "extension": extension,
                      "a1_graph_receipt": a1_graph_receipt,
                      "b0_graph_receipt": b0_graph_receipt,
                      "rows_per_model": len(val), "device": str(device)}
        atomic_json(output / "provenance.json", provenance)
        atomic_json(output / "status.json", {"status": "complete",
                                             "completed_at": datetime.now(timezone.utc).isoformat(),
                                             **{f"{name}_sha256": sha256(output / name)
                                                for name in ("provenance.json", "comparison.json",
                                                             "a1_metrics.json", "b0_metrics.json",
                                                             "a1_rows.jsonl", "b0_rows.jsonl")}})
        print(json.dumps({"status": "complete", "a1_fixes": summary["a1"]["selection"]["replacement"]["primary_fixes"],
                          "b0_fixes": summary["b0"]["selection"]["replacement"]["primary_fixes"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--a1-dir", required=True)
    p.add_argument("--b0-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpu-threads", type=int, default=4)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
