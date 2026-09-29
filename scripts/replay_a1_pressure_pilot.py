#!/usr/bin/env python3
"""Replay pressure-on/off A1 best checkpoints on the same H100 validation graphs."""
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


def atomic_rows(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validation_partitions(cache, trainer, config: dict) -> tuple[list[dict], list[dict], dict]:
    selected, receipt = trainer.select_rows(
        cache, "val", config["args"]["val_per_family"], config["args"]["seed"]
    )
    if receipt != config["val_selection"]:
        raise ValueError("Selected validation identities differ from checkpoint training")
    all_rows = list(cache.rows("val"))
    keys = [str(row["identity"]["source_key"]) for row in all_rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Full validation cache has duplicate identities")
    selected_keys = {str(row["identity"]["source_key"]) for row in selected}
    if len(selected_keys) != len(selected) or not selected_keys.issubset(keys):
        raise ValueError("Selected validation keys are duplicated or missing")
    remainder = [row for row in all_rows if str(row["identity"]["source_key"]) not in selected_keys]
    selected.sort(key=lambda row: int(row["identity"]["split_row_index"]))
    remainder.sort(key=lambda row: int(row["identity"]["split_row_index"]))
    if len(selected) != 320 or len(remainder) != 960:
        raise ValueError("Unexpected selected/remainder sizes")
    counts = Counter(str(row["identity"]["constraint_type"]) for row in remainder)
    if len(counts) != 10 or set(counts.values()) != {96}:
        raise ValueError("Complementary validation families are not balanced")
    return selected, remainder, {
        "selected": receipt,
        "remainder_rows": len(remainder),
        "remainder_per_family": dict(sorted(counts.items())),
        "remainder_source_keys_sha256": hashlib.sha256(
            "\n".join(str(row["identity"]["source_key"]) for row in remainder).encode()
        ).hexdigest(),
    }


def verify_selected_replay(actual: list[dict], registered_path: Path) -> dict:
    with registered_path.open() as stream:
        registered = [json.loads(line) for line in stream]
    by_key = {str(row["identity"]["source_key"]): row for row in registered}
    if len(by_key) != len(registered) or len(by_key) != len(actual):
        raise ValueError("Registered and replay selected rows have different identities")
    changed = []
    max_known_contrast_difference = 0.0
    for row in actual:
        key = str(row["identity"]["source_key"])
        if key not in by_key or row["identity"] != by_key[key]["identity"]:
            raise ValueError("Replay selected identity differs from registered best row")
        if row["selection"]["0.0"]["candidate_index"] != by_key[key]["selection"]["0.0"]["candidate_index"]:
            changed.append(key)
        max_known_contrast_difference = max(
            max_known_contrast_difference,
            abs(float(row["known_contrast_accuracy"]) - float(by_key[key]["known_contrast_accuracy"])),
        )
    if changed or max_known_contrast_difference > 1e-4:
        raise ValueError(f"Selected replay differs from registered best rows: {len(changed)} changed choices, max contrast difference {max_known_contrast_difference}")
    return {"rows": len(actual), "changed_candidate_indices": 0,
            "max_known_contrast_difference": max_known_contrast_difference,
            "registered_rows_sha256": sha256(registered_path)}


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pressure replay: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        os.chdir(source)
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        trainer = load_module("a1_pressure_replay_trainer", study / "train_joint_consequence_pilot_v5.py")
        comparison = load_module("a1_pressure_replay_comparison", study / "compare_a1_pressure_pilot_v1.py")
        helper = load_module("a1_pressure_replay_helper", study / "compare_joint_consequence_pilot_v1.py")
        evaluation = load_module("a1_pressure_replay_evaluation", source / "src/09_eval.py")
        probe = load_module("a1_pressure_replay_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("a1_pressure_replay_cache", source / "scripts/build_factor_consequence_cache.py")
        from modules.config import ModelConfig

        directories = {"on": study / "joint_v1" / args.on_run_name,
                       "off": study / "joint_v1" / args.off_run_name}
        trainers = {"on": study / "train_joint_consequence_pilot_v4.py",
                    "off": study / "train_joint_consequence_pilot_v5.py"}
        configs = {}
        for mode in ("on", "off"):
            configs[mode], _ = comparison.verify_run(directories[mode], trainers[mode], mode=mode)
        comparison.verify_matched(configs["on"], configs["off"])
        torch.set_num_threads(args.cpu_threads)
        device = torch.device(args.device)
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        if configs["on"]["cache_provenance"] != cache.provenance:
            raise ValueError("Validation cache provenance differs from training")
        selected, remainder, partition = validation_partitions(cache, trainer, configs["on"])
        parent = study / "parents/a1"
        parent_config = parent / "config.json"
        parent_checkpoint = parent / "checkpoint.pth"
        if (sha256(parent_config) != configs["on"]["parent_config_sha256"]
                or sha256(parent_checkpoint) != configs["on"]["parent_checkpoint_sha256"]):
            raise ValueError("A1 parent differs from pressure pilots")
        model_cfg = ModelConfig.from_mapping(json.loads(parent_config.read_text())["model_config"])
        all_rows = sorted(selected + remainder, key=lambda row: int(row["identity"]["split_row_index"]))
        graphs, graph_receipt = trainer.load_selected_graphs(source, model_cfg, "val", all_rows)
        registered_shards = {
            item["path"]: item["sha256"]
            for item in configs["on"]["graph_receipts"]["a1_val"]["checked_shards"]
        }
        replay_shards = {item["path"]: item["sha256"] for item in graph_receipt["checked_shards"]}
        if (graph_receipt["graph_manifest_sha256"]
                != configs["on"]["graph_receipts"]["a1_val"]["graph_manifest_sha256"]
                or any(replay_shards.get(path) != digest for path, digest in registered_shards.items())):
            raise ValueError("Replay graph shards differ from registered training graph shards")
        compact = {}
        checks = {}
        records = {}
        atomic_json(output / "status.json", {"status": "running", "completed_modes": []})
        for mode in ("on", "off"):
            model = evaluation.load_trained_model_for_eval(
                run_directory=parent, model_cfg=model_cfg, device=device
            )
            head, statistics, head_receipt = trainer.load_head(probe, "a1", study, cache, device)
            if head_receipt != configs[mode]["head"]:
                raise ValueError(f"Pressure-{mode} head provenance differs")
            statistics = dict(statistics)
            statistics["mask_std_at_or_below"] = configs[mode]["args"]["mask_std_at_or_below"]
            checkpoint = torch.load(directories[mode] / "best.pt", map_location="cpu", weights_only=False)
            if checkpoint["config_sha256"] != sha256(directories[mode] / "config.json"):
                raise ValueError(f"Pressure-{mode} checkpoint/config mismatch")
            model.load_state_dict(checkpoint["model"])
            head.load_state_dict(checkpoint["head"])
            trainer.set_pressure_mode(model, "a1", mode)
            selected_metrics, selected_records = trainer.evaluate(
                model, head, "a1", selected, graphs, {}, statistics, device, probe, cache_builder
            )
            original_curve = json.loads((directories[mode] / "learning_curve.json").read_text())
            best_epoch = int(checkpoint["epoch"])
            trained_nll = next(item["validation"]["classification"]["macro_family"]["nll"]
                               for item in original_curve if int(item["epoch"]) == best_epoch)
            replay_nll = selected_metrics["classification"]["macro_family"]["nll"]
            if abs(replay_nll - trained_nll) > 1e-4:
                raise ValueError(f"Pressure-{mode} selected replay NLL differs from training")
            checks[mode] = verify_selected_replay(
                selected_records, directories[mode] / "best_validation_rows.jsonl"
            )
            checks[mode]["nll_difference"] = replay_nll - trained_nll
            remainder_metrics, remainder_records = trainer.evaluate(
                model, head, "a1", remainder, graphs, {}, statistics, device, probe, cache_builder
            )
            atomic_json(output / f"{mode}_metrics.json", remainder_metrics)
            atomic_rows(output / f"{mode}_rows.jsonl", remainder_records)
            compact[mode] = helper.compact_summary(remainder_metrics)
            records[mode] = remainder_records
            atomic_json(output / "status.json", {"status": "running", "completed_modes": list(compact)})
            print(json.dumps({"mode": mode, "remainder_nll": remainder_metrics["classification"]["macro_family"]["nll"],
                              "remainder_repair": remainder_metrics["selection"]["0.0"]["primary_fix"]}), flush=True)
            del model, head, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
        paired = helper.pair_rows(
            {str(row["identity"]["source_key"]): row for row in records["on"]},
            {str(row["identity"]["source_key"]): row for row in records["off"]},
        )
        raw_deltas = helper.paired_bootstrap(paired, draws=args.bootstrap_draws, seed=args.seed)
        deltas = {
            metric: {"pressure_on": item["a1"], "pressure_off": item["b0"],
                     "delta_on_minus_off": item["delta_a1_minus_b0"],
                     "bootstrap_ci95": item["bootstrap_ci95"],
                     "higher_is_better": item["higher_is_better"],
                     "bootstrap_draws_valid": item["bootstrap_draws_valid"]}
            for metric, item in raw_deltas.items()
        }
        provenance = {
            "stage": "common_device_a1_pressure_remainder_replay",
            "interpretation_limit": "The validation cache was previously inspected; this remainder was excluded from checkpoint selection but is not a fresh test. The arms warm-started the same pressure-on parent and head.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "trainer_source_sha256": sha256(study / "train_joint_consequence_pilot_v5.py"),
            "comparison_source_sha256": sha256(study / "compare_a1_pressure_pilot_v1.py"),
            "helper_source_sha256": sha256(study / "compare_joint_consequence_pilot_v1.py"),
            "run_config_sha256": {mode: sha256(directories[mode] / "config.json") for mode in ("on", "off")},
            "run_status_sha256": {mode: sha256(directories[mode] / "status.json") for mode in ("on", "off")},
            "best_checkpoint_sha256": {mode: sha256(directories[mode] / "best.pt") for mode in ("on", "off")},
            "cache_provenance": cache.provenance,
            "graph_receipt": graph_receipt,
            "validation_partition": partition,
            "selected_replay_checks": checks,
            "device": str(device), "rows_per_mode": len(remainder),
        }
        atomic_json(output / "provenance.json", provenance)
        atomic_json(output / "comparison.json", {
            "stage": "paired_a1_pressure_remainder_development_comparison",
            "provenance_sha256": sha256(output / "provenance.json"),
            "rows": len(paired), "common_device": compact,
            "bootstrap": {"method": "paired family-stratified source-row resampling",
                          "draws": args.bootstrap_draws, "seed": args.seed},
            "paired_deltas": deltas,
        })
        status = {"status": "complete", "completed_at": datetime.now(timezone.utc).isoformat()}
        for name in ("provenance.json", "comparison.json", "on_metrics.json", "off_metrics.json",
                     "on_rows.jsonl", "off_rows.jsonl"):
            status[name.replace(".", "_") + "_sha256"] = sha256(output / name)
        atomic_json(output / "status.json", status)
        print(json.dumps({"status": "complete", "rows": len(paired),
                          "on_nll": compact["on"]["classification_macro_family"]["nll"],
                          "off_nll": compact["off"]["classification_macro_family"]["nll"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--on-run-name", default="a1-100x32-seed91427")
    parser.add_argument("--off-run-name", default="a1-pressureoff-100x32-seed91427-v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=91427)
    run(parser.parse_args())
