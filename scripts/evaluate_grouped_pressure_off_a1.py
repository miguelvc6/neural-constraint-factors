#!/usr/bin/env python3
"""Replay one independently trained pressure-off A1 on grouped selection rows.

The paired A1/B0 evaluator assumes both arms use one cache. This replay reads
the pressure-off cache and joint run, retaining the same grouped role labels
and row format so the pressure-on/off comparison can pair original identities.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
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
    source = Path(args.source_root).resolve()
    trainer_source = Path(args.trainer_source).resolve()
    roots = {name: Path(getattr(args, name + "_directory")).resolve()
             for name in ("a1_run", "a1_parent", "b0_parent", "a1_head",
                          "train_cache", "val_cache")}
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    helper_source = Path(args.paired_replay_helper).resolve()
    paired = load_module("pressure_off_grouped_helpers", helper_source)
    config = paired.checked_run(roots["a1_run"], "a1")
    if (config.get("args", {}).get("pressure_mode") != "off" or
            config.get("parent_pressure_enabled") is not False or
            sha256(trainer_source) != config.get("source_sha256") or
            subprocess.check_output(["git", "rev-parse", "HEAD"],
                cwd=source, text=True).strip() != config.get("source_commit")):
        raise ValueError("Pressure-off joint trainer or frozen source differs")
    for name, path in (
        ("parent_config_sha256", roots["a1_parent"] / "config.json"),
        ("parent_checkpoint_sha256", roots["a1_parent"] / "checkpoint.pth"),
        ("head_config_sha256", roots["a1_head"] / "config.json"),
        ("head_checkpoint_sha256", roots["a1_head"] / "best.pt"),
        ("training_statistics_sha256", roots["a1_head"] / "training_statistics.pt"),
    ):
        expected = config["head"][name] if name.startswith("head_") or name == "training_statistics_sha256" else config[name]
        if sha256(path) != expected:
            raise ValueError(f"Pressure-off replay artifact differs: {name}")
    manifest_paths = [roots[split + "_cache"] / "manifest.json"
                      for split in ("train", "val")]
    manifests = [read_json(path) for path in manifest_paths]
    if (manifests[0] != manifests[1] or
            manifests[0].get("derived_cache", {}).get("kind") !=
            "pressure_off_fixed_candidate_reextraction_v1"):
        raise ValueError("Pressure-off train and val cache contracts differ")
    for name, directory in (("a1", roots["a1_parent"]),
                            ("b0", roots["b0_parent"])):
        parent = {"config_sha256": sha256(directory / "config.json"),
                  "checkpoint_sha256": sha256(directory / "checkpoint.pth")}
        if manifests[0]["parents"][name] != parent:
            raise ValueError(f"Pressure-off replay {name} parent/cache differs")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        trainer = load_module("pressure_off_grouped_trainer", trainer_source)
        probe = load_module("pressure_off_grouped_probe",
                            source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("pressure_off_grouped_cache_builder",
                                    source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("pressure_off_grouped_eval", source / "src/09_eval.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=False)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        cache = probe.Cache(train_directory=roots["train_cache"],
                            val_directory=roots["val_cache"])
        if cache.provenance != config["cache_provenance"]:
            raise ValueError("Pressure-off joint cache provenance differs")
        select_args = config["args"]
        selected, selected_receipt = trainer.select_rows(
            cache, "val", select_args["val_per_family"], select_args["seed"],
            allow_capped=select_args.get("allow_capped_val", False))
        if selected_receipt != config["val_selection"]:
            raise ValueError("Pressure-off checkpoint-selection identities differ")
        if args.validation_scope == "selected":
            rows = selected
        else:
            all_rows = list(cache.rows("val"))
            selected_keys = {str(row["identity"]["source_key"]) for row in selected}
            rows = (all_rows if args.validation_scope == "all" else
                    [row for row in all_rows
                     if str(row["identity"]["source_key"]) not in selected_keys])
        if not rows:
            raise ValueError("Pressure-off replay selection is empty")
        rows.sort(key=lambda row: int(row["identity"]["split_row_index"]))
        source_keys = [str(row["identity"]["source_key"]) for row in rows]
        if len(set(source_keys)) != len(source_keys):
            raise ValueError("Duplicate pressure-off replay source key")
        selection = {"scope": args.validation_scope, "rows": len(rows),
            "per_family": dict(sorted(Counter(str(row["identity"]["constraint_type"])
                                               for row in rows).items())),
            "source_keys_sha256": hashlib.sha256("\n".join(source_keys).encode()).hexdigest(),
            "checkpoint_selection_sha256": selected_receipt["source_keys_sha256"]}
        cfg = ModelConfig.from_mapping(read_json(roots["a1_parent"] / "config.json")["model_config"])
        roles, role_receipt = paired.grouped_roles(source, roots["val_cache"], cfg, rows)
        graphs, graph_receipt = trainer.load_selected_graphs(source, cfg, "val", rows)
        if args.validation_scope == "selected" and graph_receipt != config["graph_receipts"]["a1_val"]:
            raise ValueError("Pressure-off selected graph shards differ from joint run")
        model = evaluation.load_trained_model_for_eval(
            run_directory=roots["a1_parent"], model_cfg=cfg, device=device)
        if getattr(model, "_pressure_enabled", True):
            raise ValueError("Pressure-off replay parent enabled messages")
        head, statistics, head_receipt = trainer.load_head(
            probe, "a1", source, cache, device, head_directory=roots["a1_head"])
        if head_receipt != config["head"]:
            raise ValueError("Pressure-off head receipt differs from joint run")
        statistics = dict(statistics)
        statistics["mask_std_at_or_below"] = select_args["mask_std_at_or_below"]
        checkpoint = torch.load(roots["a1_run"] / "best.pt",
                                map_location="cpu", weights_only=False)
        if checkpoint.get("config_sha256") != sha256(roots["a1_run"] / "config.json"):
            raise ValueError("Pressure-off best checkpoint/config mismatch")
        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        metrics, records = trainer.evaluate(model, head, "a1", rows, graphs,
                                            {}, statistics, device, probe, cache_builder)
        if (args.validation_scope == "selected" and
                abs(metrics["classification"]["macro_family"]["nll"] -
                    read_json(roots["a1_run"] / "status.json")["best_macro_nll"]) > 1e-6):
            raise ValueError("Pressure-off selected replay differs from saved best loss")
        atomic_json(output / "a1_metrics.json", metrics)
        write_rows(output / "a1_rows.jsonl", records)
        by_role = {}
        for role in ("selection_event", "selection_ordinary"):
            subset = [record for record in records
                      if roles[str(record["identity"]["source_key"])] == role]
            by_role[role] = (probe.aggregate_rows(subset) if subset else
                             {"rows": 0, "informative_rows": 0})
        atomic_json(output / "a1_by_role.json", by_role)
        provenance = {"stage": "grouped_pressure_off_a1_replay",
            "source_sha256": sha256(Path(__file__).resolve()),
            "paired_replay_helper_sha256": sha256(helper_source),
            "trainer_source_sha256": sha256(trainer_source),
            "source_commit": config["source_commit"],
            "joint_run": {"config_sha256": sha256(roots["a1_run"] / "config.json"),
                          "best_sha256": sha256(roots["a1_run"] / "best.pt")},
            "artifact_roots": {name: str(path) for name, path in roots.items()},
            "cache_provenance": cache.provenance,
            "candidate_pool_origin": manifests[0]["derived_cache"]["candidate_pool_origin"],
            "source_cache_root_manifest_sha256": manifests[0]["derived_cache"]["source_root_manifest_sha256"],
            "selection": selection, "validation_scope": args.validation_scope,
            "grouped_role_receipt": role_receipt, "graph_receipt": graph_receipt,
            "device": str(device), "rows": len(rows),
            "interpretation_limit": "Development selection, conditional on a pressure-on proposal pool; confirmation sealed."}
        atomic_json(output / "provenance.json", provenance)
        atomic_json(output / "status.json", {"status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in
               ("provenance.json", "a1_metrics.json", "a1_rows.jsonl", "a1_by_role.json")}})
        print(json.dumps({"status": "complete", "rows": len(rows),
            "macro_family_nll": metrics["classification"]["macro_family"]["nll"]}),
            flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
            "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("source_root", "trainer_source", "a1_run_directory",
                 "a1_parent_directory", "b0_parent_directory", "a1_head_directory",
                 "train_cache_directory", "val_cache_directory", "output_dir"):
        result.add_argument("--" + name.replace("_", "-"), required=True)
    result.add_argument("--paired-replay-helper", required=True)
    result.add_argument("--validation-scope", choices=("selected", "remainder", "all"),
                        default="all")
    result.add_argument("--device", default="cuda")
    result.add_argument("--cpu-threads", type=int, default=4)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
