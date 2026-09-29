#!/usr/bin/env python3
"""Replay a paired grouped A1/B0 consequence run on one evaluation device."""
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


RUN_HASHES = {
    "config.json": "config_sha256",
    "best.pt": "best_checkpoint_sha256",
    "last.pt": "last_checkpoint_sha256",
    "learning_curve.json": "learning_curve_sha256",
    "best_validation_rows.jsonl": "best_validation_rows_sha256",
}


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
        raise RuntimeError(f"Cannot load source module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checked_run(run_dir: Path, model: str) -> dict:
    status = read_json(run_dir / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Incomplete grouped {model} joint run")
    for name, key in RUN_HASHES.items():
        if sha256(run_dir / name) != status.get(key):
            raise ValueError(f"Grouped {model} joint artifact differs: {name}")
    config = read_json(run_dir / "config.json")
    if (config.get("stage") != "warm_start_joint_consequence_development_pilot" or
            config.get("args", {}).get("model") != model):
        raise ValueError(f"Grouped {model} joint identity differs")
    for name in ("baseline_validation.json", "first_graph_gradients.json"):
        if not (run_dir / name).is_file():
            raise ValueError(f"Grouped {model} joint artifact missing: {name}")
    return config


def selected_rows(cache, trainer, configurations: dict, scope: str) -> tuple[list, dict]:
    a1, b0 = configurations["a1"], configurations["b0"]
    if a1["val_selection"] != b0["val_selection"]:
        raise ValueError("Paired checkpoint-selection identities differ")
    args = a1["args"]
    if args.get("allow_capped_val", False):
        selected, receipt = trainer.select_rows(
            cache, "val", args["val_per_family"], args["seed"],
            allow_capped=True,
        )
    else:
        selected, receipt = trainer.select_rows(
            cache, "val", args["val_per_family"], args["seed"]
        )
    if receipt != a1["val_selection"]:
        raise ValueError("Current val cache differs from checkpoint selection")
    if scope == "selected":
        return selected, receipt
    all_rows = list(cache.rows("val"))
    keys = [str(row["identity"]["source_key"]) for row in all_rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate source key in grouped selection cache")
    selected_keys = {str(row["identity"]["source_key"]) for row in selected}
    if not selected_keys.issubset(keys):
        raise ValueError("Checkpoint-selection row absent from grouped val cache")
    rows = (all_rows if scope == "all" else
            [row for row in all_rows if str(row["identity"]["source_key"]) not in selected_keys])
    if not rows:
        raise ValueError(f"Grouped validation scope {scope} is empty")
    rows.sort(key=lambda row: int(row["identity"]["split_row_index"]))
    counts = Counter(str(row["identity"]["constraint_type"]) for row in rows)
    return rows, {"scope": scope, "rows": len(rows),
                  "per_family": dict(sorted(counts.items())),
                  "source_keys_sha256": hashlib.sha256(
                      "\n".join(str(row["identity"]["source_key"]) for row in rows).encode()
                  ).hexdigest(),
                  "checkpoint_selection_sha256": receipt["source_keys_sha256"]}


def grouped_roles(source: Path, cache_root: Path, model_cfg, rows: list) -> tuple[dict, dict]:
    import pyarrow.parquet as pq
    from modules.data_encoders import dataset_variant_name

    variant = dataset_variant_name(model_cfg.dataset_variant, model_cfg.min_occurrence)
    parquet = source / "data/interim" / variant / "df_val.parquet"
    manifest = read_json(cache_root / "val/manifest.json")
    samples = manifest["samples"]
    expected_path = str(parquet.relative_to(source))
    digest = sha256(parquet)
    for model in ("a1", "b0"):
        if (samples[model]["source_parquet"] != expected_path or
                samples[model]["parquet_sha256"] != digest):
            raise ValueError(f"Grouped {model} cache/source selection Parquet differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "constraint_type", "grouped_partition_role"])
    if table.num_rows != samples["a1"]["population_rows"]:
        raise ValueError("Grouped selection Parquet/cache population differs")
    values = {name: table[name].to_pylist() for name in table.column_names}
    roles = {}
    for row in rows:
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if index < 0 or index >= table.num_rows:
            raise ValueError("Grouped cache row index outside selection Parquet")
        for name in ("source_key", "source_index", "constraint_type"):
            if values[name][index] != identity[name]:
                raise ValueError(f"Grouped selection identity differs: {name}:{index}")
        role = values["grouped_partition_role"][index]
        if role not in ("selection_event", "selection_ordinary"):
            raise ValueError(f"Grouped selection contains forbidden role: {role}")
        if role == "selection_event" and identity["constraint_type"] != "conflictWith":
            raise ValueError("Grouped interaction event has another primary family")
        key = str(identity["source_key"])
        if key in roles:
            raise ValueError(f"Duplicate grouped selection source key: {key}")
        roles[key] = role
    return roles, {"parquet": expected_path, "parquet_sha256": digest,
                   "role_counts": dict(sorted(Counter(roles.values()).items()))}


def run(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    output = Path(args.output_dir).resolve()
    roots = {name: Path(getattr(args, name + "_directory")).resolve()
             for name in ("a1_run", "b0_run", "a1_parent", "b0_parent",
                          "a1_head", "b0_head", "train_cache", "val_cache")}
    trainer_source = Path(args.trainer_source).resolve()
    configurations = {
        name: checked_run(roots[name + "_run"], name) for name in ("a1", "b0")
    }
    for key in ("train_selection", "val_selection", "cache_provenance",
                "source_sha256", "source_commit"):
        if configurations["a1"][key] != configurations["b0"][key]:
            raise ValueError(f"Grouped A1/B0 joint runs differ in {key}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source,
                                     text=True).strip()
    if commit != configurations["a1"]["source_commit"]:
        raise ValueError("Grouped replay source checkout differs from completed runs")
    if sha256(trainer_source) != configurations["a1"]["source_sha256"]:
        raise ValueError("Grouped replay trainer source differs from completed runs")
    for name in ("a1", "b0"):
        config = configurations[name]
        for item, path in (("parent_config_sha256", roots[name + "_parent"] / "config.json"),
                           ("parent_checkpoint_sha256", roots[name + "_parent"] / "checkpoint.pth")):
            if sha256(path) != config[item]:
                raise ValueError(f"Grouped {name} parent differs: {item}")
        for file, item in (("config.json", "head_config_sha256"),
                           ("best.pt", "head_checkpoint_sha256"),
                           ("training_statistics.pt", "training_statistics_sha256")):
            if sha256(roots[name + "_head"] / file) != config["head"][item]:
                raise ValueError(f"Grouped {name} head differs: {file}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite grouped replay: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        trainer = load_module("grouped_replay_trainer", trainer_source)
        probe = load_module("grouped_replay_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("grouped_replay_cache", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("grouped_replay_evaluation", source / "src/09_eval.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=False)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        cache = probe.Cache(train_directory=roots["train_cache"],
                            val_directory=roots["val_cache"])
        for name in ("a1", "b0"):
            if cache.provenance != configurations[name]["cache_provenance"]:
                raise ValueError(f"Grouped {name} cache provenance differs")
        rows, selection = selected_rows(cache, trainer, configurations,
                                        args.validation_scope)
        parent_configs = {name: ModelConfig.from_mapping(
            read_json(roots[name + "_parent"] / "config.json")["model_config"])
            for name in ("a1", "b0")}
        role_map, role_receipt = grouped_roles(source, roots["val_cache"],
                                               parent_configs["a1"], rows)
        graphs = {}
        graph_receipts = {}
        for name in ("a1", "b0"):
            graphs[name], graph_receipts[name] = trainer.load_selected_graphs(
                source, parent_configs[name], "val", rows)
            if args.validation_scope == "selected":
                expected = (configurations["a1"]["graph_receipts"]["a1_val"]
                            if name == "a1" else
                            configurations["b0"]["graph_receipts"]["b0"]["val"])
                if graph_receipts[name] != expected:
                    raise ValueError(f"Grouped {name} selected graph shards differ")
        for name in ("a1", "b0"):
            model = evaluation.load_trained_model_for_eval(
                run_directory=roots[name + "_parent"],
                model_cfg=parent_configs[name], device=device)
            head, statistics, head_receipt = trainer.load_head(
                probe, name, source, cache, device,
                head_directory=roots[name + "_head"])
            if head_receipt != configurations[name]["head"]:
                raise ValueError(f"Grouped {name} head receipt differs")
            statistics = dict(statistics)
            statistics["mask_std_at_or_below"] = configurations[name]["args"]["mask_std_at_or_below"]
            checkpoint = torch.load(roots[name + "_run"] / "best.pt",
                                    map_location="cpu", weights_only=False)
            if checkpoint.get("config_sha256") != sha256(roots[name + "_run"] / "config.json"):
                raise ValueError(f"Grouped {name} best checkpoint/config mismatch")
            model.load_state_dict(checkpoint["model"])
            head.load_state_dict(checkpoint["head"])
            metrics, records = trainer.evaluate(
                model, head, name, rows, graphs["a1"], graphs["b0"],
                statistics, device, probe, cache_builder)
            if args.validation_scope == "selected":
                expected = configurations[name]["args"]["model"]
                if expected != name or abs(metrics["classification"]["macro_family"]["nll"] -
                                           read_json(roots[name + "_run"] / "status.json")["best_macro_nll"]) > 1e-6:
                    raise ValueError(f"Grouped {name} selected replay differs from saved best loss")
            atomic_json(output / f"{name}_metrics.json", metrics)
            write_rows(output / f"{name}_rows.jsonl", records)
            by_role = {}
            for role in ("selection_event", "selection_ordinary"):
                role_rows = [record for record in records
                             if role_map[str(record["identity"]["source_key"])] == role]
                by_role[role] = (probe.aggregate_rows(role_rows) if role_rows
                                 else {"rows": 0, "informative_rows": 0})
            atomic_json(output / f"{name}_by_role.json", by_role)
            print(json.dumps({"model": name, "rows": len(records),
                              "macro_family_nll": metrics["classification"]["macro_family"]["nll"]}),
                  flush=True)
            del model, head, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
        provenance = {"stage": "grouped_common_device_joint_replay",
                      "source_sha256": sha256(Path(__file__).resolve()),
                      "trainer_source_sha256": sha256(trainer_source),
                      "source_commit": configurations["a1"]["source_commit"],
                      "joint_runs": {name: {"config_sha256": sha256(roots[name + "_run"] / "config.json"),
                                           "best_sha256": sha256(roots[name + "_run"] / "best.pt")}
                                     for name in ("a1", "b0")},
                      "artifact_roots": {name: str(path) for name, path in roots.items()},
                      "cache_provenance": cache.provenance,
                      "selection": selection, "validation_scope": args.validation_scope,
                      "grouped_role_receipt": role_receipt,
                      "graph_receipts": graph_receipts, "device": str(device),
                      "rows_per_model": len(rows),
                      "interpretation_limit": "Grouped checkpoint-selection data are development data; confirmation outcomes remain sealed."}
        atomic_json(output / "provenance.json", provenance)
        atomic_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in
               ("provenance.json", "a1_metrics.json", "b0_metrics.json",
                "a1_rows.jsonl", "b0_rows.jsonl",
                "a1_by_role.json", "b0_by_role.json")}})
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__,
                                             "error": str(error),
                                             "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("source_root", "trainer_source", "a1_run_directory", "b0_run_directory",
                 "a1_parent_directory", "b0_parent_directory",
                 "a1_head_directory", "b0_head_directory",
                 "train_cache_directory", "val_cache_directory", "output_dir"):
        result.add_argument("--" + name.replace("_", "-"), required=True)
    result.add_argument("--validation-scope", choices=("selected", "remainder", "all"),
                        default="selected")
    result.add_argument("--device", default="cuda")
    result.add_argument("--cpu-threads", type=int, default=4)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
