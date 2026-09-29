#!/usr/bin/env python3
"""Compare matched pressure-on/off A1 joint pilots on the H100 validation sample.

Both arms start from the same pressure-on parent and consequence head. Turning
messages off changes the initial representation, so this is an adaptation
diagnostic rather than an isolated mechanism or full-training comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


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


def verify_run(directory: Path, script: Path, *, mode: str) -> tuple[dict, dict]:
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError(f"Pressure-{mode} pilot is not complete")
    for name, key in RUN_HASHES.items():
        if sha256(directory / name) != status.get(key):
            raise ValueError(f"Pressure-{mode} completion hash mismatch: {name}")
    config = json.loads((directory / "config.json").read_text())
    if (config["stage"] != "warm_start_joint_consequence_development_pilot"
            or config["args"]["model"] != "a1"
            or config["args"].get("pressure_mode", "on") != mode):
        raise ValueError(f"Pressure-{mode} run identity differs")
    if sha256(script) != config["source_sha256"]:
        raise ValueError(f"Pressure-{mode} trainer source hash mismatch")
    return config, status


def verify_matched(on: dict, off: dict) -> None:
    for key in (
        "source_commit", "cache_provenance", "parent_config_sha256",
        "parent_checkpoint_sha256", "head", "train_selection", "val_selection",
        "masked_train_constant_dimensions", "graph_receipts", "optimizer",
        "loss", "batchnorm_mode",
    ):
        if on[key] != off[key]:
            raise ValueError(f"Pressure arms differ in {key}")
    on_args = {k: v for k, v in on["args"].items() if k not in {"output_dir", "pressure_mode"}}
    off_args = {k: v for k, v in off["args"].items() if k not in {"output_dir", "pressure_mode"}}
    if on_args != off_args:
        raise ValueError("Pressure arms have different optimization or selection arguments")


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pressure comparison: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        helper_path = study / "compare_joint_consequence_pilot_v1.py"
        helper = load_module("pressure_pilot_comparison_helper", helper_path)
        directories = {
            "on": study / "joint_v1" / args.on_run_name,
            "off": study / "joint_v1" / args.off_run_name,
        }
        trainers = {
            "on": study / "train_joint_consequence_pilot_v4.py",
            "off": study / "train_joint_consequence_pilot_v5.py",
        }
        configs = {}
        statuses = {}
        curves = {}
        for mode in ("on", "off"):
            directory = directories[mode]
            configs[mode], statuses[mode] = verify_run(directory, trainers[mode], mode=mode)
            baseline = json.loads((directory / "baseline_validation.json").read_text())
            history = json.loads((directory / "learning_curve.json").read_text())
            if len(history) != configs[mode]["args"]["epochs"]:
                raise ValueError(f"Pressure-{mode} curve length differs from epoch count")
            best = min(history, key=lambda item: item["validation"]["classification"]["macro_family"]["nll"])
            if abs(best["validation"]["classification"]["macro_family"]["nll"]
                   - statuses[mode]["best_macro_nll"]) > 1e-8:
                raise ValueError(f"Pressure-{mode} best NLL differs from curve")
            curves[mode] = {
                "baseline": helper.compact_summary(baseline),
                "epochs": [
                    {"epoch": item["epoch"], "imitation_weight": item["imitation_weight"],
                     "train_mean": item["train_mean"],
                     "validation": helper.compact_summary(item["validation"]),
                     "elapsed_seconds": item["elapsed_seconds"]}
                    for item in history
                ],
                "best_epoch": best["epoch"],
            }
        verify_matched(configs["on"], configs["off"])
        paired = helper.pair_rows(
            helper.read_rows(directories["on"] / "best_validation_rows.jsonl"),
            helper.read_rows(directories["off"] / "best_validation_rows.jsonl"),
        )
        expected = configs["on"]["val_selection"]["rows"]
        if len(paired) != expected:
            raise ValueError("Paired best-row count differs from declared selection")
        bootstrap = helper.paired_bootstrap(paired, draws=args.bootstrap_draws, seed=args.seed)
        deltas = {
            metric: {"pressure_on": item["a1"], "pressure_off": item["b0"],
                     "delta_on_minus_off": item["delta_a1_minus_b0"],
                     "bootstrap_ci95": item["bootstrap_ci95"],
                     "higher_is_better": item["higher_is_better"],
                     "bootstrap_draws_valid": item["bootstrap_draws_valid"]}
            for metric, item in bootstrap.items()
        }
        result = {
            "stage": "matched_a1_pressure_adaptation_diagnostic",
            "interpretation_limit": "Both arms warm-start the same pressure-on parent and head; disabling messages shifts the initial representation. One inspected validation selection and seed cannot support a clean pressure mechanism claim.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "helper_source_sha256": sha256(helper_path),
            "run_status_sha256": {mode: sha256(directories[mode] / "status.json") for mode in ("on", "off")},
            "trainer_source_sha256": {mode: configs[mode]["source_sha256"] for mode in ("on", "off")},
            "selection": configs["on"]["val_selection"],
            "rows": len(paired),
            "bootstrap": {"method": "paired family-stratified source-row resampling",
                          "draws": args.bootstrap_draws, "seed": args.seed},
            "paired_deltas": deltas,
            "curves": curves,
        }
        atomic_json(output / "comparison.json", result)
        atomic_json(output / "status.json", {"status": "complete",
                                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                                 "comparison_sha256": sha256(output / "comparison.json")})
        print(json.dumps({"status": "complete", "rows": len(paired),
                          "on_best_nll": statuses["on"]["best_macro_nll"],
                          "off_best_nll": statuses["off"]["best_macro_nll"]}), flush=True)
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
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=91427)
    run(parser.parse_args())
