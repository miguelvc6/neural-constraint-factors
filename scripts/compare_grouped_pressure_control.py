#!/usr/bin/env python3
"""Pair pressure-on/off A1 grouped replays on the same fixed candidate pool."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


OFF_FILES = ("provenance.json", "a1_metrics.json", "a1_rows.jsonl", "a1_by_role.json")
PROTOCOL_DESCRIPTIONS = {"name", "role", "interpretation_limit"}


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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_off_replay(path: Path) -> dict:
    status = read_json(path / "status.json")
    if status.get("status") != "complete":
        raise ValueError("Pressure-off grouped replay is incomplete")
    for name in OFF_FILES:
        if sha256(path / name) != status.get(name + "_sha256"):
            raise ValueError(f"Pressure-off replay artifact differs: {name}")
    provenance = read_json(path / "provenance.json")
    if (provenance.get("stage") != "grouped_pressure_off_a1_replay" or
            provenance.get("validation_scope") != "all"):
        raise ValueError("Pressure-off replay is not the full grouped selection")
    return provenance


def verify_pressure_pair(on: dict, off: dict) -> None:
    if (on.get("source_commit") != off.get("source_commit") or
            on.get("validation_scope") != "all" or
            on.get("rows_per_model") != off.get("rows") or
            on.get("grouped_role_receipt") != off.get("grouped_role_receipt") or
            on.get("cache_provenance", {}).get("val_root_manifest_sha256") !=
            off.get("source_cache_root_manifest_sha256")):
        raise ValueError("Pressure pair differs in source, rows, roles or source pool")
    on_parent = read_json(Path(on["artifact_roots"]["a1_parent"]) / "config.json")
    off_parent = read_json(Path(off["artifact_roots"]["a1_parent"]) / "config.json")
    on_model = dict(on_parent["model_config"])
    off_model = dict(off_parent["model_config"])
    # The preparer names and describes the two treatments differently. Keep
    # population/seed/confirmation metadata strict, as well as every actual
    # model and training setting; prose is not an additional intervention.
    on_protocol = {key: value for key, value in on_parent["comparison_protocol"].items()
                   if key not in PROTOCOL_DESCRIPTIONS}
    off_protocol = {key: value for key, value in off_parent["comparison_protocol"].items()
                    if key not in PROTOCOL_DESCRIPTIONS}
    if (on_model.pop("pressure_enabled") is not True or
            off_model.pop("pressure_enabled") is not False or
            on_model != off_model or
            on_parent["training_config"] != off_parent["training_config"] or
            on_parent.get("identity_contract") != off_parent.get("identity_contract") or
            on_protocol != off_protocol):
        raise ValueError("Pressure parents differ beyond the residual pathway")
    off_run = read_json(Path(off["artifact_roots"]["a1_run"]) / "config.json")
    on_run = read_json(Path(on["artifact_roots"]["a1_run"]) / "config.json")
    if (off_run.get("args", {}).get("pressure_mode") != "off" or
            off_run.get("parent_pressure_enabled") is not False or
            on_run.get("args", {}).get("pressure_mode", "on") != "on" or
            on_run["train_selection"] != off_run["train_selection"] or
            on_run["val_selection"] != off_run["val_selection"]):
        raise ValueError("Pressure joint runs differ in selection or mode")
    omitted = {"output_dir", "study_root", "source_root",
               "train_cache_directory", "val_cache_directory", "head_directory",
               "a1_parent_directory", "b0_parent_directory", "pressure_mode"}
    on_args = {key: value for key, value in on_run["args"].items() if key not in omitted}
    off_args = {key: value for key, value in off_run["args"].items() if key not in omitted}
    if on_args != off_args:
        raise ValueError("Pressure arms have different joint optimization settings")


def run(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    on_path = Path(args.pressure_on_replay).resolve()
    off_path = Path(args.pressure_off_replay).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    helper_path = Path(args.paired_analysis_helper).resolve()
    helper = load_module("pressure_control_comparison_helper", helper_path)
    on = helper.replay_receipt(on_path)
    off = verify_off_replay(off_path)
    verify_pressure_pair(on, off)
    on_rows = helper.read_rows(on_path / "a1_rows.jsonl")
    off_rows = helper.read_rows(off_path / "a1_rows.jsonl")
    if not on_rows or set(on_rows) != set(off_rows) or len(on_rows) != off["rows"]:
        raise ValueError("Pressure replay source identities differ")
    for key in on_rows:
        if on_rows[key]["identity"] != off_rows[key]["identity"]:
            raise ValueError(f"Pressure replay row identity differs: {key}")
    pairs = {key: (on_rows[key], off_rows[key]) for key in sorted(on_rows)}
    metadata, metadata_receipt = helper.metadata(source, on, pairs)
    analyses = {}
    for index, (scope, role) in enumerate((("all", None),
                                           ("selection_event", "selection_event"),
                                           ("selection_ordinary", "selection_ordinary"))):
        result = helper.analyze_scope(
            pairs, metadata, role=role, draws=args.draws, seed=args.seed + index)
        result["metrics"] = {name: {
            "pressure_on": values["a1"], "pressure_off": values["b0"],
            "delta_on_minus_off": values["delta_a1_minus_b0"],
            "favorable_direction": values["favorable_direction"],
            "paired_subject_bootstrap_ci95": values["paired_subject_bootstrap_ci95"],
            "valid_draws": values["valid_draws"],
        } for name, values in result["metrics"].items()}
        analyses[scope] = result
    result = {
        "status": "complete", "stage": "grouped_independent_pressure_parent_comparison",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve()),
        "paired_analysis_source_sha256": sha256(helper_path),
        "replay_status_sha256": {
            "pressure_on": sha256(on_path / "status.json"),
            "pressure_off": sha256(off_path / "status.json")},
        "metadata": metadata_receipt,
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
            "strata": "frozen role and first-row primary family; mixed-family subjects stay intact",
            "draws": args.draws, "seed": args.seed},
        "analyses": analyses,
        "interpretation_limit": "Development selection only, conditional on the pressure-on A1/B0 candidate pool. Pressure-off keeps neural factors and disables their explicit residual messages; confirmation remains sealed.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": len(pairs),
                      "subjects": analyses["all"]["subject_groups"]}), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source-root", required=True)
    result.add_argument("--pressure-on-replay", required=True)
    result.add_argument("--pressure-off-replay", required=True)
    result.add_argument("--paired-analysis-helper", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--draws", type=int, default=2000)
    result.add_argument("--seed", type=int, default=91427)
    args = result.parse_args()
    if args.draws < 1:
        result.error("Bootstrap draws must be positive")
    return args


if __name__ == "__main__":
    run(parser())
