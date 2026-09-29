#!/usr/bin/env python3
"""Measure safe-versus-harmful primary-fix support in the training cache."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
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


def summarize_row(row: dict) -> dict:
    pre = row["pre_outcome"]
    candidates = row["candidate_outcome"]
    pre_applicable = row["pre_applicable"].bool()
    post_applicable = row["candidate_applicable"].bool()
    base_preserved = row["base_preserved"].bool()
    edit_applicable = row["edit_applicable"].bool()
    primary_index = int(row["primary_factor_index"])
    if (pre.ndim != 1 or candidates.ndim != 2
            or candidates.shape[1] != len(pre) or post_applicable.shape != candidates.shape
            or pre_applicable.shape != pre.shape or base_preserved.shape != edit_applicable.shape
            or len(edit_applicable) != candidates.shape[0]):
        raise ValueError("Invalid row outcome/applicability dimensions")
    if not set(pre.tolist()).issubset({0, 1, 2}) or not set(candidates.flatten().tolist()).issubset({0, 1, 2}):
        raise ValueError("Unexpected three-class outcome code")
    family = str(row["identity"]["constraint_type"])
    factor_families = [str(item["constraint_type"]) for item in row["factor_metadata_raw"]]
    if len(factor_families) != len(pre) or factor_families[primary_index] != family:
        raise ValueError("Primary/factor family mismatch")
    result = {"primary_family": family, "pre_primary_violated": int(pre[primary_index]) == 0,
              "base_primary_fixes": 0, "no_observed_collateral_fixes": 0,
              "observed_harmful_fixes": 0, "regressed_secondary_families": set(),
              "checkability_loss_fixes": 0}
    if not result["pre_primary_violated"]:
        return result
    for candidate_index in range(candidates.shape[0]):
        if not (edit_applicable[candidate_index] and base_preserved[candidate_index]
                and int(candidates[candidate_index, primary_index]) == 1):
            continue
        result["base_primary_fixes"] += 1
        regression = (pre == 1) & (candidates[candidate_index] == 0)
        regression[primary_index] = False
        loss = pre_applicable & ~post_applicable[candidate_index]
        if bool(loss.any()):
            result["checkability_loss_fixes"] += 1
        if bool(regression.any()) or bool(loss.any()):
            result["observed_harmful_fixes"] += 1
        else:
            result["no_observed_collateral_fixes"] += 1
        result["regressed_secondary_families"].update(
            factor_families[index] for index in regression.nonzero(as_tuple=True)[0].tolist())
    return result


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        probe = load_module("primary_fix_support_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        counts = Counter()
        per_family = {}
        regressed_families = Counter()
        source_keys = set()
        for row in cache.rows("train"):
            key = str(row["identity"]["source_key"])
            if key in source_keys:
                raise ValueError(f"Duplicate training source key: {key}")
            source_keys.add(key)
            readout = summarize_row(row)
            family = readout["primary_family"]
            current = per_family.setdefault(family, Counter())
            counts["graphs"] += 1
            current["graphs"] += 1
            for flag, counter in (("pre_primary_violated", "pre_primary_violated"),
                                  ("base_primary_fixes", "has_base_primary_fix"),
                                  ("no_observed_collateral_fixes", "has_no_observed_collateral_fix"),
                                  ("observed_harmful_fixes", "has_observed_harmful_fix")):
                if readout[flag]:
                    current[counter] += 1
                    counts[counter] += 1
            if readout["no_observed_collateral_fixes"] and readout["observed_harmful_fixes"]:
                current["has_both_fix_types"] += 1
                counts["has_both_fix_types"] += 1
            for name in ("base_primary_fixes", "no_observed_collateral_fixes",
                         "observed_harmful_fixes", "checkability_loss_fixes"):
                current[f"candidate_{name}"] += readout[name]
                counts[f"candidate_{name}"] += readout[name]
            for secondary in readout["regressed_secondary_families"]:
                regressed_families[f"{family}|{secondary}"] += 1
        summary = {"stage": "training_sample_base_preserving_primary_fix_contrast_support",
                   "interpretation_limit": "No-observed-collateral uses three-class factor outcomes and applicability in the fixed eight-action training pool; it is not a factual-validity or full-safety guarantee. The per-family training sample is not the full training population. No validation or test outcomes were read.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "train_root_manifest_sha256": cache.provenance["train_root_manifest_sha256"],
                   "train_manifest_sha256": cache.provenance["train_manifest_sha256"],
                   "source_keys_sha256": hashlib.sha256("\n".join(sorted(source_keys)).encode()).hexdigest(),
                   "totals": dict(counts),
                   "per_primary_family": {name: dict(value) for name, value in per_family.items()},
                   "primary_fix_secondary_regression_graphs": dict(regressed_families)}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "totals": dict(counts)}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--study-root", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
