#!/usr/bin/env python3
"""Paired difference-in-differences for warm-start joint consequence training."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def verify_replay(directory: Path) -> dict:
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError(f"Replay not complete: {directory}")
    for name, key in (("provenance.json", "provenance_sha256"),
                      ("a1_metrics.json", "a1_metrics_sha256"),
                      ("b0_metrics.json", "b0_metrics_sha256"),
                      ("a1_rows.jsonl", "a1_rows_sha256"),
                      ("b0_rows.jsonl", "b0_rows_sha256")):
        if sha256(directory / name) != status.get(key):
            raise ValueError(f"Replay completion hash mismatch: {directory / name}")
    return json.loads((directory / "provenance.json").read_text())


def four_way_rows(compare, parent: Path, best: Path) -> dict[str, dict[str, dict]]:
    rows = {
        f"{mode}_{kind}": compare.read_rows(directory / f"{kind}_rows.jsonl")
        for mode, directory in (("parent", parent), ("best", best))
        for kind in ("a1", "b0")
    }
    keys = set(rows["parent_a1"])
    if any(set(value) != keys for value in rows.values()):
        raise ValueError("Four-way replay source identities differ")
    result = {}
    for key in sorted(keys):
        identities = [value[key]["identity"] for value in rows.values()]
        if any(identity != identities[0] for identity in identities[1:]):
            raise ValueError(f"Four-way replay row identity differs: {key}")
        result[key] = {name: value[key] for name, value in rows.items()}
    return result


def effect_for_sample(compare, paired: dict[str, dict[str, dict]], keys: list[str]) -> dict[str, dict]:
    values = {
        name: compare.metric_values([paired[key][name] for key in keys])
        for name in ("parent_a1", "best_a1", "parent_b0", "best_b0")
    }
    result = {}
    for metric in compare.METRICS:
        if any(values[name][metric] is None for name in values):
            result[metric] = None
            continue
        a1_change = values["best_a1"][metric] - values["parent_a1"][metric]
        b0_change = values["best_b0"][metric] - values["parent_b0"][metric]
        result[metric] = {"a1_change": a1_change, "b0_change": b0_change,
                          "a1_minus_b0_change": a1_change - b0_change}
    return result


def bootstrap_effect(compare, paired: dict[str, dict[str, dict]], *, draws: int, seed: int) -> dict:
    families = defaultdict(list)
    for key, row in paired.items():
        families[str(row["parent_a1"]["identity"]["constraint_type"])].append(key)
    groups = [sorted(families[family]) for family in sorted(families)]
    ordered = [key for group in groups for key in group]
    observed = effect_for_sample(compare, paired, ordered)
    samples = {name: [] for name in compare.METRICS}
    rng = random.Random(seed)
    for _ in range(draws):
        selected = [rng.choice(group) for group in groups for _ in group]
        estimate = effect_for_sample(compare, paired, selected)
        for name in samples:
            if estimate[name] is not None:
                samples[name].append(estimate[name]["a1_minus_b0_change"])
    result = {}
    for name in compare.METRICS:
        values = sorted(samples[name])
        result[name] = {
            **(observed[name] or {"a1_change": None, "b0_change": None,
                                   "a1_minus_b0_change": None}),
            "bootstrap_ci95_a1_minus_b0_change": (
                [values[math.floor(0.025 * (len(values) - 1))],
                 values[math.ceil(0.975 * (len(values) - 1))]] if values else None
            ),
            "bootstrap_draws_valid": len(values),
            "higher_is_better": name not in compare.LOWER_IS_BETTER,
        }
    return result


def run(args) -> None:
    study = Path(args.study_root).resolve()
    parent = study / "joint_v1" / args.parent_name
    best = study / "joint_v1" / args.best_name
    output = study / "joint_v1" / args.output_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite training-effect analysis: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running",
                                          "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        compare = load_module("joint_training_effect_compare", study / "compare_joint_consequence_pilot_v1.py")
        parent_provenance = verify_replay(parent)
        best_provenance = verify_replay(best)
        best_mode = best_provenance.get("checkpoint_mode")
        if best_mode is None:
            # The v3 replay predated an explicit mode field and always loaded
            # the joint best checkpoint. Bind that interpretation to its exact
            # archived source, rather than silently defaulting for any replay.
            source = study / "evaluate_joint_consequence_pilot_v3.py"
            if best_provenance["source_sha256"] != sha256(source):
                raise ValueError("Legacy best replay source hash is unrecognized")
            best_mode = "best"
        if (parent_provenance["validation_selection"] != best_provenance["validation_selection"]
                or parent_provenance["validation_scope"] != "remainder"
                or best_provenance["validation_scope"] != "remainder"
                or parent_provenance["checkpoint_mode"] != "parent"
                or best_mode != "best"):
            raise ValueError("Parent/best replay scopes or modes differ")
        paired = four_way_rows(compare, parent, best)
        if len(paired) != parent_provenance["rows_per_model"] or len(paired) != best_provenance["rows_per_model"]:
            raise ValueError("Four-way row count differs from replay provenance")
        macro_nll = {}
        for kind in ("a1", "b0"):
            before = json.loads((parent / f"{kind}_metrics.json").read_text())["classification"]["macro_family"]["nll"]
            after = json.loads((best / f"{kind}_metrics.json").read_text())["classification"]["macro_family"]["nll"]
            macro_nll[kind] = {"parent": before, "best": after, "change": after - before}
        result = {
            "stage": "warm_start_joint_training_effect_development_analysis",
            "interpretation_limit": "Parents and heads were warm-started; this inspected validation complement is not a fresh test. Intervals condition on one parent/head seed.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "parent_replay_status_sha256": sha256(parent / "status.json"),
            "best_replay_status_sha256": sha256(best / "status.json"),
            "selection": parent_provenance["validation_selection"],
            "rows": len(paired), "macro_family_nll": macro_nll,
            "bootstrap": {"method": "paired family-stratified source-row resampling",
                          "draws": args.bootstrap_draws, "seed": args.seed},
            "effects": bootstrap_effect(compare, paired, draws=args.bootstrap_draws, seed=args.seed),
        }
        atomic_json(output / "effect.json", result)
        atomic_json(output / "status.json", {"status": "complete",
                                              "completed_at": datetime.now(timezone.utc).isoformat(),
                                              "effect_sha256": sha256(output / "effect.json")})
        print(json.dumps({"status": "complete", "rows": len(paired), "macro_nll": macro_nll}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error),
                                              "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--parent-name", default="comparison-remainder-parent-960-seed91427")
    parser.add_argument("--best-name", default="comparison-remainder-960-seed91427")
    parser.add_argument("--output-name", default="training-effect-remainder-960-seed91427")
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=91427)
    run(parser.parse_args())
