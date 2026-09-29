#!/usr/bin/env python3
"""Perturb A1 factor-state alignment within family on frozen validation rows."""
from __future__ import annotations

import argparse
from collections import defaultdict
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


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rotated_within_family(row: dict) -> tuple[dict, int]:
    families = row["factor_type"].tolist()
    groups = defaultdict(list)
    for index, family in enumerate(families):
        groups[int(family)].append(index)
    permutation = list(range(len(families)))
    for positions in groups.values():
        if len(positions) > 1:
            for index, source in zip(positions, positions[1:] + positions[:1]):
                permutation[index] = source
    replaced = dict(row)
    replaced["a1_factor_states"] = row["a1_factor_states"][permutation]
    return replaced, sum(index != source for index, source in enumerate(permutation))


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        baseline = study / args.baseline_dir
        status = json.loads((baseline / "status.json").read_text())
        if (status.get("status") != "complete"
                or sha256(baseline / "summary.json") != status["summary_sha256"]
                or sha256(baseline / "rows.jsonl") != status["rows_sha256"]):
            raise ValueError("Unverified repairability baseline")
        saved = {(item["model"], int(item["seed"]), item["source_key"]): item
                 for item in map(json.loads, (baseline / "rows.jsonl").open())}
        expected_keys = {key for kind, seed, key in saved if kind == "a1" and seed == 42}
        if len(expected_keys) != 96:
            raise ValueError("Expected 96 baseline A1 source keys")
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        os.chdir(source)
        repair = load_module("alignment_repairability", study / args.repairability_script)
        probe = load_module("alignment_consequence_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(validation_only=True, val_directory=study / "cache_val_v2")
        torch.set_num_threads(args.cpu_threads)
        device = torch.device("cpu")
        heads = {seed: repair.verified_head(probe, study, "a1", seed, cache, device)
                 for seed in (42, 43, 44)}
        rows = defaultdict(list)
        seen = set()
        changed, total = 0, 0
        with torch.no_grad():
            for row in cache.rows("val"):
                key = str(row["identity"]["source_key"])
                if key not in expected_keys:
                    continue
                if key in seen:
                    raise ValueError("Repeated validation identity")
                seen.add(key)
                altered, moved = rotated_within_family(row)
                changed += moved
                total += len(row["factor_type"])
                labels = repair.full_safe_labels(row)
                for seed, (model, statistics, _receipt) in heads.items():
                    c, f = row["candidate_outcome"].shape
                    baseline_features, baseline_families, _ = probe.prepare_row(
                        row, "a1", statistics, device)
                    baseline_probabilities = probe.probabilities_checked(
                        model(baseline_features, baseline_families),
                        statistics["weights"], baseline_families).reshape(c, f, 3)
                    original_scores = repair.bottleneck_scores(baseline_probabilities, row)
                    prior = saved[("a1", seed, key)]
                    if (prior["candidate_safe_labels"] != labels
                            or max(abs(left - right) for left, right in zip(
                                original_scores, prior["candidate_scores"])) > 1e-7):
                        raise ValueError(f"A1 baseline replay differs: {seed}/{key}")
                    features, families, _ = probe.prepare_row(altered, "a1", statistics, device)
                    probability = probe.probabilities_checked(
                        model(features, families), statistics["weights"], families).reshape(c, f, 3)
                    scores = repair.bottleneck_scores(probability, altered)
                    selection = max(range(c), key=lambda index: scores[index])
                    pos = [score for score, safe in zip(scores, labels) if safe]
                    neg = [score for score, safe in zip(scores, labels) if not safe]
                    rows[seed].append({"source_key": key, "safe_exists": bool(pos),
                                       "graph_score": max(scores),
                                       "within_graph_pair_accuracy": repair.pair_accuracy(pos, neg),
                                       "selected_safe": labels[selection],
                                       "selected_index": selection,
                                       "factor_positions_moved": moved})
        if seen != expected_keys or changed == 0:
            raise ValueError("Incomplete identities or no altered factor positions")
        original = json.loads((baseline / "summary.json").read_text())
        metrics = {str(seed): repair.score_rows(rows[seed]) for seed in (42, 43, 44)}
        differences = {str(seed): {name: original["metrics"][f"a1-seed{seed}"][name]
                                    - metrics[str(seed)][name]
                                    for name in ("graph_auroc", "mean_within_graph_pair_accuracy",
                                                 "safe_selection_rate_on_supported")}
                       for seed in (42, 43, 44)}
        summary = {"stage": "exploratory_frozen_a1_within_family_factor_state_alignment_perturbation",
                   "interpretation_limit": "Test-time factor-state permutation is distribution shift, not a matched training ablation or pressure-message intervention.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "baseline_summary_sha256": sha256(baseline / "summary.json"),
                   "baseline_rows_sha256": sha256(baseline / "rows.jsonl"),
                   "factor_positions_moved": changed, "factor_positions_total": total,
                   "altered_metrics": metrics, "original_minus_altered": differences}
        write_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for seed in (42, 43, 44):
                for item in rows[seed]:
                    stream.write(json.dumps({"seed": seed, **item}, sort_keys=True,
                                            allow_nan=False) + "\n")
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json"),
                                            "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "moved": changed,
                          "total": total, "differences": differences},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--repairability-script", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cpu-threads", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
