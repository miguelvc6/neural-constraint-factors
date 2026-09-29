#!/usr/bin/env python3
"""Replay fixed A1/B0 heads with alternative safe-repair score aggregations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import torch


METHODS = ("bottleneck", "geometric_mean", "primary_only", "original_risk")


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


def score_candidates(probabilities: torch.Tensor, row: dict, probe, repair) -> dict[str, list[float]]:
    primary = int(row["primary_factor_index"])
    before = row["pre_outcome"].tolist()
    base = row["base_preserved"].tolist()
    candidate_count = probabilities.shape[0]
    result = {method: [] for method in METHODS}
    risk = probe.candidate_risks(probabilities, row)
    bottleneck = repair.bottleneck_scores(probabilities, row)
    for candidate in range(candidate_count):
        if not base[candidate]:
            values = {"bottleneck": 0.0, "geometric_mean": 0.0,
                      "primary_only": 0.0, "original_risk": -1e9}
        else:
            events = [float(probabilities[candidate, primary, 1])]
            for factor, pre in enumerate(before):
                if factor == primary or pre == 2:
                    continue
                if pre == 1:
                    events.append(float(probabilities[candidate, factor, 1]))
                else:
                    events.append(float(probabilities[candidate, factor, 0]
                                        + probabilities[candidate, factor, 1]))
            values = {"bottleneck": bottleneck[candidate],
                      "geometric_mean": math.exp(sum(math.log(max(value, 1e-12))
                                                     for value in events) / len(events)),
                      "primary_only": events[0],
                      "original_risk": -float(risk[candidate])}
        for method, score in values.items():
            result[method].append(score)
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
        baseline = study / args.baseline_dir
        prior_status = json.loads((baseline / "status.json").read_text())
        if (prior_status.get("status") != "complete"
                or sha256(baseline / "summary.json") != prior_status["summary_sha256"]
                or sha256(baseline / "rows.jsonl") != prior_status["rows_sha256"]):
            raise ValueError("Unverified registered bottleneck baseline")
        prior = {(item["model"], int(item["seed"]), item["source_key"]): item
                 for item in map(json.loads, (baseline / "rows.jsonl").open())}
        keys = {key for kind, seed, key in prior if kind == "a1" and seed == 42}
        if len(keys) != 96:
            raise ValueError("Expected 96 registered source graphs")
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        os.chdir(source)
        repair = load_module("score_sensitivity_repair", study / args.repairability_script)
        probe = load_module("score_sensitivity_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(validation_only=True, val_directory=study / "cache_val_v2")
        torch.set_num_threads(args.cpu_threads)
        device = torch.device("cpu")
        heads = {(kind, seed): repair.verified_head(probe, study, kind, seed, cache, device)
                 for kind in ("a1", "b0") for seed in (42, 43, 44)}
        records = defaultdict(list)
        seen = set()
        with torch.no_grad():
            for row in cache.rows("val"):
                key = str(row["identity"]["source_key"])
                if key not in keys:
                    continue
                if key in seen:
                    raise ValueError("Repeated source graph")
                seen.add(key)
                labels = repair.full_safe_labels(row)
                for (kind, seed), (model, statistics, _receipt) in heads.items():
                    expected = prior[(kind, seed, key)]
                    if labels != expected["candidate_safe_labels"]:
                        raise ValueError("Changed candidate labels")
                    x, family, _ = probe.prepare_row(row, kind, statistics, device)
                    c, f = row["candidate_outcome"].shape
                    probability = probe.probabilities_checked(
                        model(x, family), statistics["weights"], family).reshape(c, f, 3)
                    scores = score_candidates(probability, row, probe, repair)
                    if max(abs(a - b) for a, b in zip(scores["bottleneck"],
                                                       expected["candidate_scores"])) > 1e-7:
                        raise ValueError(f"Bottleneck replay drift: {kind}/{seed}/{key}")
                    for method, values in scores.items():
                        selected = max(range(c), key=lambda index: values[index])
                        positive = [score for score, good in zip(values, labels) if good]
                        negative = [score for score, good in zip(values, labels) if not good]
                        records[(method, kind, seed)].append({"source_key": key,
                                                               "safe_exists": bool(positive),
                                                               "graph_score": max(values),
                                                               "within_graph_pair_accuracy": repair.pair_accuracy(
                                                                   positive, negative),
                                                               "selected_safe": bool(labels[selected]),
                                                               "selected_index": selected,
                                                               "candidate_scores": values})
        if seen != keys:
            raise ValueError("Incomplete 96-row sensitivity replay")
        metrics = {method: {f"{kind}-seed{seed}": repair.score_rows(records[(method, kind, seed)])
                            for kind in ("a1", "b0") for seed in (42, 43, 44)}
                   for method in METHODS}
        paired = {method: {str(seed): {name: metrics[method][f"a1-seed{seed}"][name]
                                           - metrics[method][f"b0-seed{seed}"][name]
                                           for name in ("graph_auroc",
                                                        "mean_within_graph_pair_accuracy",
                                                        "safe_selection_rate_on_supported")}
                           for seed in (42, 43, 44)} for method in METHODS}
        summary = {"stage": "exploratory_conflictwith_safe_score_sensitivity",
                   "interpretation_limit": "Methods are fixed diagnostics on inspected validation, not a tuned ensemble or independent confirmation.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "baseline_summary_sha256": sha256(baseline / "summary.json"),
                   "baseline_rows_sha256": sha256(baseline / "rows.jsonl"),
                   "scores": {"bottleneck": "minimum required factor-event probability",
                              "geometric_mean": "geometric mean of required factor-event probabilities",
                              "primary_only": "primary satisfaction probability",
                              "original_risk": "negative original candidate risk"},
                   "metrics": metrics, "paired_a1_minus_b0": paired}
        write_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for (method, kind, seed), items in sorted(records.items()):
                for item in items:
                    stream.write(json.dumps({"method": method, "model": kind,
                                             "seed": seed, **item}, sort_keys=True,
                                            allow_nan=False) + "\n")
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json"),
                                            "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "paired": paired}, sort_keys=True), flush=True)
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
