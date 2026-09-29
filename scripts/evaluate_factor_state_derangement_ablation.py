#!/usr/bin/env python3
"""Replay trained within-family-deranged A1 heads against aligned A1 and B0."""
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


def verified_ablation_head(probe, study: Path, seed: int, cache, device, wrapper_hash: str):
    directory = study / "derangement_ablation_v1" / f"a1-seed{seed}"
    status = json.loads((directory / "status.json").read_text())
    if (status.get("status") != "complete"
            or sha256(directory / "best.pt") != status["best_checkpoint_sha256"]
            or sha256(directory / "summary.json") != status["summary_sha256"]
            or sha256(directory / "validation_rows.jsonl") != status["validation_rows_sha256"]):
        raise ValueError(f"Unverified ablation head seed {seed}")
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (config["model"] != "a1" or config["seed"] != seed
            or config["factor_state_mode"] != "within_family_source_key_derangement_on_train_and_val"
            or config["factor_state_wrapper_sha256"] != wrapper_hash):
        raise ValueError(f"Ablation contract mismatch for seed {seed}")
    if sha256(directory / "training_statistics.pt") != config["training_statistics_sha256"]:
        raise ValueError("Ablation training statistics changed")
    expected = config["cache_provenance"]
    for key in ("val_root_manifest_sha256", "val_manifest_sha256"):
        if cache.provenance[key] != expected[key]:
            raise ValueError(f"Head/cache provenance mismatch: {key}")
    if cache.provenance["chunks"]["val"] != expected["chunks"]["val"]:
        raise ValueError("Head/cache validation chunks differ")
    statistics = torch.load(directory / "training_statistics.pt", map_location="cpu", weights_only=False)
    model = probe.ConsequenceHead(config["model"], config["dimensions"],
                                  config["types"], config["parameter_budget"],
                                  config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, statistics, {"checkpoint_sha256": sha256(directory / "best.pt"),
                               "statistics_sha256": sha256(directory / "training_statistics.pt"),
                               "best_epoch": int(checkpoint["epoch"]),
                               "actual_parameters": int(config["actual_parameters"])}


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
        baseline_status = json.loads((baseline / "status.json").read_text())
        if (baseline_status.get("status") != "complete"
                or sha256(baseline / "summary.json") != baseline_status["summary_sha256"]
                or sha256(baseline / "rows.jsonl") != baseline_status["rows_sha256"]):
            raise ValueError("Unverified aligned A1/B0 baseline")
        aligned = json.loads((baseline / "summary.json").read_text())
        baseline_rows = {(item["model"], int(item["seed"]), item["source_key"]): item
                         for item in map(json.loads, (baseline / "rows.jsonl").open())}
        expected_keys = {key for kind, seed, key in baseline_rows
                         if kind == "a1" and seed == 42}
        if len(expected_keys) != 96:
            raise ValueError("Expected 96 aligned A1 source keys")
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        os.chdir(source)
        repair = load_module("ablation_repairability", study / args.repairability_script)
        wrapper_path = study / args.ablation_wrapper
        wrapper = load_module("ablation_transform", wrapper_path)
        probe = load_module("ablation_head_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(validation_only=True, val_directory=study / "cache_val_v2")
        torch.set_num_threads(args.cpu_threads)
        device = torch.device("cpu")
        heads = {seed: verified_ablation_head(probe, study, seed, cache, device,
                                              sha256(wrapper_path)) for seed in (42, 43, 44)}
        records = defaultdict(list)
        seen = set()
        with torch.no_grad():
            for row in cache.rows("val"):
                key = str(row["identity"]["source_key"])
                if key not in expected_keys:
                    continue
                if key in seen:
                    raise ValueError("Repeated source key")
                seen.add(key)
                altered = wrapper.within_family_derangement(row)
                labels = repair.full_safe_labels(row)
                for seed, (model, statistics, _receipt) in heads.items():
                    if baseline_rows[("a1", seed, key)]["candidate_safe_labels"] != labels:
                        raise ValueError("Changed candidate labels")
                    features, families, _ = probe.prepare_row(altered, "a1", statistics, device)
                    c, f = row["candidate_outcome"].shape
                    probabilities = probe.probabilities_checked(
                        model(features, families), statistics["weights"], families).reshape(c, f, 3)
                    scores = repair.bottleneck_scores(probabilities, altered)
                    selected = max(range(c), key=lambda index: scores[index])
                    positive = [score for score, good in zip(scores, labels) if good]
                    negative = [score for score, good in zip(scores, labels) if not good]
                    records[seed].append({"source_key": key, "safe_exists": bool(positive),
                                          "graph_score": max(scores),
                                          "within_graph_pair_accuracy": repair.pair_accuracy(
                                              positive, negative),
                                          "selected_index": selected,
                                          "selected_safe": bool(labels[selected]),
                                          "candidate_scores": scores,
                                          "candidate_safe_labels": labels})
        if seen != expected_keys:
            raise ValueError("Incomplete 96-row ablation replay")
        metrics = {str(seed): repair.score_rows(records[seed]) for seed in (42, 43, 44)}
        comparison = {str(seed): {name: aligned["metrics"][f"a1-seed{seed}"][name]
                                       - metrics[str(seed)][name]
                                       for name in ("graph_auroc", "mean_within_graph_pair_accuracy",
                                                    "safe_selection_rate_on_supported")}
                      for seed in (42, 43, 44)}
        summary = {"stage": "exploratory_retrained_within_family_deranged_a1_factor_state_ablation",
                   "interpretation_limit": "Frozen parent states and inspected validation remain. This tests binding of local factor states to their constraints, not the causal effect of training pressure messages or fresh full-model generalization.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "baseline_summary_sha256": sha256(baseline / "summary.json"),
                   "baseline_rows_sha256": sha256(baseline / "rows.jsonl"),
                   "ablation_wrapper_sha256": sha256(wrapper_path),
                   "heads": {str(seed): receipt for seed, (_model, _statistics, receipt)
                             in heads.items()},
                   "ablation_metrics": metrics,
                   "aligned_minus_ablated": comparison,
                   "external_b0_metrics": {str(seed): aligned["metrics"][f"b0-seed{seed}"]
                                           for seed in (42, 43, 44)}}
        write_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for seed in (42, 43, 44):
                for item in records[seed]:
                    stream.write(json.dumps({"seed": seed, **item}, sort_keys=True,
                                            allow_nan=False) + "\n")
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json"),
                                            "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "metrics": metrics,
                          "aligned_minus_ablated": comparison}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--repairability-script", required=True)
    p.add_argument("--ablation-wrapper", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cpu-threads", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
