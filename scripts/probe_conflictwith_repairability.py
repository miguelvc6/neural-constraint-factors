#!/usr/bin/env python3
"""Compare matched frozen consequence heads on conflictWith safe-repair ranking."""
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


def full_safe_labels(row: dict) -> list[bool]:
    primary = int(row["primary_factor_index"])
    before = row["pre_outcome"].tolist()
    labels = row["candidate_outcome"].tolist()
    base = row["base_preserved"].tolist()
    result = []
    for candidate, keeps_base in zip(labels, base):
        good = bool(keeps_base) and candidate[primary] == 1
        for index, pre in enumerate(before):
            if index == primary or pre == 2:
                continue
            if pre == 1 and candidate[index] != 1:
                good = False
            if pre == 0 and candidate[index] == 2:
                good = False
        result.append(good)
    return result


def bottleneck_scores(probabilities: torch.Tensor, row: dict) -> list[float]:
    """Pre-state requirements only; no candidate outcome enters the score."""
    before = row["pre_outcome"].tolist()
    primary = int(row["primary_factor_index"])
    base = row["base_preserved"].tolist()
    result = []
    for index, keeps_base in enumerate(base):
        if not keeps_base:
            result.append(0.0)
            continue
        components = [float(probabilities[index, primary, 1])]
        for factor, pre in enumerate(before):
            if factor == primary or pre == 2:
                continue
            if pre == 1:
                components.append(float(probabilities[index, factor, 1]))
            else:
                components.append(float(probabilities[index, factor, 0]
                                        + probabilities[index, factor, 1]))
        result.append(min(components))
    return result


def pair_accuracy(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    total = sum(1.0 if a > b else 0.5 if a == b else 0.0
                for a in positive for b in negative)
    return total / (len(positive) * len(negative))


def score_rows(rows: list[dict]) -> dict:
    positives = [row["graph_score"] for row in rows if row["safe_exists"]]
    negatives = [row["graph_score"] for row in rows if not row["safe_exists"]]
    informative = [row["within_graph_pair_accuracy"] for row in rows
                   if row["within_graph_pair_accuracy"] is not None]
    supported = [row for row in rows if row["safe_exists"]]
    return {"graphs": len(rows), "safe_supported_graphs": len(supported),
            "graph_auroc": pair_accuracy(positives, negatives),
            "informative_graphs": len(informative),
            "mean_within_graph_pair_accuracy": sum(informative) / len(informative)
            if informative else None,
            "safe_selected_on_supported": sum(row["selected_safe"] for row in supported),
            "safe_selection_rate_on_supported": sum(row["selected_safe"] for row in supported)
            / len(supported) if supported else None}


def verified_head(probe, study: Path, kind: str, seed: int, cache, device):
    directory = study / ("incoming_h100_results_v2" if kind == "a1" else "results_v2") / f"{kind}-seed{seed}"
    status = json.loads((directory / "status.json").read_text())
    if (status.get("status") != "complete"
            or sha256(directory / "best.pt") != status["best_checkpoint_sha256"]
            or sha256(directory / "summary.json") != status["summary_sha256"]):
        raise ValueError(f"Unverified completed head: {kind}/{seed}")
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config["model"] != kind or config["seed"] != seed:
        raise ValueError("Head model/seed mismatch")
    if sha256(directory / "training_statistics.pt") != config["training_statistics_sha256"]:
        raise ValueError("Head training statistics changed")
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
                               "best_epoch": int(checkpoint["epoch"])}


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        pool = study / args.pool_dir
        pool_status = json.loads((pool / "status.json").read_text())
        if (pool_status.get("status") != "complete"
                or sha256(pool / "rows.jsonl") != pool_status["rows_sha256"]):
            raise ValueError("Unverified label-blind conflictWith pool")
        pool_rows = {str(record["identity"]["source_key"]): record
                     for record in map(json.loads, (pool / "rows.jsonl").open())}
        if len(pool_rows) != 96:
            raise ValueError("Expected 96 complementary conflictWith rows")
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        os.chdir(source)
        probe = load_module("conflict_repairability_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(validation_only=True, val_directory=study / "cache_val_v2")
        device = torch.device("cpu")
        torch.set_num_threads(args.cpu_threads)
        heads = {(kind, seed): verified_head(probe, study, kind, seed, cache, device)
                 for kind in ("a1", "b0") for seed in (42, 43, 44)}
        records = defaultdict(list)
        seen = set()
        with torch.no_grad():
            for row in cache.rows("val"):
                key = str(row["identity"]["source_key"])
                if key not in pool_rows:
                    continue
                if key in seen:
                    raise ValueError("Repeated validation identity")
                seen.add(key)
                pool_row = pool_rows[key]
                if row["identity"] != pool_row["identity"]:
                    raise ValueError(f"Pool/cache identity mismatch: {key}")
                candidate_slots = row["candidates"].tolist()
                if candidate_slots != [item["slots"] for item in pool_row["candidates"][:len(candidate_slots)]]:
                    raise ValueError(f"Eight-action cache prefix mismatch: {key}")
                actual = full_safe_labels(row)
                for (kind, seed), (model, statistics, _receipt) in heads.items():
                    features, families, _ = probe.prepare_row(row, kind, statistics, device)
                    c, f = row["candidate_outcome"].shape
                    probabilities = probe.probabilities_checked(
                        model(features, families), statistics["weights"], families).reshape(c, f, 3)
                    scores = bottleneck_scores(probabilities, row)
                    selected = max(range(len(scores)), key=lambda index: scores[index])
                    pos = [score for score, good in zip(scores, actual) if good]
                    neg = [score for score, good in zip(scores, actual) if not good]
                    records[(kind, seed)].append({"source_key": key,
                                                  "safe_exists": bool(pos),
                                                  "graph_score": max(scores),
                                                  "within_graph_pair_accuracy": pair_accuracy(pos, neg),
                                                  "selected_index": selected,
                                                  "selected_safe": bool(actual[selected]),
                                                  "candidate_scores": scores,
                                                  "candidate_safe_labels": actual})
        if seen != set(pool_rows):
            raise ValueError("Incomplete 96-row complementary validation selection")
        metrics = {f"{kind}-seed{seed}": score_rows(records[(kind, seed)])
                   for kind in ("a1", "b0") for seed in (42, 43, 44)}
        differences = {str(seed): {name: metrics[f"a1-seed{seed}"][name]
                                    - metrics[f"b0-seed{seed}"][name]
                                    for name in ("graph_auroc", "mean_within_graph_pair_accuracy",
                                                 "safe_selection_rate_on_supported")}
                       for seed in (42, 43, 44)}
        auc = [differences[str(seed)]["graph_auroc"] for seed in (42, 43, 44)]
        ranking = [differences[str(seed)]["mean_within_graph_pair_accuracy"]
                   for seed in (42, 43, 44)]
        gate = {"all_seed_directions_positive": all(value > 0 for value in (*auc, *ranking)),
                "mean_auc_margin_at_least_0_03": sum(auc) / 3 >= 0.03,
                "mean_pair_margin_at_least_0_05": sum(ranking) / 3 >= 0.05}
        gate["passed"] = all(gate.values())
        summary = {"stage": "exploratory_matched_frozen_head_conflictwith_repairability",
                   "interpretation_limit": "Inspected validation was used for original head checkpoint selection. The bottleneck score is not a calibrated probability or a proof of architectural benefit.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "pool_rows_sha256": sha256(pool / "rows.jsonl"),
                   "score": "max over candidates of min required factor event probability; exact base disappearance sets candidate score to zero",
                   "heads": {f"{kind}-seed{seed}": receipt
                             for (kind, seed), (_model, _statistics, receipt) in heads.items()},
                   "metrics": metrics, "paired_a1_minus_b0": differences,
                   "resource_gate": gate}
        write_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for (kind, seed), items in sorted(records.items()):
                for item in items:
                    stream.write(json.dumps({"model": kind, "seed": seed, **item},
                                            sort_keys=True, allow_nan=False) + "\n")
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json"),
                                            "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "metrics": metrics,
                          "resource_gate": gate}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--pool-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cpu-threads", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
