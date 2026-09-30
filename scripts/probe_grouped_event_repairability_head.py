#!/usr/bin/env python3
"""Score fixed grouped event pools with matched frozen A1/B0 consequence heads.

Post-result exploratory development readout. It does not tune a threshold,
change the candidate pool, retrain a model, or inspect sealed confirmation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_probe(repository: Path):
    path = repository / "scripts" / "train_factor_consequence_probe.py"
    spec = importlib.util.spec_from_file_location("grouped_repairability_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pair_accuracy(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = sum(1.0 if left > right else 0.5 if left == right else 0.0
               for left in positive for right in negative)
    return wins / (len(positive) * len(negative))


def rank_auc(records: list[dict]) -> float | None:
    ordered = sorted((float(item["graph_score"]), int(item["safe_exists"]))
                     for item in records)
    positives = sum(label for _, label in ordered)
    negatives = len(ordered) - positives
    if not positives or not negatives:
        return None
    positive_ranks = 0.0
    first = 0
    while first < len(ordered):
        last = first + 1
        while last < len(ordered) and ordered[last][0] == ordered[first][0]:
            last += 1
        rank = (first + 1 + last) / 2
        positive_ranks += rank * sum(label for _, label in ordered[first:last])
        first = last
    return (positive_ranks - positives * (positives + 1) / 2) / (positives * negatives)


def evaluate_row(row: dict, probabilities) -> dict:
    outcomes = row["candidate_outcome"]
    candidates, factors = outcomes.shape
    if tuple(probabilities.shape) != (candidates, factors, 3):
        raise ValueError("Head/cached candidate dimensions differ")
    primary = int(row["primary_factor_index"])
    known = row["pre_outcome"] != 2
    if not bool(known[primary]) or not bool(known.any()):
        raise ValueError("Primary grouped event must be known before edit")
    lost = ((outcomes == 2) & known).sum(dim=1)
    repair = (outcomes[:, primary] == 1) & row["base_preserved"].bool()
    safe = repair & (lost == 0)
    harmful = repair & (lost > 0)
    if bool((safe & harmful).any()) or bool(((safe | harmful) != repair).any()):
        raise ValueError("Safe/harmful repair partition differs")
    # Every score component is a model prediction of a *required* event.
    # The exact base-preservation mask is available equally to both arms.
    required = [probabilities[:, primary, 1]]
    for factor in range(factors):
        if factor != primary and bool(known[factor]):
            required.append(1.0 - probabilities[:, factor, 2])
    import torch
    scores = torch.stack(required, dim=1).min(dim=1).values
    scores = torch.where(row["base_preserved"].bool(), scores, 0.0)
    selected = int(scores.argmax())
    score_list = [float(score) for score in scores]
    safe_list = [bool(value) for value in safe]
    harmful_list = [bool(value) for value in harmful]
    return {
        "source_key": str(row["identity"]["source_key"]),
        "source_index": int(row["identity"]["source_index"]),
        "safe_exists": any(safe_list),
        "safe_candidates": sum(safe_list),
        "harmful_repair_candidates": sum(harmful_list),
        "graph_score": max(score_list),
        "within_safe_vs_other_pair_accuracy": pair_accuracy(
            [score for score, good in zip(score_list, safe_list) if good],
            [score for score, good in zip(score_list, safe_list) if not good]),
        "within_safe_vs_harmful_repair_pair_accuracy": pair_accuracy(
            [score for score, good in zip(score_list, safe_list) if good],
            [score for score, bad in zip(score_list, harmful_list) if bad]),
        "selected_index": selected,
        "selected_safe": safe_list[selected],
        "selected_repair": bool(repair[selected]),
        "selected_checkability_loss": bool(lost[selected] > 0),
        "candidate_scores": score_list,
        "candidate_safe_labels": safe_list,
        "candidate_harmful_repair_labels": harmful_list,
    }


def summarize(records: list[dict]) -> dict:
    supported = [item for item in records if item["safe_exists"]]
    informative = [item["within_safe_vs_other_pair_accuracy"] for item in records
                   if item["within_safe_vs_other_pair_accuracy"] is not None]
    mixed = [item["within_safe_vs_harmful_repair_pair_accuracy"] for item in records
             if item["within_safe_vs_harmful_repair_pair_accuracy"] is not None]
    if len(records) != 7510 or len(supported) != 1679 or len(mixed) != 24:
        raise ValueError("Grouped event support differs from completed pool audit")
    return {
        "event_rows": len(records),
        "safe_supported_rows": len(supported),
        "graph_safe_support_auroc": rank_auc(records),
        "safe_vs_other_informative_rows": len(informative),
        "mean_safe_vs_other_pair_accuracy": sum(informative) / len(informative),
        "safe_vs_harmful_repair_mixed_rows": len(mixed),
        "mean_safe_vs_harmful_repair_pair_accuracy": sum(mixed) / len(mixed),
        "selected_safe_all_rows": sum(item["selected_safe"] for item in records),
        "selected_safe_on_supported": sum(item["selected_safe"] for item in supported),
        "selected_checkability_loss_rows": sum(item["selected_checkability_loss"]
                                               for item in records),
        "selected_repair_rows": sum(item["selected_repair"] for item in records),
    }


def load_head(probe, directory: Path, kind: str, cache, device):
    import torch

    status = read_json(directory / "status.json")
    checkpoint_path = directory / "best.pt"
    statistics_path = directory / "training_statistics.pt"
    if (status.get("status") != "complete" or
            sha256(checkpoint_path) != status["best_checkpoint_sha256"] or
            sha256(directory / "summary.json") != status["summary_sha256"]):
        raise ValueError(f"Unverified completed head: {kind}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (config["model"] != kind or
            sha256(statistics_path) != config["training_statistics_sha256"] or
            config["cache_provenance"] != cache.provenance):
        raise ValueError(f"Head model, statistics, or cache differs: {kind}")
    statistics = torch.load(statistics_path, map_location="cpu", weights_only=False)
    model = probe.ConsequenceHead(config["model"], config["dimensions"],
                                  config["types"], config["parameter_budget"],
                                  config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, statistics, {
        "checkpoint_sha256": sha256(checkpoint_path),
        "statistics_sha256": sha256(statistics_path),
        "config_sha256": sha256(directory / "config.json"),
        "best_epoch": int(checkpoint["epoch"]),
    }


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import torch

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_directory).resolve()
    if (output.exists() or not study.is_relative_to(repository) or
            not output.is_relative_to(repository)):
        raise ValueError("Study and fresh output must remain inside repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        probe = load_probe(repository)
        seed = study / f"seed{args.seed}"
        cache = probe.Cache(train_directory=seed / "cache_train",
                            val_directory=seed / "cache_val")
        manifest_path = seed / "cache_val" / "val" / "manifest.json"
        manifest = read_json(manifest_path)
        samples = manifest["samples"]
        for field in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
            if samples["a1"][field] != samples["b0"][field]:
                raise ValueError(f"A1/B0 selection source differs: {field}")
        parquet = repository / samples["a1"]["source_parquet"]
        if sha256(parquet) != samples["a1"]["parquet_sha256"]:
            raise ValueError("Grouped selection Parquet differs")
        table = pq.read_table(parquet, columns=["source_key", "source_index",
                                                "constraint_type", "grouped_partition_role"])
        source = {name: table[name].to_pylist() for name in table.column_names}
        if table.num_rows != samples["a1"]["sample_rows"]:
            raise ValueError("Grouped selection row count differs")
        device = torch.device(args.device)
        heads = {kind: load_head(probe, seed / ("head_" + kind), kind, cache, device)
                 for kind in ("a1", "b0")}
        records = {kind: [] for kind in heads}
        seen = set()
        with torch.no_grad():
            for number, row in enumerate(cache.rows("val"), 1):
                identity = row["identity"]
                index = int(identity["split_row_index"])
                if not 0 <= index < table.num_rows or index in seen:
                    raise ValueError("Duplicate or invalid selection row")
                seen.add(index)
                for field in ("source_key", "source_index", "constraint_type"):
                    if identity[field] != source[field][index]:
                        raise ValueError(f"Cache/source identity differs: {index}/{field}")
                if source["grouped_partition_role"][index] != "selection_event":
                    continue
                if identity["constraint_type"] != "conflictWith":
                    raise ValueError("Grouped event has wrong primary family")
                for kind, (model, statistics, _receipt) in heads.items():
                    features, families, _ = probe.prepare_row(
                        row, kind, statistics, device)
                    probabilities = probe.probabilities_checked(
                        model(features, families), statistics["weights"].to(device),
                        families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                    records[kind].append(evaluate_row(row, probabilities))
                if number % 2000 == 0:
                    print(json.dumps({"checked_selection_rows": number,
                                      "event_rows": len(records["a1"])}), flush=True)
        if len(seen) != table.num_rows or len(records["a1"]) != 7510:
            raise ValueError("Incomplete grouped event coverage")
        for left, right in zip(records["a1"], records["b0"]):
            for field in ("source_key", "source_index", "safe_exists",
                          "safe_candidates", "harmful_repair_candidates",
                          "candidate_safe_labels", "candidate_harmful_repair_labels"):
                if left[field] != right[field]:
                    raise ValueError(f"A1/B0 candidate labels differ: {field}")
        summaries = {kind: summarize(items) for kind, items in records.items()}
        for kind, items in records.items():
            path = output / f"{kind}_rows.jsonl"
            with path.open("w") as stream:
                for item in items:
                    stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
            write_json(output / f"{kind}_summary.json", summaries[kind])
        write_json(output / "provenance.json", {
            "stage": "exploratory_grouped_event_frozen_head_repairability",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
            "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "frozen_probe_sha256": sha256(repository / "scripts" /
                                          "train_factor_consequence_probe.py"),
            "cache_provenance": cache.provenance,
            "selection_manifest_sha256": sha256(manifest_path),
            "selection_parquet_sha256": sha256(parquet),
            "heads": {kind: receipt for kind, (_model, _statistics, receipt)
                      in heads.items()},
            "score": "maximum over fixed candidates of minimum predicted primary satisfaction and predicted preservation of each other pre-edit known factor; exact base-preservation gate shared by arms",
            "interpretation_limit": "Inspected grouped development seed and validation-selected frozen heads. Base-preservation gate is exact symbolic side information shared by arms. No calibrated probability, fresh-test claim, or trained factor-pathway ablation follows.",
        })
        write_json(output / "status.json", {
            "status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in
               ("provenance.json", "a1_rows.jsonl", "b0_rows.jsonl",
                "a1_summary.json", "b0_summary.json")},
        })
        print(json.dumps({"status": "complete", "summaries": summaries},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
