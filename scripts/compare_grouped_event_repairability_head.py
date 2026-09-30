#!/usr/bin/env python3
"""Subject-paired uncertainty for the frozen grouped event repairability heads."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


METRICS = (
    "graph_safe_support_auroc",
    "mean_safe_vs_other_pair_accuracy",
    "mean_safe_vs_harmful_repair_pair_accuracy",
    "selected_safe_on_supported_rate",
    "selected_safe_all_rows_rate",
    "selected_checkability_loss_rows_rate",
    "selected_repair_rows_rate",
)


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


def read_rows(path: Path, expected_hash: str) -> dict[str, dict]:
    if sha256(path) != expected_hash:
        raise ValueError(f"Repairability row receipt differs: {path}")
    rows = {}
    for line in path.open():
        row = json.loads(line)
        key = str(row["source_key"])
        if key in rows:
            raise ValueError(f"Repeated source key: {key}")
        rows[key] = row
    return rows


def weighted_auc(scores, labels, weights) -> float:
    import numpy as np

    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    positive = weights[order] * labels[order]
    negative = weights[order] * (1 - labels[order])
    _, first = np.unique(ordered_scores, return_index=True)
    pos = np.add.reduceat(positive, first)
    neg = np.add.reduceat(negative, first)
    total_pos, total_neg = pos.sum(), neg.sum()
    if total_pos <= 0 or total_neg <= 0:
        raise ValueError("Bootstrap draw has one repairability class")
    prior_neg = np.cumsum(neg) - neg
    return float(np.sum(pos * (prior_neg + 0.5 * neg)) / (total_pos * total_neg))


def weighted_mean(values, mask, weights) -> float:
    import numpy as np

    selected = weights * mask
    denominator = selected.sum()
    if denominator <= 0:
        raise ValueError("Bootstrap draw omits informative rows")
    return float(np.sum(selected * np.nan_to_num(values)) / denominator)


def metric_arrays(rows) -> dict:
    import numpy as np

    labels = np.asarray([int(row["safe_exists"]) for row in rows], dtype=np.int8)
    safe_other = np.asarray([
        float(row["within_safe_vs_other_pair_accuracy"])
        if row["within_safe_vs_other_pair_accuracy"] is not None else np.nan
        for row in rows], dtype=np.float64)
    safe_harmful = np.asarray([
        float(row["within_safe_vs_harmful_repair_pair_accuracy"])
        if row["within_safe_vs_harmful_repair_pair_accuracy"] is not None else np.nan
        for row in rows], dtype=np.float64)
    return {
        "labels": labels,
        "scores": np.asarray([row["graph_score"] for row in rows], dtype=np.float64),
        "safe_other": safe_other,
        "safe_harmful": safe_harmful,
        "selected_safe": np.asarray([row["selected_safe"] for row in rows],
                                    dtype=np.float64),
        "selected_loss": np.asarray([row["selected_checkability_loss"]
                                     for row in rows], dtype=np.float64),
        "selected_repair": np.asarray([row["selected_repair"] for row in rows],
                                       dtype=np.float64),
        "all": np.ones(len(rows), dtype=bool),
    }


def metrics(arrays: dict, weights) -> dict[str, float]:
    import numpy as np

    labels = arrays["labels"]
    safe_other = arrays["safe_other"]
    safe_harmful = arrays["safe_harmful"]
    return {
        "graph_safe_support_auroc": weighted_auc(arrays["scores"], labels, weights),
        "mean_safe_vs_other_pair_accuracy": weighted_mean(
            safe_other, np.isfinite(safe_other), weights),
        "mean_safe_vs_harmful_repair_pair_accuracy": weighted_mean(
            safe_harmful, np.isfinite(safe_harmful), weights),
        "selected_safe_on_supported_rate": weighted_mean(
            arrays["selected_safe"], labels, weights),
        "selected_safe_all_rows_rate": weighted_mean(
            arrays["selected_safe"], arrays["all"], weights),
        "selected_checkability_loss_rows_rate": weighted_mean(
            arrays["selected_loss"], arrays["all"], weights),
        "selected_repair_rows_rate": weighted_mean(
            arrays["selected_repair"], arrays["all"], weights),
    }


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    probe = Path(args.probe_directory).resolve()
    output = Path(args.output).resolve()
    if (args.draws <= 0 or output.exists() or
            any(not item.is_relative_to(repository) for item in (study, probe, output))):
        raise ValueError("Expected positive draws and a new output inside repository")
    status_path = probe / "status.json"
    provenance_path = probe / "provenance.json"
    status = read_json(status_path)
    provenance = read_json(provenance_path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (status.get("status") != "complete" or
            sha256(provenance_path) != status["provenance.json_sha256"] or
            provenance.get("stage") != "exploratory_grouped_event_frozen_head_repairability" or
            provenance.get("source_commit") != commit):
        raise ValueError("Completed repairability probe provenance differs")
    rows = {}
    summaries = {}
    for arm in ("a1", "b0"):
        rows[arm] = read_rows(probe / (arm + "_rows.jsonl"),
                              status[arm + "_rows.jsonl_sha256"])
        summary_path = probe / (arm + "_summary.json")
        if sha256(summary_path) != status[arm + "_summary.json_sha256"]:
            raise ValueError(f"Repairability summary receipt differs: {arm}")
        summaries[arm] = read_json(summary_path)
    if set(rows["a1"]) != set(rows["b0"]) or len(rows["a1"]) != 7510:
        raise ValueError("A1/B0 event source identities differ")
    source = study / "seed42" / "cache_val" / "val" / "manifest.json"
    manifest = read_json(source)
    parquet = repository / manifest["samples"]["a1"]["source_parquet"]
    if (sha256(source) != provenance["selection_manifest_sha256"] or
            sha256(parquet) != provenance["selection_parquet_sha256"]):
        raise ValueError("Grouped selection source receipt differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "subject", "constraint_type",
                                            "grouped_partition_role"])
    columns = table.to_pydict()
    metadata = {}
    for index, key in enumerate(columns["source_key"]):
        if columns["grouped_partition_role"][index] != "selection_event":
            continue
        if columns["constraint_type"][index] != "conflictWith":
            raise ValueError("Event source has wrong primary family")
        if key in metadata:
            raise ValueError("Repeated selection source key")
        metadata[key] = {"subject": str(columns["subject"][index]),
                         "source_index": int(columns["source_index"][index])}
    if set(metadata) != set(rows["a1"]):
        raise ValueError("Probe event rows differ from selection source")
    subjects = sorted({item["subject"] for item in metadata.values()})
    if len(subjects) != 6402:
        raise ValueError("Grouped event subject count differs")
    index = {subject: i for i, subject in enumerate(subjects)}
    keys = sorted(metadata)
    ordered = {arm: [rows[arm][key] for key in keys] for arm in rows}
    group_index = np.asarray([index[metadata[key]["subject"]] for key in keys])
    for key in keys:
        for arm in ("a1", "b0"):
            row = rows[arm][key]
            if row["source_index"] != metadata[key]["source_index"]:
                raise ValueError(f"Probe/source original index differs: {key}/{arm}")
        for field in ("safe_exists", "safe_candidates", "harmful_repair_candidates",
                      "candidate_safe_labels", "candidate_harmful_repair_labels"):
            if rows["a1"][key][field] != rows["b0"][key][field]:
                raise ValueError(f"A1/B0 event labels differ: {key}/{field}")
    arrays = {arm: metric_arrays(items) for arm, items in ordered.items()}
    observed = {arm: metrics(items, np.ones(len(keys), dtype=np.float64))
                for arm, items in arrays.items()}
    for arm in observed:
        for metric, field in (("graph_safe_support_auroc", "graph_safe_support_auroc"),
                              ("mean_safe_vs_other_pair_accuracy", "mean_safe_vs_other_pair_accuracy"),
                              ("mean_safe_vs_harmful_repair_pair_accuracy",
                               "mean_safe_vs_harmful_repair_pair_accuracy")):
            if abs(observed[arm][metric] - summaries[arm][field]) > 1e-10:
                raise ValueError(f"Observed probe summary differs: {arm}/{metric}")
        if abs(observed[arm]["selected_safe_on_supported_rate"] -
               summaries[arm]["selected_safe_on_supported"] / 1679) > 1e-10:
            raise ValueError(f"Observed safe-selection count differs: {arm}")
    differences = {name: {"a1": observed["a1"][name],
                          "b0": observed["b0"][name],
                          "delta_a1_minus_b0": observed["a1"][name] - observed["b0"][name]}
                   for name in METRICS}
    rng = np.random.default_rng(args.seed)
    samples = {name: [] for name in METRICS}
    for draw_index in range(args.draws):
        picked = rng.integers(0, len(subjects), size=len(subjects))
        weights = np.bincount(picked, minlength=len(subjects))[group_index].astype(np.float64)
        current = {arm: metrics(items, weights) for arm, items in arrays.items()}
        for name in METRICS:
            samples[name].append(current["a1"][name] - current["b0"][name])
        if (draw_index + 1) % 500 == 0:
            print(json.dumps({"completed_draws": draw_index + 1}), flush=True)
    for name in METRICS:
        differences[name]["paired_subject_bootstrap_ci95"] = [
            float(np.quantile(samples[name], quantile)) for quantile in (0.025, 0.975)]
        differences[name]["valid_draws"] = args.draws
    result = {
        "status": "complete",
        "stage": "exploratory_grouped_event_frozen_head_repairability_paired",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "probe_status_sha256": sha256(status_path),
        "probe_provenance_sha256": sha256(provenance_path),
        "probe_rows_sha256": {arm: status[arm + "_rows.jsonl_sha256"]
                              for arm in ("a1", "b0")},
        "event_rows": len(keys),
        "event_subject_groups": len(subjects),
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "draws": args.draws, "seed": args.seed,
                      "rng": "numpy.default_rng"},
        "metrics": differences,
        "interpretation_limit": "Exploratory paired uncertainty on one inspected grouped development seed, fixed candidate pool, validation-selected heads, and a shared exact base-preservation gate; not an architectural attribution or new declared gate.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "event_rows": len(keys),
                      "event_subject_groups": len(subjects), "metrics": differences},
                     sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--probe-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=91430)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
