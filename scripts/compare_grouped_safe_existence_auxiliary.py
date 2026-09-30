#!/usr/bin/env python3
"""Subject-paired uncertainty for matched train-only safe-existence pilots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROLES = {"selection_event": 7510, "selection_ordinary": 612}
METRICS = (
    "graph_auroc_noisy_or_product",
    "graph_auroc_max_min",
    "safe_vs_other_pair_max_min",
    "selected_safe_on_supported_max_min",
    "selected_checkability_loss_max_min",
    "brier_noisy_or_product",
)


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


def checked_rows(directory: Path, status: dict, name: str) -> dict[str, dict]:
    path = directory / name
    if sha256(path) != status[name + "_sha256"]:
        raise ValueError(f"Row receipt differs: {path}")
    items = [json.loads(line) for line in path.open()]
    result = {item["source_key"]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Repeated source key: {path}")
    return result


def weighted_auc(scores, labels, weights) -> float:
    import numpy as np

    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    positive = weights[order] * labels[order]
    negative = weights[order] * (1 - labels[order])
    _, first = np.unique(ordered, return_index=True)
    pos = np.add.reduceat(positive, first)
    neg = np.add.reduceat(negative, first)
    if pos.sum() <= 0 or neg.sum() <= 0:
        raise ValueError("Bootstrap draw omitted a graph class")
    preceding_negative = np.cumsum(neg) - neg
    return float((pos * (preceding_negative + 0.5 * neg)).sum() /
                 (pos.sum() * neg.sum()))


def arrays(items: list[dict]) -> dict:
    import numpy as np

    return {
        "labels": np.asarray([int(item["safe_exists"]) for item in items]),
        "noisy_or": np.asarray([item["graph_scores"]["noisy_or_product"]
                                for item in items], dtype=np.float64),
        "max_min": np.asarray([item["graph_scores"]["max_min"]
                               for item in items], dtype=np.float64),
        "pairs": np.asarray([
            item["safe_vs_other_pair_accuracy"]["max_min"]
            if item["safe_vs_other_pair_accuracy"]["max_min"] is not None
            else np.nan for item in items], dtype=np.float64),
        "selected_safe": np.asarray([
            item["selected_safe"]["max_min"] for item in items],
            dtype=np.float64),
        "selected_loss": np.asarray([
            item["selected_checkability_loss"]["max_min"] for item in items],
            dtype=np.float64),
    }


def metrics(item: dict, weights) -> dict[str, float]:
    import numpy as np

    labels = item["labels"]
    pairs = item["pairs"]
    supported = weights * labels
    informative = weights * np.isfinite(pairs)
    probability = np.clip(item["noisy_or"], 1e-6, 1 - 1e-6)
    return {
        "graph_auroc_noisy_or_product": weighted_auc(
            item["noisy_or"], labels, weights),
        "graph_auroc_max_min": weighted_auc(item["max_min"], labels, weights),
        "safe_vs_other_pair_max_min": float(
            (np.nan_to_num(pairs) * informative).sum() / informative.sum()),
        "selected_safe_on_supported_max_min": float(
            (item["selected_safe"] * supported).sum() / supported.sum()),
        "selected_checkability_loss_max_min": float(
            (item["selected_loss"] * weights).sum() / weights.sum()),
        "brier_noisy_or_product": float(
            (((probability - labels) ** 2) * weights).sum() / weights.sum()),
    }


def check_summary(observed: dict, summary: dict, *, supported: int) -> None:
    expected = {
        "graph_auroc_noisy_or_product":
            summary["noisy_or_product"]["graph_safe_support_auroc"],
        "graph_auroc_max_min": summary["max_min"]["graph_safe_support_auroc"],
        "safe_vs_other_pair_max_min":
            summary["max_min"]["mean_safe_vs_other_pair_accuracy"],
        "selected_safe_on_supported_max_min":
            summary["max_min"]["selected_safe_on_supported"] / supported,
        "selected_checkability_loss_max_min":
            summary["max_min"]["selected_checkability_loss_rows"] /
            summary["rows"],
        "brier_noisy_or_product": summary["noisy_or_product"]["brier"],
    }
    for name in METRICS:
        if abs(observed[name] - expected[name]) > 1e-9:
            raise ValueError(f"Summary mismatch for {name}: {observed[name]} != {expected[name]}")


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    evaluation = Path(args.evaluation_directory).resolve()
    baseline = Path(args.baseline_directory).resolve()
    output = Path(args.output).resolve()
    if (args.draws <= 0 or output.exists() or
            any(not path.is_relative_to(repository) for path in
                (study, evaluation, baseline, output))):
        raise ValueError("Expected positive draws, in-repository paths, and fresh output")
    eval_status = read_json(evaluation / "status.json")
    eval_provenance = read_json(evaluation / "provenance.json")
    base_status = read_json(baseline / "status.json")
    base_provenance = read_json(baseline / "provenance.json")
    if (eval_status.get("status") != "complete" or
            base_status.get("status") != "complete" or
            sha256(evaluation / "provenance.json") !=
            eval_status["provenance.json_sha256"] or
            sha256(evaluation / "summary.json") !=
            eval_status["summary.json_sha256"] or
            sha256(baseline / "provenance.json") !=
            base_status["provenance.json_sha256"] or
            eval_provenance["baseline_status_sha256"] !=
            sha256(baseline / "status.json") or
            eval_provenance["selection_manifest_sha256"] !=
            base_provenance["selection_manifest_sha256"] or
            eval_provenance["selection_parquet_sha256"] !=
            base_provenance["selection_parquet_sha256"]):
        raise ValueError("Completed pilot provenance differs")
    summary = read_json(evaluation / "summary.json")
    manifest_path = study / "seed42/cache_val/val/manifest.json"
    manifest = read_json(manifest_path)
    parquet = repository / manifest["samples"]["a1"]["source_parquet"]
    if (sha256(manifest_path) != eval_provenance["selection_manifest_sha256"] or
            sha256(parquet) != eval_provenance["selection_parquet_sha256"]):
        raise ValueError("Selection source receipt differs")
    source = pq.read_table(parquet, columns=["source_key", "source_index",
                                             "subject", "constraint_type",
                                             "grouped_partition_role"]).to_pydict()
    metadata = {role: {} for role in ROLES}
    for index, key in enumerate(source["source_key"]):
        role = source["grouped_partition_role"][index]
        if role not in ROLES or source["constraint_type"][index] != "conflictWith":
            continue
        if key in metadata[role]:
            raise ValueError("Repeated source key")
        metadata[role][key] = (str(source["subject"][index]),
                               int(source["source_index"][index]))
    outcome = {}
    for role, count in ROLES.items():
        if len(metadata[role]) != count:
            raise ValueError(f"Unexpected {role} source population")
        keys = sorted(metadata[role])
        subjects = sorted({value[0] for value in metadata[role].values()})
        subject_index = {subject: index for index, subject in enumerate(subjects)}
        groups = np.asarray([subject_index[metadata[role][key][0]]
                             for key in keys], dtype=np.int32)
        population = {}
        for kind in ("a1", "b0"):
            name = f"{role}_{kind}_rows.jsonl"
            original = checked_rows(baseline, base_status, name)
            tuned = checked_rows(evaluation, eval_status, name)
            if set(original) != set(keys) or set(tuned) != set(keys):
                raise ValueError("Selection row keys differ")
            for key in keys:
                if (original[key]["source_index"] != metadata[role][key][1] or
                        tuned[key]["source_index"] != metadata[role][key][1] or
                        original[key]["safe_exists"] != tuned[key]["safe_exists"] or
                        original[key]["safe_candidates"] != tuned[key]["safe_candidates"]):
                    raise ValueError("Selection row identity or label differs")
            population[kind, "baseline"] = arrays([original[key] for key in keys])
            population[kind, "fine_tuned"] = arrays([tuned[key] for key in keys])
        for state in ("baseline", "fine_tuned"):
            if not np.array_equal(population["a1", state]["labels"],
                                  population["b0", state]["labels"]):
                raise ValueError("A1/B0 graph labels differ")
        observed = {f"{kind}_{state}": metrics(
            population[kind, state], np.ones(count))
            for kind in ("a1", "b0") for state in ("baseline", "fine_tuned")}
        supported = int(population["a1", "baseline"]["labels"].sum())
        for kind in ("a1", "b0"):
            for state in ("baseline", "fine_tuned"):
                check_summary(observed[f"{kind}_{state}"],
                              summary[role][kind][state], supported=supported)
        def contrasts(current: dict) -> dict:
            return {name: {
                "a1_fine_minus_b0_fine":
                    current["a1_fine_tuned"][name] - current["b0_fine_tuned"][name],
                "a1_fine_minus_baseline":
                    current["a1_fine_tuned"][name] - current["a1_baseline"][name],
                "b0_fine_minus_baseline":
                    current["b0_fine_tuned"][name] - current["b0_baseline"][name],
                "difference_in_improvement":
                    (current["a1_fine_tuned"][name] - current["a1_baseline"][name]) -
                    (current["b0_fine_tuned"][name] - current["b0_baseline"][name]),
            } for name in METRICS}
        measured = contrasts(observed)
        draws = {name: {contrast: [] for contrast in measured[name]}
                 for name in METRICS}
        rng = np.random.default_rng(args.seed + (0 if role == "selection_event" else 1))
        for draw in range(args.draws):
            sampled = rng.integers(0, len(subjects), size=len(subjects))
            weights = np.bincount(sampled, minlength=len(subjects))[groups].astype(np.float64)
            current = {f"{kind}_{state}": metrics(population[kind, state], weights)
                       for kind in ("a1", "b0")
                       for state in ("baseline", "fine_tuned")}
            delta = contrasts(current)
            for name in METRICS:
                for contrast, value in delta[name].items():
                    draws[name][contrast].append(value)
            if (draw + 1) % 500 == 0:
                print(json.dumps({"role": role, "draws": draw + 1}), flush=True)
        for name in METRICS:
            for contrast, value in measured[name].items():
                measured[name][contrast] = {
                    "observed": value,
                    "paired_subject_bootstrap_ci95": [
                        float(np.quantile(draws[name][contrast], q))
                        for q in (0.025, 0.975)],
                }
        outcome[role] = {
            "rows": count, "safe_supported_rows": supported,
            "canonical_subject_groups": len(subjects),
            "observed": observed, "contrasts": measured,
        }
    result = {
        "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
        "stage": "exploratory_matched_train_only_auxiliary_paired",
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "evaluation_status_sha256": sha256(evaluation / "status.json"),
        "baseline_status_sha256": sha256(baseline / "status.json"),
        "selection_manifest_sha256": sha256(manifest_path),
        "selection_parquet_sha256": sha256(parquet),
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "draws": args.draws, "seed": args.seed,
                      "rng": "numpy.default_rng"},
        "roles": outcome,
        "interpretation_limit": "One inspected development seed with validation-selected warm starts. Ordinary training labels only, fixed final epoch, no event-label training. Exploratory uncertainty does not replace frozen three-seed and pressure-off tests.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "roles": {
        role: {"rows": item["rows"], "canonical_subject_groups":
               item["canonical_subject_groups"], "contrasts": item["contrasts"]}
        for role, item in outcome.items()}}, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--evaluation-directory", required=True)
    parser.add_argument("--baseline-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=91431)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
