#!/usr/bin/env python3
"""Audit and compare all six canonical frozen-consequence probe evaluations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

SEEDS = (42, 43, 44)
MODELS = ("a1", "b0")
METHODS = ("learned", "a1_existing_binary_head", "train_family_class_prior",
           "exact_symbolic_pool", "original_b0_proposal", "original_a1_proposal")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def source_id(record):
    return str(record["identity"]["source_key"])


def load_runs(root, a1_source_root=None):
    runs, inputs, reference = {}, {}, None
    for model in MODELS:
        for seed in SEEDS:
            directory = root / f"{model}-seed{seed}" / "canonical_a30"
            files = {name: directory / name for name in ("summary.json", "status.json", "validation_rows.jsonl")}
            summary, status = load_json(files["summary.json"]), load_json(files["status.json"])
            if summary.get("status") != "complete" or status.get("status") != "complete" or not summary.get("evaluation_only"):
                raise ValueError(f"Incomplete canonical evaluation: {directory}")
            for name, key in (("summary.json", "summary_sha256"), ("validation_rows.jsonl", "validation_rows_sha256")):
                if sha256(files[name]) != status.get(key):
                    raise ValueError(f"Canonical evaluation receipt mismatch: {files[name]}")
            config = summary["config"]
            if config["model"] != model or config["seed"] != seed:
                raise ValueError(f"Wrong model/seed identity in {directory}")
            source_directory = (a1_source_root / f"a1-seed{seed}") if model == "a1" and a1_source_root else directory.parent
            checkpoint, training_statistics = source_directory / "best.pt", source_directory / "training_statistics.pt"
            if sha256(checkpoint) != summary["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint provenance mismatch in {directory}")
            if sha256(training_statistics) != summary["training_statistics_sha256"] or sha256(training_statistics) != config["training_statistics_sha256"]:
                raise ValueError(f"Training-statistics provenance mismatch in {directory}")
            comparison_contract = {
                "validation_cache": summary["cache_provenance"],
                "training_chunks": config["cache_provenance"]["chunks"]["train"],
                "training_manifest": config["cache_provenance"]["train_manifest_sha256"],
                "evaluation_device": summary["evaluation_device"],
                "evaluation_torch_version": summary["evaluation_torch_version"],
                "evaluation_source_sha256": summary["evaluation_source_sha256"],
                "training_source_sha256": config["source_sha256"],
                "settings": {key: config[key] for key in ("parameter_budget", "epochs", "patience", "learning_rate",
                    "weight_decay", "dropout", "weight_cap", "batch_rows", "prior_weights", "risk_contract", "probability_correction")},
            }
            if reference is None:
                reference = comparison_contract
            elif comparison_contract != reference:
                raise ValueError(f"Non-comparable cache, evaluation runtime, or fitting contract in {directory}")
            records = {name: {} for name in METHODS}
            with files["validation_rows.jsonl"].open() as stream:
                for line in stream:
                    record = json.loads(line)
                    name, identity = record["method"], source_id(record)
                    if name not in records or identity in records[name]:
                        raise ValueError(f"Unknown method or duplicate row: {directory}, {name}, {identity}")
                    if record["identity"]["split"] != "val":
                        raise ValueError("Only validation rows are allowed in this comparison")
                    records[name][identity] = record
            for name in METHODS:
                if set(records[name]) != set(records["learned"]) or not records[name]:
                    raise ValueError(f"Missing rows for method {name} in {directory}")
                if len(records[name]) != summary["metrics"][name]["rows"]:
                    raise ValueError("Summary and per-row record counts differ")
            runs[(model, seed)] = {"directory": str(directory), "summary": summary, "records": records}
            inputs[f"{model}-seed{seed}"] = {str(path.resolve()): sha256(path) for path in (*files.values(), checkpoint, training_statistics)}
    reference_rows = runs[("a1", 42)]["records"]
    ordered = sorted(reference_rows["learned"])
    for key, run in runs.items():
        for name, records in run["records"].items():
            if set(records) != set(ordered):
                raise ValueError(f"Evaluation row sets differ for {key}/{name}")
            for identity in ordered:
                record, original = records[identity], reference_rows[name][identity]
                if record["identity"] != original["identity"] or record["candidate_count"] != original["candidate_count"]:
                    raise ValueError("Evaluation identity or candidate count mismatch")
                informative = record["known_contrast_accuracy"] is not None
                if informative != (original["known_contrast_accuracy"] is not None):
                    raise ValueError("Methods disagree on the informative-contrast row set")
                if name != "learned" and record != original:
                    raise ValueError(f"Fixed control predictions differ across head runs: {name}/{identity}")
        learned = run["records"]["learned"]
        for identity in ordered:
            if (learned[identity]["known_contrast_accuracy"] is not None) != (reference_rows["train_family_class_prior"][identity]["known_contrast_accuracy"] is not None):
                raise ValueError("Learned/prior contrast supports differ")
    return runs, ordered, reference, inputs


def metric_values(summary):
    result = {"rows": summary["rows"], "informative_rows": summary["informative_rows"],
              "known_contrast_accuracy": summary["known_contrast_accuracy"]}
    for name, value in summary.get("classification", {}).get("macro_family", {}).items():
        result[f"macro_family_{name}"] = value
    for beta, selected in summary["selection"].items():
        for name, value in selected.items():
            if isinstance(value, (int, float)):
                result[f"beta_{beta}/{name}"] = value
            elif name in {"secondary_regression_rate", "checkability_loss_rate"}:
                result[f"beta_{beta}/{name}"] = value["value"]
            elif name == "historical_fidelity":
                result[f"beta_{beta}/historical_micro_f1"] = value["micro_f1"]
            elif name == "canonical_validator_metrics_unweighted":
                for event, counts in value.items():
                    result[f"beta_{beta}/canonical_{event}"] = counts["value"]
    return result


def seed_aggregates(runs):
    output = {}
    for model in MODELS:
        output[model] = {}
        for method in METHODS:
            per_seed = {str(seed): metric_values(runs[(model, seed)]["summary"]["metrics"][method]) for seed in SEEDS}
            aggregates = {}
            for key in per_seed[str(SEEDS[0])]:
                values = [per_seed[str(seed)][key] for seed in SEEDS]
                if all(value is not None for value in values):
                    aggregates[key] = {"mean": statistics.mean(values), "minimum": min(values), "maximum": max(values)}
                else:
                    aggregates[key] = {"mean": None, "minimum": None, "maximum": None}
            output[model][method] = {"per_seed": per_seed, "across_head_seeds": aggregates}
    return output


def array_for(runs, ordered, model, getter, method="learned"):
    return np.asarray([[getter(runs[(model, seed)]["records"][method][identity]) for identity in ordered] for seed in SEEDS], dtype=float)


def comparisons(runs, ordered, draws=1000, bootstrap_seed=20260928):
    reference = runs[("a1", 42)]["records"]["learned"]
    informative = np.array([reference[key]["known_contrast_accuracy"] is not None for key in ordered], dtype=bool)
    families = defaultdict(list)
    for index, key in enumerate(ordered):
        families[str(reference[key]["identity"]["constraint_type"])].append(index)
    support = {family: {"rows": len(indices), "informative_rows": int(informative[indices].sum()),
                        "limited_for_family_specific_claim": int(informative[indices].sum()) < 100}
               for family, indices in families.items()}
    data = {}
    for model in MODELS:
        data[model] = {
            "contrast": array_for(runs, ordered, model, lambda r: r["known_contrast_accuracy"] if r["known_contrast_accuracy"] is not None else np.nan),
            "risk_regret": array_for(runs, ordered, model, lambda r: r["selection"]["0.0"]["regret"]),
            "normalized_regret": array_for(runs, ordered, model, lambda r: r["selection"]["0.0"]["normalized_regret"]),
            "lost_checkable": array_for(runs, ordered, model, lambda r: r["selection"]["0.0"]["lost_checkable"]),
            "pre_checkable": array_for(runs, ordered, model, lambda r: r["selection"]["0.0"]["pre_checkable"]),
        }
    prior_contrast = array_for(runs, ordered, "a1", lambda r: r["known_contrast_accuracy"] if r["known_contrast_accuracy"] is not None else np.nan,
                               method="train_family_class_prior")
    for model in MODELS:
        for key, array in data[model].items():
            if key == "contrast":
                if not np.isfinite(array[:, informative]).all() or not np.isnan(array[:, ~informative]).all():
                    raise ValueError("Invalid/mismatched informative contrast predictions")
            elif not np.isfinite(array).all():
                raise ValueError(f"Non-finite row-level comparison input {model}/{key}")

    def estimate(indices):
        mask = informative[indices]
        contrast_indices = indices[mask]
        a, b = data["a1"], data["b0"]
        b_regret = float(b["risk_regret"][:, indices].mean())
        a_regret = float(a["risk_regret"][:, indices].mean())
        a_checkable = a["pre_checkable"][:, indices].sum(axis=1)
        b_checkable = b["pre_checkable"][:, indices].sum(axis=1)
        check_delta = float((a["lost_checkable"][:, indices].sum(axis=1) / a_checkable
                            - b["lost_checkable"][:, indices].sum(axis=1) / b_checkable).mean()) if np.all(a_checkable > 0) and np.all(b_checkable > 0) else None
        return {
            "contrast_accuracy_gain_a1_minus_b0": float((a["contrast"][:, contrast_indices] - b["contrast"][:, contrast_indices]).mean()) if len(contrast_indices) else None,
            "contrast_accuracy_gain_a1_minus_prior": float((a["contrast"][:, contrast_indices] - prior_contrast[:, contrast_indices]).mean()) if len(contrast_indices) else None,
            "risk_regret_reduction_b0_minus_a1": b_regret - a_regret,
            "relative_risk_regret_reduction": (b_regret - a_regret) / b_regret if b_regret > 1e-8 else None,
            "normalized_regret_reduction_b0_minus_a1": float((b["normalized_regret"][:, indices] - a["normalized_regret"][:, indices]).mean()),
            "checkability_loss_difference_a1_minus_b0": check_delta,
            "a1_mean_risk_regret": a_regret, "b0_mean_risk_regret": b_regret,
        }

    point = estimate(np.arange(len(ordered)))
    rng, sampled = np.random.default_rng(bootstrap_seed), defaultdict(list)
    groups = [np.asarray(families[name], dtype=int) for name in sorted(families)]
    for _ in range(draws):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        for key, value in estimate(indices).items():
            if value is not None:
                sampled[key].append(value)
    intervals = {}
    for key, value in point.items():
        values = sampled[key]
        intervals[key] = {"estimate": value, "ci95": np.quantile(values, [0.025, 0.975]).tolist() if values else None,
                          "valid_bootstrap_draws": len(values)}
    per_seed = {}
    for index, seed in enumerate(SEEDS):
        a, b = data["a1"], data["b0"]
        a_regret, b_regret = float(a["risk_regret"][index].mean()), float(b["risk_regret"][index].mean())
        per_seed[str(seed)] = {
            "contrast_accuracy_gain_a1_minus_b0": float((a["contrast"][index, informative] - b["contrast"][index, informative]).mean()) if informative.any() else None,
            "risk_regret_reduction_b0_minus_a1": b_regret - a_regret,
            "relative_risk_regret_reduction": (b_regret - a_regret) / b_regret if b_regret > 1e-8 else None}
    return {"point_estimates": point, "paired_ci": intervals, "paired_seed_differences": per_seed,
            "family_support": support, "bootstrap": {"draws": draws, "seed": bootstrap_seed,
                "unit": "source graph", "strata": "primary constraint family", "head_seeds_resampled": False,
                "contrast_support": "Identical label-informative graph set for both heads and prior; no success-dependent filtering",
                "limitations": "Conditional on frozen parents and cached validation sample; duplicate focal-repair grouping unavailable"}}


def gates(aggregates, paired):
    point = paired["point_estimates"]
    a = aggregates["a1"]["learned"]["across_head_seeds"]
    prior = aggregates["a1"]["train_family_class_prior"]["across_head_seeds"]
    contrast_gain = point["contrast_accuracy_gain_a1_minus_prior"]
    nll_gain = prior["macro_family_nll"]["mean"] - a["macro_family_nll"]["mean"]
    learnability = contrast_gain is not None and contrast_gain >= 0.05 and nll_gain > 0
    contrast_advantage = point["contrast_accuracy_gain_a1_minus_b0"]
    relative = point["relative_risk_regret_reduction"]
    all_directions = all(value["contrast_accuracy_gain_a1_minus_b0"] is not None
        and value["contrast_accuracy_gain_a1_minus_b0"] > 0 and value["risk_regret_reduction_b0_minus_a1"] > 0
        for value in paired["paired_seed_differences"].values())
    checkability = point["checkability_loss_difference_a1_minus_b0"]
    promising = contrast_advantage is not None and contrast_advantage >= 0.02 and relative is not None and relative >= 0.05 and all_directions and checkability is not None and checkability <= 0
    uncertain = False
    for name, margin in (("contrast_accuracy_gain_a1_minus_b0", 0.02), ("relative_risk_regret_reduction", 0.05)):
        ci = paired["paired_ci"][name]["ci95"]
        if ci is not None and ci[0] <= -margin and ci[1] >= margin:
            uncertain = True
    ready = bool(learnability and promising and not uncertain)
    return {"decision": "ready_for_joint_design" if ready else "diagnose_before_scale",
        "integrity": "passed", "learnability_passed": bool(learnability), "architectural_promise_passed": bool(promising),
        "three_seed_direction_agreement": all_directions, "uncertainty_spans_substantial_benefit_and_harm": uncertain,
        "risk_task_saturated": relative is None, "nll_improvement_over_training_prior": nll_gain,
        "thresholds": {"contrast_over_prior": 0.05, "contrast_over_b0": 0.02, "relative_raw_risk_regret_reduction": 0.05,
            "nonworse_mean_checkability_loss": True, "all_three_seed_gain_directions": True,
            "negligible_b0_risk_regret": 1e-8},
        "interpretation": "Exploratory resource-allocation screen only; ready_for_joint_design does not authorize or launch training and is not a scientific architecture claim"}


def format_number(value, percent=False):
    if value is None:
        return "not supported"
    return f"{100 * value:.2f}%" if percent else f"{value:.5f}"


def markdown(result):
    lines = ["# Frozen factor-consequence screen", "", f"**Decision: `{result['gates']['decision']}`.**",
        "", "This is an exploratory screen of frozen representations. Seeds 42, 43, and 44 fit new heads on the same full-training parent encoders; they are not independent complete-model training runs.",
        "", "## Canonical learned-head results", "",
        "| Model | Head seed | Macro-family NLL | Known contrast accuracy | Raw risk regret | Normalized regret | Checkability loss |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for seed in SEEDS:
            values = result["aggregates"][model]["learned"]["per_seed"][str(seed)]
            entries = [model.upper(), str(seed), format_number(values["macro_family_nll"]),
                format_number(values["known_contrast_accuracy"], True), format_number(values["beta_0.0/regret"]),
                format_number(values["beta_0.0/normalized_regret"]), format_number(values["beta_0.0/checkability_loss_rate"], True)]
            lines.append("| " + " | ".join(entries) + " |")
    lines.extend(["", "Risk selection here uses beta 0; both fixed beta settings and all controls are retained in the JSON report. The same B0 prior is used for every risk scorer when beta is 0.05.",
        "", "## Paired differences across all three head seeds", "", "| Quantity | Mean estimate | Paired 95% interval |", "|---|---:|---:|"])
    for key, item in result["paired"]["paired_ci"].items():
        interval = item["ci95"]
        lines.append(f"| {key.replace('_', ' ')} | {format_number(item['estimate'])} | " +
                     (f"[{interval[0]:.5f}, {interval[1]:.5f}]" if interval is not None else "not supported") + " |")
    gate = result["gates"]
    lines.extend(["", "## Fixed resource gates", "",
        f"- Learnability: {'passed' if gate['learnability_passed'] else 'not passed'} (at least 5 points over training-only contrast prior and lower three-class macro-family NLL).",
        f"- Promise against equally supervised B0: {'passed' if gate['architectural_promise_passed'] else 'not passed'} (at least 2 contrast points and 5% raw-risk-regret reduction, consistent gain direction in every seed, with no worse mean checkability loss).",
        f"- Wide uncertainty spanning meaningful benefit and harm: {gate['uncertainty_spans_substantial_benefit_and_harm']}.",
        "", "## Contrast support", "", "| Primary family | Graphs | Informative graphs | Family-specific support |",
        "|---|---:|---:|---|"])
    for family, support in sorted(result["paired"]["family_support"].items()):
        lines.append(f"| {family} | {support['rows']} | {support['informative_rows']} | " +
                     ("limited (<100)" if support["limited_for_family_specific_claim"] else "at least 100") + " |")
    lines.extend([
        "", "## Limits", "",
        "The intervals resample source graphs within primary constraint families, keeping each graph's candidate/factor outcomes and all three head-seed predictions together. They do not include full-model training variability. Only the identical label-informative graph set contributes to contrast accuracy; repair failures remain in regret and repair metrics.",
        "", "The validation cache has already been inspected and is used for checkpoint selection. These are balanced-sample diagnostics, not population-weighted estimates or untouched-test results. Missing focal-repair group identifiers prevent stronger duplicate-group resampling. The existing A1 binary head has no unknown class; its calibration is reported only on known outcomes. Exact symbolic scoring is an upper reference only for the declared utility on this finite shared pool.",
        "", "Identical validation chunk hashes establish identical candidate identities and labels for every run; matching row identities and candidate counts are checked separately. All six canonical result receipts, source/runtime contracts, checkpoints, statistics and fixed controls passed comparison checks. A positive gate requests a joint-training design review; it launches no further campaign.", ""])
    return "\n".join(lines)


def run(args):
    root, output = Path(args.results_root).resolve(), Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite comparison: {output}")
    a1_source = Path(args.a1_source_root).resolve() if args.a1_source_root else root.parent / "incoming_h100_results"
    runs, ordered, contract, inputs = load_runs(root, a1_source)
    aggregates = seed_aggregates(runs)
    paired = comparisons(runs, ordered, args.bootstrap_draws, args.bootstrap_seed)
    result = {"status": "complete", "stage": "frozen_representation_exploratory_screen", "seeds": list(SEEDS),
        "source_sha256": sha256(__file__), "results_root": str(root), "input_sha256": inputs,
        "comparison_contract": contract, "row_count": len(ordered),
        "source_identity_sha256": hashlib.sha256("\n".join(ordered).encode()).hexdigest(),
        "pool_identity_evidence": "All six canonical validation cache chunk hashes, row identities and candidate counts are identical",
        "aggregates": aggregates, "paired": paired, "gates": gates(aggregates, paired),
        "run_resources": {f"{model}-seed{seed}": {"actual_head_parameters": runs[(model, seed)]["summary"]["config"]["actual_parameters"],
            "directory": runs[(model, seed)]["directory"]} for model in MODELS for seed in SEEDS}}
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (output / "report.md").write_text(markdown(result))
    status = {"status": "complete", "decision": result["gates"]["decision"],
              "comparison_sha256": sha256(output / "summary.json"), "markdown_sha256": sha256(output / "report.md")}
    (output / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--a1-source-root", help="Imported A1 run artifacts; default: RESULTS_ROOT/../incoming_h100_results")
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260928)
    args = parser.parse_args()
    if args.bootstrap_draws < 1:
        parser.error("bootstrap draws must be positive")
    run(args)
