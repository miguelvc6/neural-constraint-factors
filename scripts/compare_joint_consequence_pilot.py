#!/usr/bin/env python3
"""Summarize a common-device paired joint-pilot replay and exploratory intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time


METRICS = (
    "primary_fix", "eppf", "base_preserved", "risk", "regret",
    "combined_utility_regret", "normalized_combined_utility_regret",
    "known_contrast_accuracy", "exact_semantic_action",
    "checkability_loss_rate", "secondary_regression_rate",
)
LOWER_IS_BETTER = {"risk", "regret", "combined_utility_regret",
                   "normalized_combined_utility_regret", "checkability_loss_rate",
                   "secondary_regression_rate"}
REPLAY_HASHES = {
    "provenance.json": "provenance_sha256",
    "a1_metrics.json": "a1_metrics_sha256",
    "b0_metrics.json": "b0_metrics_sha256",
    "a1_rows.jsonl": "a1_rows_sha256",
    "b0_rows.jsonl": "b0_rows_sha256",
}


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


def wait_for_replay(replay: Path, session: str, timeout_seconds: int) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status_file = replay / "status.json"
        if status_file.exists():
            status = json.loads(status_file.read_text())
            if status.get("status") == "failed":
                raise RuntimeError(f"Common-device replay failed: {status.get('error')}")
            if status.get("status") == "complete":
                for name, key in REPLAY_HASHES.items():
                    if sha256(replay / name) != status.get(key):
                        raise ValueError(f"Replay completion hash mismatch: {name}")
                return status
        if subprocess.run(["tmux", "has-session", "-t", session],
                          capture_output=True).returncode != 0:
            raise RuntimeError("Replay tmux handle disappeared before completion")
        time.sleep(30)
    raise TimeoutError("Common-device replay did not finish before analysis deadline")


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["identity"]
            key = str(identity["source_key"])
            if key in rows:
                raise ValueError(f"Duplicate validation source key: {key}")
            rows[key] = row
    return rows


def pair_rows(a1: dict[str, dict], b0: dict[str, dict]) -> dict[str, tuple[dict, dict]]:
    if set(a1) != set(b0):
        raise ValueError("A1/B0 validation source keys differ")
    paired = {}
    for key in sorted(a1):
        if a1[key]["identity"] != b0[key]["identity"]:
            raise ValueError(f"A1/B0 validation identity differs: {key}")
        paired[key] = (a1[key], b0[key])
    return paired


def selection(row: dict) -> dict:
    return row["selection"]["0.0"]


def metric_values(rows: list[dict]) -> dict[str, float | None]:
    if not rows:
        raise ValueError("Cannot summarize an empty sample")
    selected = [selection(row) for row in rows]
    result = {}
    for name in METRICS:
        if name in {"checkability_loss_rate", "secondary_regression_rate"}:
            numerator, denominator = (
                ("lost_checkable", "pre_checkable") if name == "checkability_loss_rate"
                else ("secondary_regressions", "secondary_eligible")
            )
            total_denom = sum(int(row[denominator]) for row in selected)
            result[name] = (sum(int(row[numerator]) for row in selected) / total_denom
                            if total_denom else None)
        elif name == "known_contrast_accuracy":
            values = [float(row[name]) for row in rows if row[name] is not None]
            result[name] = sum(values) / len(values) if values else None
        elif name == "exact_semantic_action":
            result[name] = sum(bool(row["fidelity"]["exact_semantic_action"])
                               for row in selected) / len(selected)
        else:
            result[name] = sum(float(row[name]) for row in selected) / len(selected)
    return result


def paired_bootstrap(paired: dict[str, tuple[dict, dict]], *,
                     draws: int, seed: int) -> dict[str, dict]:
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    families = defaultdict(list)
    for key, (a1, _) in paired.items():
        families[str(a1["identity"]["constraint_type"])].append(key)
    groups = [sorted(families[name]) for name in sorted(families)]
    ordered = [key for group in groups for key in group]
    rng = random.Random(seed)
    observed_a1 = metric_values([paired[key][0] for key in ordered])
    observed_b0 = metric_values([paired[key][1] for key in ordered])
    samples = {name: [] for name in METRICS}
    for _ in range(draws):
        chosen = [rng.choice(group) for group in groups for _ in group]
        a1 = metric_values([paired[key][0] for key in chosen])
        b0 = metric_values([paired[key][1] for key in chosen])
        for name in METRICS:
            if a1[name] is not None and b0[name] is not None:
                samples[name].append(a1[name] - b0[name])
    result = {}
    for name in METRICS:
        differences = sorted(samples[name])
        delta = (observed_a1[name] - observed_b0[name]
                 if observed_a1[name] is not None and observed_b0[name] is not None else None)
        result[name] = {
            "a1": observed_a1[name], "b0": observed_b0[name],
            "delta_a1_minus_b0": delta,
            "bootstrap_ci95": (
                [differences[max(0, math.floor(0.025 * (len(differences) - 1)))],
                 differences[min(len(differences) - 1, math.ceil(0.975 * (len(differences) - 1)))]]
                if differences else None
            ),
            "higher_is_better": name not in LOWER_IS_BETTER,
            "bootstrap_draws_valid": len(differences),
        }
    return result


def compact_summary(payload: dict) -> dict:
    selected = payload["selection"]["0.0"]
    return {
        "rows": payload["rows"],
        "informative_rows": payload["informative_rows"],
        "known_contrast_accuracy": payload["known_contrast_accuracy"],
        "classification_macro_family": payload["classification"]["macro_family"],
        "selection": {
            key: selected[key] for key in (
                "primary_fix", "eppf", "base_preserved", "risk", "regret",
                "combined_utility_regret", "normalized_combined_utility_regret",
                "checkability_loss_rate", "secondary_regression_rate",
                "historical_fidelity",
            )
        },
    }


def run(args) -> None:
    study = Path(args.study_root).resolve()
    replay = study / "joint_v1" / args.replay_name
    output = study / "joint_v1" / args.output_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "waiting_for_replay",
                                          "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        wait_for_replay(replay, args.replay_session, args.timeout_seconds)
        metrics = {
            kind: json.loads((replay / f"{kind}_metrics.json").read_text())
            for kind in ("a1", "b0")
        }
        paired = pair_rows(read_rows(replay / "a1_rows.jsonl"),
                           read_rows(replay / "b0_rows.jsonl"))
        if len(paired) != metrics["a1"]["rows"] or len(paired) != metrics["b0"]["rows"]:
            raise ValueError("Paired row count differs from replay metrics")
        curves = {}
        for kind, directory in (("a1", study / "incoming_h100_joint_v1" / args.a1_run_name),
                                ("b0", study / "joint_v1" / args.b0_run_name)):
            baseline = json.loads((directory / "baseline_validation.json").read_text())
            history = json.loads((directory / "learning_curve.json").read_text())
            curves[kind] = {
                "baseline": compact_summary(baseline),
                "epochs": [
                    {"epoch": item["epoch"], "imitation_weight": item["imitation_weight"],
                     "train_mean": item["train_mean"],
                     "validation": compact_summary(item["validation"]),
                     "elapsed_seconds": item["elapsed_seconds"]}
                    for item in history
                ],
            }
        comparison = {
            "stage": "paired_common_device_joint_pilot_development_comparison",
            "interpretation_limit": "Warm-started parents and heads on an inspected validation split; exploratory intervals are not a publishable architecture claim.",
            "source_sha256": sha256(Path(__file__).resolve()),
            "replay_status_sha256": sha256(replay / "status.json"),
            "replay_provenance_sha256": sha256(replay / "provenance.json"),
            "bootstrap": {"method": "stratified source-row resampling within constraint family",
                          "draws": args.bootstrap_draws, "seed": args.seed},
            "rows": len(paired),
            "families": sorted({str(pair[0]["identity"]["constraint_type"])
                                for pair in paired.values()}),
            "common_device": {kind: compact_summary(metrics[kind]) for kind in ("a1", "b0")},
            "paired_deltas": paired_bootstrap(paired, draws=args.bootstrap_draws, seed=args.seed),
            "training_curves": curves,
        }
        atomic_json(output / "comparison.json", comparison)
        atomic_json(output / "status.json", {"status": "complete",
                                              "completed_at": datetime.now(timezone.utc).isoformat(),
                                              "comparison_sha256": sha256(output / "comparison.json")})
        print(json.dumps({"status": "complete", "rows": len(paired),
                          "a1_macro_nll": metrics["a1"]["classification"]["macro_family"]["nll"],
                          "b0_macro_nll": metrics["b0"]["classification"]["macro_family"]["nll"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error),
                                              "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--replay-name", default="comparison-100x32-seed91427")
    parser.add_argument("--output-name", default="paired-analysis-100x32-seed91427")
    parser.add_argument("--a1-run-name", default="a1-100x32-seed91427")
    parser.add_argument("--b0-run-name", default="b0-100x32-seed91427")
    parser.add_argument("--replay-session", default="joint-pair-replay-v1")
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=91427)
    run(parser.parse_args())
