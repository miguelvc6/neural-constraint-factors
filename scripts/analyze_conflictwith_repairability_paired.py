#!/usr/bin/env python3
"""Paired source-graph bootstrap for the frozen-head repairability screen."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random


METRICS = ("graph_auroc", "mean_within_graph_pair_accuracy",
           "safe_selection_rate_on_supported")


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


def auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    sorted_negative = sorted(negative)
    wins = sum(bisect_left(sorted_negative, value)
               + 0.5 * (bisect_right(sorted_negative, value)
                        - bisect_left(sorted_negative, value))
               for value in positive)
    return wins / (len(positive) * len(negative))


def readout(rows: list[dict]) -> dict:
    positive = [row["graph_score"] for row in rows if row["safe_exists"]]
    negative = [row["graph_score"] for row in rows if not row["safe_exists"]]
    pairs = [row["within_graph_pair_accuracy"] for row in rows
             if row["within_graph_pair_accuracy"] is not None]
    return {"graph_auroc": auc(positive, negative),
            "mean_within_graph_pair_accuracy": sum(pairs) / len(pairs) if pairs else None,
            "safe_selection_rate_on_supported": sum(row["selected_safe"] for row in rows
                                                    if row["safe_exists"]) / len(positive)
            if positive else None}


def percentile(sorted_values: list[float], q: float) -> float:
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def run(args: argparse.Namespace) -> None:
    source = Path(args.input_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "running",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        status = json.loads((source / "status.json").read_text())
        if (status.get("status") != "complete"
                or sha256(source / "summary.json") != status["summary_sha256"]
                or sha256(source / "rows.jsonl") != status["rows_sha256"]):
            raise ValueError("Unverified six-head repairability source")
        prior = json.loads((source / "summary.json").read_text())
        rows = [json.loads(line) for line in (source / "rows.jsonl").open()]
        by_head = {}
        for row in rows:
            name = f"{row['model']}-seed{row['seed']}"
            by_head.setdefault(name, {})[row["source_key"]] = row
        names = [f"{kind}-seed{seed}" for kind in ("a1", "b0") for seed in (42, 43, 44)]
        keys = sorted(by_head[names[0]])
        if len(keys) != 96 or any(set(by_head[name]) != set(keys) for name in names):
            raise ValueError("Unpaired or incomplete source identities")
        for name in names:
            observed = readout([by_head[name][key] for key in keys])
            for metric in METRICS:
                if abs(observed[metric] - prior["metrics"][name][metric]) > 1e-12:
                    raise ValueError(f"Source metric does not recompute: {name}/{metric}")
        labels = [by_head[names[0]][key]["safe_exists"] for key in keys]
        if any(by_head[name][key]["safe_exists"] != labels[index]
               for name in names for index, key in enumerate(keys)):
            raise ValueError("Heads disagree about common candidate support")
        rng = random.Random(args.seed)
        draws = {name: [] for name in METRICS}
        valid = 0
        for _ in range(args.draws):
            sampled = [keys[rng.randrange(len(keys))] for _ in keys]
            metrics = {name: readout([by_head[name][key] for key in sampled]) for name in names}
            if any(metrics[name][metric] is None for name in names for metric in METRICS):
                continue
            valid += 1
            for metric in METRICS:
                draws[metric].append(sum(metrics[f"a1-seed{seed}"][metric]
                                         - metrics[f"b0-seed{seed}"][metric]
                                         for seed in (42, 43, 44)) / 3)
        if valid < args.draws * 0.99:
            raise ValueError("Too many bootstrap draws lacked both classes")
        estimates = {}
        for metric in METRICS:
            sorted_draws = sorted(draws[metric])
            observed = sum(prior["paired_a1_minus_b0"][str(seed)][metric]
                           for seed in (42, 43, 44)) / 3
            estimates[metric] = {"observed_mean_seed_difference": observed,
                                 "percentile_95_interval": [percentile(sorted_draws, .025),
                                                            percentile(sorted_draws, .975)],
                                 "fraction_draws_positive": sum(value > 0 for value in sorted_draws)
                                 / len(sorted_draws)}
        result = {"stage": "exploratory_paired_graph_bootstrap_repairability",
                  "interpretation_limit": "Intervals resample source graphs conditional on six fixed heads and an inspected checkpoint-selection validation set. They do not cover parent-training or checkpoint-selection uncertainty.",
                  "source_sha256": sha256(Path(__file__).resolve()),
                  "input_summary_sha256": sha256(source / "summary.json"),
                  "input_rows_sha256": sha256(source / "rows.jsonl"),
                  "seed": args.seed, "draws_requested": args.draws, "draws_valid": valid,
                  "graphs": len(keys), "metrics": estimates}
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "metrics": estimates},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=91427)
    p.add_argument("--draws", type=int, default=5000)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
