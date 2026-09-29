#!/usr/bin/env python3
"""Paired graph bootstrap of aligned versus trained factor-state-mean A1."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys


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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checked(path: Path) -> tuple[dict, list[dict]]:
    status = json.loads((path / "status.json").read_text())
    if (status.get("status") != "complete"
            or sha256(path / "summary.json") != status["summary_sha256"]
            or sha256(path / "rows.jsonl") != status["rows_sha256"]):
        raise ValueError(f"Unverified input: {path}")
    return (json.loads((path / "summary.json").read_text()),
            [json.loads(line) for line in (path / "rows.jsonl").open()])


def run(args: argparse.Namespace) -> None:
    aligned_dir = Path(args.aligned_dir).resolve()
    ablated_dir = Path(args.ablated_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        aligned_summary, aligned_rows = checked(aligned_dir)
        ablated_summary, ablated_rows = checked(ablated_dir)
        original = {(int(row["seed"]), row["source_key"]): row for row in aligned_rows
                    if row["model"] == "a1"}
        transformed = {(int(row["seed"]), row["source_key"]): row for row in ablated_rows}
        if len(original) != 288 or set(original) != set(transformed):
            raise ValueError("Expected 96 paired source graphs across three A1 seeds")
        keys = sorted(key for seed, key in original if seed == 42)
        if len(keys) != 96:
            raise ValueError("Repeated or missing source graph")
        for seed in (42, 43, 44):
            if {key for current, key in original if current == seed} != set(keys):
                raise ValueError("Source graph set differs by seed")
            if any(original[(seed, key)]["candidate_safe_labels"]
                   != transformed[(seed, key)]["candidate_safe_labels"] for key in keys):
                raise ValueError("Candidate labels differ between arms")
        paired = load_module("ablation_paired_metrics", Path(args.paired_metrics_script).resolve())
        for seed in (42, 43, 44):
            source = paired.readout([original[(seed, key)] for key in keys])
            target = paired.readout([transformed[(seed, key)] for key in keys])
            for metric in METRICS:
                if (abs(source[metric] - aligned_summary["metrics"][f"a1-seed{seed}"][metric]) > 1e-12
                        or abs(target[metric] - ablated_summary["ablation_metrics"][str(seed)][metric]) > 1e-12):
                    raise ValueError(f"Saved metric does not recompute: seed {seed}/{metric}")
        rng = random.Random(args.seed)
        draws = {metric: [] for metric in METRICS}
        valid = 0
        for _ in range(args.draws):
            sample = [keys[rng.randrange(len(keys))] for _ in keys]
            source = {seed: paired.readout([original[(seed, key)] for key in sample])
                      for seed in (42, 43, 44)}
            target = {seed: paired.readout([transformed[(seed, key)] for key in sample])
                      for seed in (42, 43, 44)}
            if any(source[seed][metric] is None or target[seed][metric] is None
                   for seed in (42, 43, 44) for metric in METRICS):
                continue
            valid += 1
            for metric in METRICS:
                draws[metric].append(sum(source[seed][metric] - target[seed][metric]
                                         for seed in (42, 43, 44)) / 3)
        if valid < args.draws * .99:
            raise ValueError("Too many draws lack safe or unsafe graphs")
        estimates = {}
        for metric in METRICS:
            values = sorted(draws[metric])
            observed = sum(aligned_summary["metrics"][f"a1-seed{seed}"][metric]
                           - ablated_summary["ablation_metrics"][str(seed)][metric]
                           for seed in (42, 43, 44)) / 3
            estimates[metric] = {"observed_aligned_minus_ablated": observed,
                                 "percentile_95_interval": [paired.percentile(values, .025),
                                                            paired.percentile(values, .975)],
                                 "fraction_draws_positive": sum(value > 0 for value in values)
                                 / len(values)}
        summary = {"stage": "exploratory_paired_graph_bootstrap_trained_factor_state_ablation",
                   "interpretation_limit": "Intervals condition on frozen parent representations and selected head checkpoints on inspected validation. They do not capture full-model training or checkpoint-selection uncertainty.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "aligned_summary_sha256": sha256(aligned_dir / "summary.json"),
                   "ablated_summary_sha256": sha256(ablated_dir / "summary.json"),
                   "seed": args.seed, "draws_requested": args.draws,
                   "draws_valid": valid, "graphs": len(keys), "metrics": estimates}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "metrics": estimates}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aligned-dir", required=True)
    p.add_argument("--ablated-dir", required=True)
    p.add_argument("--paired-metrics-script", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=91427)
    p.add_argument("--draws", type=int, default=5000)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
