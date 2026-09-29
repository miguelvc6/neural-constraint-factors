#!/usr/bin/env python3
"""Separate trivial base deletion from hard collateral-safe action ranking."""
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


CONTRASTS = ("unsafe_base_preserving", "unsafe_primary_fixing")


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


def graph_contrasts(row: dict, safe: list[bool]) -> dict[str, list[bool]]:
    base = [bool(value) for value in row["base_preserved"].tolist()]
    primary = int(row["primary_factor_index"])
    labels = row["candidate_outcome"].tolist()
    if len(base) != len(safe) or len(labels) != len(safe):
        raise ValueError("Candidate dimensions differ")
    return {"unsafe_base_preserving": [keep and not good
                                       for keep, good in zip(base, safe)],
            "unsafe_primary_fixing": [keep and candidate[primary] == 1 and not good
                                      for keep, candidate, good in zip(base, labels, safe)]}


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
        status = json.loads((baseline / "status.json").read_text())
        if (status.get("status") != "complete"
                or sha256(baseline / "summary.json") != status["summary_sha256"]
                or sha256(baseline / "rows.jsonl") != status["rows_sha256"]):
            raise ValueError("Unverified registered bottleneck comparison")
        scores = {(item["model"], int(item["seed"]), item["source_key"]): item
                  for item in map(json.loads, (baseline / "rows.jsonl").open())}
        keys = {key for kind, seed, key in scores if kind == "a1" and seed == 42}
        if len(keys) != 96:
            raise ValueError("Expected 96 registered conflictWith source graphs")
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        os.chdir(source)
        repair = load_module("hard_safe_repair", study / args.repairability_script)
        probe = load_module("hard_safe_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(validation_only=True, val_directory=study / "cache_val_v2")
        measures = defaultdict(list)
        support = defaultdict(int)
        seen = set()
        for row in cache.rows("val"):
            key = str(row["identity"]["source_key"])
            if key not in keys:
                continue
            if key in seen:
                raise ValueError("Repeated source graph")
            seen.add(key)
            safe = repair.full_safe_labels(row)
            negatives = graph_contrasts(row, safe)
            for contrast in CONTRASTS:
                if any(safe) and any(negatives[contrast]):
                    support[contrast] += 1
            for kind in ("a1", "b0"):
                for seed in (42, 43, 44):
                    item = scores[(kind, seed, key)]
                    if item["candidate_safe_labels"] != safe:
                        raise ValueError("Safe candidate label drift")
                    values = item["candidate_scores"]
                    positives = [value for value, good in zip(values, safe) if good]
                    for contrast in CONTRASTS:
                        comparison = [value for value, good in zip(values,
                                                                   negatives[contrast]) if good]
                        accuracy = repair.pair_accuracy(positives, comparison)
                        measures[(contrast, kind, seed)].append({"source_key": key,
                                                                 "pair_accuracy": accuracy,
                                                                 "positive_candidates": len(positives),
                                                                 "negative_candidates": len(comparison)})
        if seen != keys:
            raise ValueError("Incomplete 96-row hard-pair audit")
        metrics = {contrast: {f"{kind}-seed{seed}": {
                    "informative_graphs": sum(item["pair_accuracy"] is not None
                                              for item in measures[(contrast, kind, seed)]),
                    "mean_graph_pair_accuracy": sum(item["pair_accuracy"]
                                                   for item in measures[(contrast, kind, seed)]
                                                   if item["pair_accuracy"] is not None)
                    / support[contrast] if support[contrast] else None}
                    for kind in ("a1", "b0") for seed in (42, 43, 44)}
                   for contrast in CONTRASTS}
        if any(metrics[contrast][name]["informative_graphs"] != support[contrast]
               for contrast in CONTRASTS for name in metrics[contrast]):
            raise ValueError("Models differ in hard-pair support")
        paired = {contrast: {str(seed): metrics[contrast][f"a1-seed{seed}"]["mean_graph_pair_accuracy"]
                              - metrics[contrast][f"b0-seed{seed}"]["mean_graph_pair_accuracy"]
                              if support[contrast] else None
                              for seed in (42, 43, 44)} for contrast in CONTRASTS}
        summary = {"stage": "exploratory_hard_safe_pair_diagnostic_on_inspected_conflictwith_validation",
                   "interpretation_limit": "Hard categories use post-edit labels only for diagnostic grouping. They were not available to the scorer or used for selection; support may be small.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "baseline_summary_sha256": sha256(baseline / "summary.json"),
                   "baseline_rows_sha256": sha256(baseline / "rows.jsonl"),
                   "graph_support": dict(support), "metrics": metrics,
                   "paired_a1_minus_b0": paired}
        write_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for (contrast, kind, seed), items in sorted(measures.items()):
                for item in items:
                    stream.write(json.dumps({"contrast": contrast, "model": kind,
                                             "seed": seed, **item}, sort_keys=True,
                                            allow_nan=False) + "\n")
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json"),
                                            "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "support": dict(support),
                          "paired": paired}, sort_keys=True), flush=True)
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
    return p


if __name__ == "__main__":
    run(parser().parse_args())
