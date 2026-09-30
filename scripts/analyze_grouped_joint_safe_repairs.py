#!/usr/bin/env python3
"""Explore paired checkability-safe event repairs in a completed joint replay.

This post-result readout is descriptive development analysis, not a replacement
for the frozen three-seed gate or sealed confirmation protocol.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys


RUNTIME = Path(".runtime/factor-consequence-20260928")
PAIRED_HELPER = RUNTIME / "compare_grouped_joint_replay.py"
PAIRED_HELPER_SHA256 = "d83d2165106ae2b8d0d3f14a1df2de7f3fb640d6aa68a68d71925f1f331e3344"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_helper(path: Path):
    if sha256(path) != PAIRED_HELPER_SHA256:
        raise ValueError("Paired comparison helper differs from completed replay")
    spec = importlib.util.spec_from_file_location("grouped_safe_repair_helper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load paired comparison helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def counts(row: dict) -> dict[str, int]:
    selected = row["selection"]["0.0"]
    repair = int(selected["eppf"])
    loss = int(selected["lost_checkable"] > 0)
    if repair not in (0, 1):
        raise ValueError("EPPF indicator is not binary")
    return {"repair": repair, "safe_repair": repair * (1 - loss),
            "unsafe_repair": repair * loss}


def summarize(groups: list[dict[str, int]]) -> dict:
    total = {name: sum(group.get(name, 0) for group in groups)
             for name in ("rows", "a1_repair", "a1_safe_repair", "a1_unsafe_repair",
                          "b0_repair", "b0_safe_repair", "b0_unsafe_repair")}
    if total["rows"] <= 0:
        raise ValueError("Empty event sample")
    result = {}
    for name in ("repair", "safe_repair", "unsafe_repair"):
        a1 = total["a1_" + name] / total["rows"]
        b0 = total["b0_" + name] / total["rows"]
        result[name] = {"a1": a1, "b0": b0, "delta_a1_minus_b0": a1 - b0}
    a1_total, b0_total = total["a1_repair"], total["b0_repair"]
    if a1_total <= 0 or b0_total <= 0:
        raise ValueError("A bootstrap sample contains no repairs")
    a1 = total["a1_unsafe_repair"] / a1_total
    b0 = total["b0_unsafe_repair"] / b0_total
    result["loss_given_repair"] = {"a1": a1, "b0": b0,
                                   "delta_a1_minus_b0": a1 - b0}
    return {"counts": total, "metrics": result}


def analyze(repository: Path, replay: Path, draws: int, seed: int) -> dict:
    helper_path = repository / PAIRED_HELPER
    helper = load_helper(helper_path)
    provenance = helper.replay_receipt(replay)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository,
                                     text=True).strip()
    if provenance["source_commit"] != commit:
        raise ValueError("Frozen replay checkout moved")
    pairs = helper.pair_rows(replay)
    if len(pairs) != provenance["rows_per_model"]:
        raise ValueError("Paired replay population differs")
    metadata, metadata_receipt = helper.metadata(repository, provenance, pairs)
    groups = defaultdict(lambda: defaultdict(int))
    event_rows = 0
    for key, (a1_row, b0_row) in pairs.items():
        item = metadata[key]
        if item["role"] != "selection_event":
            continue
        if item["family"] != "conflictWith":
            raise ValueError("Event row has unexpected primary family")
        event_rows += 1
        group = groups[item["subject"]]
        group["rows"] += 1
        for arm, row in (("a1", a1_row), ("b0", b0_row)):
            for name, value in counts(row).items():
                group[arm + "_" + name] += value
    if event_rows != 7510 or len(groups) != metadata_receipt["subjects_by_role"]["selection_event"]:
        raise ValueError("Grouped event rows or subjects differ from paired replay")
    ordered = [dict(groups[subject]) for subject in sorted(groups)]
    observed = summarize(ordered)
    comparison_path = replay / "paired_subject_analysis_v2.json"
    comparison = helper.read_json(comparison_path)
    if (comparison.get("status") != "complete" or
            comparison.get("replay_status_sha256") != sha256(replay / "status.json") or
            comparison.get("metadata", {}).get("subject_role_map_sha256") !=
            metadata_receipt["subject_role_map_sha256"]):
        raise ValueError("Completed paired comparison differs from replay")
    for arm in ("a1", "b0"):
        expected = comparison["analyses"]["selection_event"]["metrics"]["eppf"][arm]
        if abs(observed["metrics"]["repair"][arm] - expected) > 1e-12:
            raise ValueError(f"Selected {arm} EPPF differs from paired comparison")
    samples = {name: [] for name in observed["metrics"]}
    rng = random.Random(seed)
    for _ in range(draws):
        draw = rng.choices(ordered, k=len(ordered))
        metrics = summarize(draw)["metrics"]
        for name in samples:
            samples[name].append(metrics[name]["delta_a1_minus_b0"])
    for name, values in samples.items():
        observed["metrics"][name]["paired_subject_bootstrap_ci95"] = [
            helper.percentile(values, 0.025), helper.percentile(values, 0.975)]
        observed["metrics"][name]["valid_draws"] = len(values)
    return {
        "status": "complete", "stage": "grouped_joint_exploratory_safe_repair_analysis",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "paired_helper_sha256": sha256(helper_path),
        "paired_comparison_sha256": sha256(comparison_path),
        "replay_status_sha256": sha256(replay / "status.json"),
        "replay_provenance_sha256": sha256(replay / "provenance.json"),
        "metadata": metadata_receipt,
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "stratum": "selection_event|conflictWith", "draws": draws,
                      "seed": seed},
        "event_rows": event_rows, "event_subject_groups": len(ordered),
        "observed": observed,
        "interpretation_limit": "Exploratory post-result development metric conditional on one joint seed and its fixed candidate pool; it does not replace the declared checkability gate, pressure-off mechanism test, or sealed confirmation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--replay-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=91428)
    args = parser.parse_args()
    repository = Path(args.repository_root).resolve()
    replay = Path(args.replay_directory).resolve()
    output = Path(args.output).resolve()
    if (args.draws <= 0 or output.exists() or not replay.is_relative_to(repository)
            or not output.is_relative_to(repository)):
        raise ValueError("Expected positive draws and a new output inside repository")
    result = analyze(repository, replay, args.draws, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "counts": result["observed"]["counts"],
                      "metrics": result["observed"]["metrics"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
