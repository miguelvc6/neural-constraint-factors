#!/usr/bin/env python3
"""Describe predicted unknown scores on selected grouped event actions.

This conditional diagnostic does not estimate discrimination over unselected
candidates or identify a causal mechanism.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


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


def auc_score(pairs: list[tuple[float, int]]) -> float | None:
    """Mann-Whitney AUC for a higher score predicting a positive label."""
    ordered = sorted(pairs)
    positive = sum(label for _, label in ordered)
    negative = len(ordered) - positive
    if not positive or not negative:
        return None
    positive_rank_sum = 0.0
    first = 0
    while first < len(ordered):
        last = first + 1
        while last < len(ordered) and ordered[last][0] == ordered[first][0]:
            last += 1
        average_rank = (first + 1 + last) / 2
        positive_rank_sum += average_rank * sum(label for _, label in ordered[first:last])
        first = last
    return (positive_rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def describe(rows: list[dict]) -> dict:
    safe = [row["predicted_unknown_rate"] for row in rows
            if row["lost_checkable"] == 0]
    loss = [row["predicted_unknown_rate"] for row in rows
            if row["lost_checkable"] > 0]
    if not safe or not loss:
        raise ValueError("Selected-action diagnostic has only one outcome class")
    pairs = [(row["predicted_unknown_rate"], int(row["lost_checkable"] > 0))
             for row in rows]
    return {
        "selected_actions": len(rows),
        "without_checkability_loss": len(safe),
        "with_checkability_loss": len(loss),
        "mean_predicted_unknown_without_loss": statistics.mean(safe),
        "mean_predicted_unknown_with_loss": statistics.mean(loss),
        "auc_higher_score_predicts_any_loss": auc_score(pairs),
        "actual_lost_factor_rate": (sum(row["lost_checkable"] for row in rows) /
                                    sum(row["pre_checkable"] for row in rows)),
    }


def run(args: argparse.Namespace) -> None:
    source = Path(args.repository_root).resolve()
    sweep = Path(args.sweep_directory).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or not sweep.is_relative_to(source) or
            not output.is_relative_to(source)):
        raise ValueError("Sweep and new output must be inside repository")
    status_path = sweep / "status.json"
    provenance_path = sweep / "provenance.json"
    status = read_json(status_path)
    provenance = read_json(provenance_path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source,
                                     text=True).strip()
    if (status.get("status") != "complete" or
            sha256(provenance_path) != status["provenance.json_sha256"] or
            provenance.get("stage") != "exploratory_grouped_joint_checkability_policy_sweep" or
            provenance.get("source_commit") != commit or
            provenance.get("event_rows") != 7510):
        raise ValueError("Completed sweep provenance differs")
    analyses = {}
    for arm in ("a1", "b0"):
        name = arm + "_rows.jsonl"
        path = sweep / name
        if sha256(path) != status[name + "_sha256"]:
            raise ValueError(f"Sweep row receipt differs: {arm}")
        rows = [json.loads(line) for line in path.open()]
        if len(rows) != 7510 or len({row["identity"]["source_key"] for row in rows}) != 7510:
            raise ValueError(f"Incomplete event rows: {arm}")
        baseline = [row["selection"]["0.0"] for row in rows]
        analyses[arm] = {
            "all_selected": describe(baseline),
            "selected_repairs": describe([row for row in baseline if row["eppf"]]),
        }
    result = {
        "status": "complete", "stage": "grouped_selected_checkability_score_diagnostic",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "sweep_status_sha256": sha256(status_path),
        "sweep_provenance_sha256": sha256(provenance_path),
        "row_sha256": {arm: status[arm + "_rows.jsonl_sha256"]
                       for arm in ("a1", "b0")},
        "score": "mean predicted unknown probability over pre-edit known factors",
        "label": "selected action loses checkability for at least one pre-edit known factor",
        "analyses": analyses,
        "interpretation_limit": "Selected-action conditional association on one inspected development seed. AUC does not measure discrimination among unselected actions, causal effects, or fresh-test generalization.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "analyses": analyses}, sort_keys=True),
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--sweep-directory", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
