#!/usr/bin/env python3
"""Paired safe-versus-harmful repair ranking on the scarce grouped mixed rows."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


FORMS = {"max_min": "candidate_min_scores",
         "max_product": "candidate_product_scores"}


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


def checked_rows(directory: Path, status: dict, name: str) -> dict[str, dict]:
    path = directory / name
    if sha256(path) != status[name + "_sha256"]:
        raise ValueError(f"Row receipt differs: {path}")
    items = [json.loads(line) for line in path.open()]
    rows = {item["source_key"]: item for item in items}
    if len(rows) != len(items):
        raise ValueError(f"Repeated source key: {path}")
    return rows


def pair_accuracy(scores: list[float], safe: list[int], harmful: list[int]) -> float:
    return sum(1.0 if scores[i] > scores[j] else
               0.5 if scores[i] == scores[j] else 0.0
               for i in safe for j in harmful) / (len(safe) * len(harmful))


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    labels_dir = Path(args.label_directory).resolve()
    graph_dir = Path(args.graph_directory).resolve()
    action_dir = Path(args.action_directory).resolve()
    output = Path(args.output).resolve()
    if (args.draws <= 0 or output.exists() or
            any(not p.is_relative_to(repository) for p in
                (study, labels_dir, graph_dir, action_dir, output))):
        raise ValueError("Expected positive draws, in-repository paths and fresh output")
    dirs = {"labels": labels_dir, "graph_only": graph_dir,
            "graph_plus_action": action_dir}
    statuses = {name: read_json(directory / "status.json")
                for name, directory in dirs.items()}
    provenance = {name: read_json(directory / "provenance.json")
                  for name, directory in dirs.items()}
    for name, directory in dirs.items():
        if (statuses[name].get("status") != "complete" or
                sha256(directory / "provenance.json") !=
                statuses[name]["provenance.json_sha256"]):
            raise ValueError(f"Completed {name} receipt differs")
    manifest_path = study / "seed42/cache_val/val/manifest.json"
    manifest = read_json(manifest_path)
    parquet = repository / manifest["samples"]["a1"]["source_parquet"]
    manifest_hash, parquet_hash = sha256(manifest_path), sha256(parquet)
    for name in dirs:
        if (provenance[name]["selection_manifest_sha256"] != manifest_hash or
                provenance[name]["selection_parquet_sha256"] != parquet_hash):
            raise ValueError(f"{name} selection source receipt differs")
    columns = pq.read_table(parquet, columns=["source_key", "source_index",
                                             "subject", "constraint_type",
                                             "grouped_partition_role"]).to_pydict()
    metadata = {}
    for index, key in enumerate(columns["source_key"]):
        if columns["grouped_partition_role"][index] != "selection_event":
            continue
        if columns["constraint_type"][index] != "conflictWith" or key in metadata:
            raise ValueError("Unexpected event source")
        metadata[key] = (str(columns["subject"][index]),
                         int(columns["source_index"][index]))
    if len(metadata) != 7510:
        raise ValueError("Grouped event population differs")
    label_rows = {}
    score_rows = {}
    for arm in ("a1", "b0"):
        label_rows[arm] = checked_rows(
            labels_dir, statuses["labels"], f"{arm}_rows.jsonl")
        for state in ("graph_only", "graph_plus_action"):
            score_rows[arm, state] = checked_rows(
                dirs[state], statuses[state],
                f"selection_event_{arm}_rows.jsonl")
        if (set(label_rows[arm]) != set(metadata) or
                any(set(score_rows[arm, state]) != set(metadata)
                    for state in ("graph_only", "graph_plus_action"))):
            raise ValueError("Event row identities differ")
    mixed = []
    for key in sorted(metadata):
        a1, b0 = label_rows["a1"][key], label_rows["b0"][key]
        for field in ("candidate_safe_labels", "candidate_harmful_repair_labels"):
            if a1[field] != b0[field]:
                raise ValueError("A1/B0 candidate labels differ")
        for arm in ("a1", "b0"):
            if label_rows[arm][key]["source_index"] != metadata[key][1]:
                raise ValueError("Label/source identity differs")
            for state in ("graph_only", "graph_plus_action"):
                row = score_rows[arm, state][key]
                if (row["source_index"] != metadata[key][1] or
                        row["safe_exists"] != label_rows[arm][key]["safe_exists"] or
                        row["safe_candidates"] != label_rows[arm][key]["safe_candidates"]):
                    raise ValueError("Score/label identity differs")
        if any(a1["candidate_safe_labels"]) and any(
                a1["candidate_harmful_repair_labels"]):
            mixed.append(key)
    if len(mixed) != 24:
        raise ValueError("Mixed safe/harmful repair support differs")
    subjects = sorted({metadata[key][0] for key in mixed})
    subject_index = {subject: i for i, subject in enumerate(subjects)}
    groups = np.asarray([subject_index[metadata[key][0]] for key in mixed],
                        dtype=np.int32)
    arrays = {}
    selected = {}
    for arm in ("a1", "b0"):
        for state in ("graph_only", "graph_plus_action"):
            for form, field in FORMS.items():
                values, counts = [], {"safe": 0, "harmful": 0, "other": 0}
                for key in mixed:
                    label = label_rows[arm][key]
                    safe = [i for i, v in enumerate(label["candidate_safe_labels"]) if v]
                    harmful = [i for i, v in enumerate(
                        label["candidate_harmful_repair_labels"]) if v]
                    row = score_rows[arm, state][key]
                    scores = row[field]
                    if len(scores) != len(label["candidate_safe_labels"]):
                        raise ValueError("Candidate score/label length differs")
                    values.append(pair_accuracy(scores, safe, harmful))
                    chosen = max(range(len(scores)), key=lambda i: scores[i])
                    outcome = ("safe" if chosen in safe else
                               "harmful" if chosen in harmful else "other")
                    counts[outcome] += 1
                    if bool(chosen in safe) != row["selected_safe"][form]:
                        raise ValueError("Selector tie behavior differs")
                arrays[arm, state, form] = np.asarray(values, dtype=np.float64)
                selected[arm, state, form] = counts
    rng = np.random.default_rng(args.seed)
    result = {}
    for form in FORMS:
        observed = {f"{arm}_{state}": float(arrays[arm, state, form].mean())
                    for arm in ("a1", "b0")
                    for state in ("graph_only", "graph_plus_action")}
        def contrasts(current):
            return {
                "action_a1_minus_b0":
                    current["a1_graph_plus_action"] - current["b0_graph_plus_action"],
                "a1_action_minus_graph_only":
                    current["a1_graph_plus_action"] - current["a1_graph_only"],
                "b0_action_minus_graph_only":
                    current["b0_graph_plus_action"] - current["b0_graph_only"],
                "difference_in_improvement":
                    (current["a1_graph_plus_action"] - current["a1_graph_only"]) -
                    (current["b0_graph_plus_action"] - current["b0_graph_only"]),
            }
        deltas = contrasts(observed)
        sampled = {name: [] for name in deltas}
        for draw in range(args.draws):
            picks = rng.integers(0, len(subjects), size=len(subjects))
            weights = np.bincount(picks, minlength=len(subjects))[groups]
            current = {f"{arm}_{state}": float(np.average(
                arrays[arm, state, form], weights=weights))
                for arm in ("a1", "b0")
                for state in ("graph_only", "graph_plus_action")}
            for name, value in contrasts(current).items():
                sampled[name].append(value)
        result[form] = {
            "mean_pair_accuracy": observed,
            "selected_outcome_counts": {
                f"{arm}_{state}": selected[arm, state, form]
                for arm in ("a1", "b0")
                for state in ("graph_only", "graph_plus_action")},
            "contrasts": {name: {
                "observed": value,
                "paired_subject_bootstrap_ci95": [
                    float(np.quantile(sampled[name], q)) for q in (0.025, 0.975)]}
                for name, value in deltas.items()},
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "complete", "stage": "exploratory_mixed_repair_pair_comparison",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "input_status_sha256": {name: sha256(directory / "status.json")
                                for name, directory in dirs.items()},
        "selection_manifest_sha256": manifest_hash,
        "selection_parquet_sha256": parquet_hash,
        "mixed_event_rows": len(mixed), "canonical_subject_groups": len(subjects),
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "draws": args.draws, "seed": args.seed,
                      "rng": "numpy.default_rng"},
        "forms": result,
        "interpretation_limit": "Only 24 mixed event rows from one inspected development seed; post-result analysis with fixed candidate pools and validation-selected warm starts. No full-policy or pathway-causal claim.",
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "mixed_event_rows": len(mixed),
                      "canonical_subject_groups": len(subjects),
                      "forms": result}, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--label-directory", required=True)
    parser.add_argument("--graph-directory", required=True)
    parser.add_argument("--action-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=91432)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
