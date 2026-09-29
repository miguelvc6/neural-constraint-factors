#!/usr/bin/env python3
"""Compare paired grouped A1/B0 replay rows by subject, not candidate labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random


FILES = ("provenance.json", "a1_metrics.json", "b0_metrics.json",
         "a1_rows.jsonl", "b0_rows.jsonl", "a1_by_role.json", "b0_by_role.json")
METRICS = ("risk", "regret", "normalized_regret", "primary_fix", "eppf",
           "base_preserved", "known_contrast_accuracy", "checkability_loss_rate",
           "secondary_regression_rate", "historical_fidelity_micro_f1",
           "exact_semantic_action")
LOWER_IS_BETTER = {"risk", "regret", "normalized_regret",
                   "checkability_loss_rate", "secondary_regression_rate"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def replay_receipt(replay: Path) -> dict:
    status = read_json(replay / "status.json")
    if status.get("status") != "complete":
        raise ValueError("Grouped paired replay is incomplete")
    for name in FILES:
        if sha256(replay / name) != status.get(name + "_sha256"):
            raise ValueError(f"Grouped paired replay output differs: {name}")
    provenance = read_json(replay / "provenance.json")
    if (provenance.get("stage") != "grouped_common_device_joint_replay" or
            provenance.get("validation_scope") != "all"):
        raise ValueError("Grouped comparison requires complete selection-cache replay")
    return provenance


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["identity"]["source_key"])
            if key in rows:
                raise ValueError(f"Duplicate grouped replay source key: {key}")
            rows[key] = row
    return rows


def pair_rows(replay: Path) -> dict[str, tuple[dict, dict]]:
    a1 = read_rows(replay / "a1_rows.jsonl")
    b0 = read_rows(replay / "b0_rows.jsonl")
    if not a1 or set(a1) != set(b0):
        raise ValueError("Grouped A1/B0 replay source sets differ")
    for key in a1:
        if a1[key]["identity"] != b0[key]["identity"]:
            raise ValueError(f"Grouped A1/B0 replay identity differs: {key}")
    return {key: (a1[key], b0[key]) for key in sorted(a1)}


def selection(row: dict) -> dict:
    return row["selection"]["0.0"]


def metric_values(rows: list[dict]) -> dict[str, float | None]:
    if not rows:
        raise ValueError("Cannot summarize empty grouped selection rows")
    selected = [selection(row) for row in rows]
    result = {}
    for name in METRICS:
        if name == "known_contrast_accuracy":
            values = [float(row[name]) for row in rows if row[name] is not None]
            result[name] = sum(values) / len(values) if values else None
        elif name in ("checkability_loss_rate", "secondary_regression_rate"):
            numerator, denominator = (("lost_checkable", "pre_checkable")
                                      if name == "checkability_loss_rate" else
                                      ("secondary_regressions", "secondary_eligible"))
            n = sum(int(row[numerator]) for row in selected)
            d = sum(int(row[denominator]) for row in selected)
            result[name] = n / d if d else None
        elif name == "historical_fidelity_micro_f1":
            counts = {key: sum(int(action[key]) for row in selected
                               for action in row["fidelity"]["actions"].values())
                      for key in ("tp", "fp", "fn")}
            d = 2 * counts["tp"] + counts["fp"] + counts["fn"]
            result[name] = 2 * counts["tp"] / d if d else 0.0
        elif name == "exact_semantic_action":
            result[name] = sum(bool(row["fidelity"]["exact_semantic_action"])
                               for row in selected) / len(selected)
        else:
            result[name] = sum(float(row[name]) for row in selected) / len(selected)
    return result


def percentile(values: list[float], proportion: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = proportion * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metadata(source: Path, provenance: dict, pairs: dict) -> tuple[dict, dict]:
    import pyarrow.parquet as pq

    role_receipt = provenance["grouped_role_receipt"]
    parquet = source / role_receipt["parquet"]
    if sha256(parquet) != role_receipt["parquet_sha256"]:
        raise ValueError("Grouped replay role Parquet changed")
    table = pq.read_table(parquet, columns=["source_key", "source_index", "subject",
                                            "constraint_type", "grouped_partition_role"])
    columns = {name: table[name].to_pylist() for name in table.column_names}
    result = {}
    subject_roles = {}
    for key, (a1, _) in pairs.items():
        identity = a1["identity"]
        index = int(identity["split_row_index"])
        if index < 0 or index >= table.num_rows:
            raise ValueError("Grouped replay row outside source Parquet")
        for field in ("source_key", "source_index", "constraint_type"):
            if columns[field][index] != identity[field]:
                raise ValueError(f"Grouped replay/source identity differs: {field}:{index}")
        role = columns["grouped_partition_role"][index]
        if role not in ("selection_event", "selection_ordinary"):
            raise ValueError("Grouped comparison contains a non-selection row")
        if role == "selection_event" and identity["constraint_type"] != "conflictWith":
            raise ValueError("Grouped interaction event has another primary family")
        subject = columns["subject"][index]
        if subject is None:
            raise ValueError("Grouped selection row lacks a subject identity")
        if subject in subject_roles and subject_roles[subject] != role:
            raise ValueError("Grouped subject crosses selection roles")
        subject_roles[subject] = role
        result[key] = {"role": role, "subject": str(subject),
                       "family": str(identity["constraint_type"]), "index": index}
    counts = {role: sum(item["role"] == role for item in result.values())
              for role in ("selection_event", "selection_ordinary")}
    if counts != {role: role_receipt["role_counts"].get(role, 0) for role in counts}:
        raise ValueError("Grouped replay role counts differ from provenance")
    for model in ("a1", "b0"):
        saved = read_json(Path(provenance["artifact_roots"][model + "_run"]) / "status.json")
        if saved.get("status") != "complete":
            raise ValueError(f"Grouped {model} joint run no longer complete")
    return result, {"parquet_sha256": role_receipt["parquet_sha256"],
                    "source_keys_sha256": digest_lines(sorted(result)),
                    "subject_role_map_sha256": digest_lines([
                        f"{key}|{result[key]['subject']}|{result[key]['role']}|{result[key]['family']}"
                        for key in sorted(result)]),
                    "rows_by_role": counts, "subjects_by_role": {
                        role: sum(value == role for value in subject_roles.values())
                        for role in counts}}


def analyze_scope(pairs: dict, meta: dict, *, role: str | None,
                  draws: int, seed: int) -> dict:
    keys = [key for key in pairs if role is None or meta[key]["role"] == role]
    if not keys:
        return {"rows": 0, "subject_groups": 0}
    subjects = defaultdict(list)
    for key in keys:
        item = meta[key]
        subjects[(item["role"], item["subject"])].append(key)
    strata = defaultdict(list)
    mixed = 0
    for group, group_keys in subjects.items():
        first = min(group_keys, key=lambda key: meta[key]["index"])
        anchor = meta[first]["family"]
        mixed += int(len({meta[key]["family"] for key in group_keys}) > 1)
        strata[(group[0], anchor)].append(group)
    strata = {name: sorted(groups) for name, groups in sorted(strata.items())}
    def arm_values(chosen: list[str], arm: int) -> dict:
        return metric_values([pairs[key][arm] for key in chosen])
    observed = {"a1": arm_values(keys, 0), "b0": arm_values(keys, 1)}
    samples = {name: [] for name in METRICS}
    rng = random.Random(seed)
    for _ in range(draws):
        chosen_groups = [rng.choice(groups) for groups in strata.values() for _ in groups]
        chosen = [key for group in chosen_groups for key in subjects[group]]
        a1, b0 = arm_values(chosen, 0), arm_values(chosen, 1)
        for name in METRICS:
            if a1[name] is not None and b0[name] is not None:
                samples[name].append(a1[name] - b0[name])
    metrics = {}
    for name in METRICS:
        a1, b0 = observed["a1"][name], observed["b0"][name]
        delta = a1 - b0 if a1 is not None and b0 is not None else None
        metrics[name] = {"a1": a1, "b0": b0, "delta_a1_minus_b0": delta,
                         "favorable_direction": "negative" if name in LOWER_IS_BETTER else "positive",
                         "paired_subject_bootstrap_ci95": [
                             percentile(samples[name], 0.025),
                             percentile(samples[name], 0.975)],
                         "valid_draws": len(samples[name])}
    return {"rows": len(keys), "subject_groups": len(subjects),
            "mixed_primary_family_subject_groups": mixed,
            "bootstrap_strata": {"|".join(name): len(groups)
                                 for name, groups in strata.items()},
            "informative_rows": sum(pairs[key][0]["known_contrast_accuracy"] is not None
                                    for key in keys),
            "metrics": metrics}


def run(args: argparse.Namespace) -> None:
    replay = Path(args.replay_directory).resolve()
    source = Path(args.source_root).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    provenance = replay_receipt(replay)
    pairs = pair_rows(replay)
    if len(pairs) != provenance["rows_per_model"]:
        raise ValueError("Grouped replay row count differs from provenance")
    meta, meta_receipt = metadata(source, provenance, pairs)
    analyses = {
        "all": analyze_scope(pairs, meta, role=None, draws=args.draws, seed=args.seed),
        "selection_event": analyze_scope(pairs, meta, role="selection_event",
                                         draws=args.draws, seed=args.seed + 1),
        "selection_ordinary": analyze_scope(pairs, meta, role="selection_ordinary",
                                            draws=args.draws, seed=args.seed + 2),
    }
    result = {
        "status": "complete", "stage": "paired_grouped_joint_development_comparison",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve()),
        "replay_status_sha256": sha256(replay / "status.json"),
        "replay_provenance_sha256": sha256(replay / "provenance.json"),
        "metadata": meta_receipt,
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "strata": "frozen role and first-row primary family; every mixed-family subject stays intact",
                      "draws": args.draws, "seed": args.seed},
        "analyses": analyses,
        "interpretation_limit": "Exploratory checkpoint-selection estimates, conditional on these trained model seeds and their fixed candidate pools. Confirmation remains sealed.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": len(pairs),
                      "subjects": analyses["all"]["subject_groups"]}, sort_keys=True),
          flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--replay-directory", required=True)
    result.add_argument("--source-root", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--draws", type=int, default=2000)
    result.add_argument("--seed", type=int, default=91427)
    args = result.parse_args()
    if args.draws < 1:
        result.error("Bootstrap draws must be positive")
    return args


if __name__ == "__main__":
    run(parser())
