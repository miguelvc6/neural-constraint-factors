#!/usr/bin/env python3
"""Calibrate a graph-only acceptance gate for an action-supervised selector.

Thresholds use ordinary primary-conflictWith selection rows only. The
held-out event rows are a fixed readout, not a source for threshold choice.
This is exploratory development after the seed-42 event was inspected.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROLES = {"selection_ordinary": 612, "selection_event": 7510}
BUDGETS = (0.05, 0.10)
GATE_FORM = "noisy_or_product"
ACTION_FORM = "max_product"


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


def read_rows(directory: Path, status: dict, name: str) -> dict[str, dict]:
    path = directory / name
    if sha256(path) != status[name + "_sha256"]:
        raise ValueError(f"Selection row receipt differs: {path}")
    items = [json.loads(line) for line in path.open()]
    result = {item["source_key"]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Repeated source key: {path}")
    return result


def measure(items: list[dict], threshold: float) -> dict:
    accepted = [row for row in items if row["gate_score"] >= threshold]
    return {
        "rows": len(items),
        "accepted_rows": len(accepted),
        "selected_safe_rows": sum(row["selected_safe"] for row in accepted),
        "selected_checkability_loss_rows": sum(
            row["selected_loss"] for row in accepted),
        "safe_supported_rows": sum(row["safe_exists"] for row in items),
        "safe_selected_on_supported": sum(
            row["selected_safe"] for row in accepted if row["safe_exists"]),
        "loss_on_unsupported": sum(
            row["selected_loss"] for row in accepted if not row["safe_exists"]),
    }


def choose_threshold(rows: list[dict], budget: float) -> tuple[float, dict]:
    allowed = math.floor(budget * len(rows))
    options = {0.0, math.nextafter(1.0, math.inf)}
    options.update(row["gate_score"] for row in rows)
    eligible = []
    for threshold in sorted(options):
        measured = measure(rows, threshold)
        if measured["selected_checkability_loss_rows"] <= allowed:
            eligible.append((measured["selected_safe_rows"],
                             -measured["selected_checkability_loss_rows"],
                             threshold, measured))
    if not eligible:
        raise ValueError("No feasible ordinary threshold")
    _, _, threshold, measured = max(eligible)
    return threshold, measured


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    graph_dir = Path(args.graph_directory).resolve()
    action_dir = Path(args.action_directory).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or any(not p.is_relative_to(repository) for p in
            (graph_dir, action_dir, output))):
        raise ValueError("Expected in-repository sources and a fresh output")
    dirs = {"graph_only": graph_dir, "graph_plus_action": action_dir}
    statuses = {name: read_json(path / "status.json")
                for name, path in dirs.items()}
    provenance = {name: read_json(path / "provenance.json")
                  for name, path in dirs.items()}
    for name, path in dirs.items():
        if (statuses[name].get("status") != "complete" or
                sha256(path / "provenance.json") !=
                statuses[name]["provenance.json_sha256"]):
            raise ValueError(f"{name} receipt differs")
    if (provenance["graph_only"]["selection_manifest_sha256"] !=
            provenance["graph_plus_action"]["selection_manifest_sha256"] or
            provenance["graph_only"]["selection_parquet_sha256"] !=
            provenance["graph_plus_action"]["selection_parquet_sha256"]):
        raise ValueError("Graph/action selection sources differ")
    population = {}
    for role, expected in ROLES.items():
        population[role] = {}
        role_keys = {}
        for arm in ("a1", "b0"):
            name = f"{role}_{arm}_rows.jsonl"
            graph = read_rows(graph_dir, statuses["graph_only"], name)
            action = read_rows(action_dir, statuses["graph_plus_action"], name)
            if len(graph) != expected or set(graph) != set(action):
                raise ValueError("Graph/action row population differs")
            role_keys[arm] = set(graph)
            items = []
            for key in sorted(graph):
                left, right = graph[key], action[key]
                for field in ("source_index", "safe_exists", "safe_candidates"):
                    if left[field] != right[field]:
                        raise ValueError(f"Graph/action label differs: {field}")
                score = left["graph_scores"][GATE_FORM]
                if not math.isfinite(score) or not 0 <= score <= 1.000001:
                    raise ValueError("Invalid graph gate score")
                selected_safe = bool(right["selected_safe"][ACTION_FORM])
                loss = bool(right["selected_checkability_loss"][ACTION_FORM])
                if selected_safe and (not left["safe_exists"] or loss):
                    raise ValueError("Safe action conflicts with graph label or loss")
                items.append({"gate_score": score,
                              "safe_exists": bool(left["safe_exists"]),
                              "selected_safe": selected_safe,
                              "selected_loss": loss})
            population[role][arm] = items
        if (role_keys["a1"] != role_keys["b0"] or
                [row["safe_exists"] for row in population[role]["a1"]] != [
                    row["safe_exists"] for row in population[role]["b0"]]):
            raise ValueError("A1/B0 selected graph labels differ")
    result = {}
    for arm in ("a1", "b0"):
        ordinary = population["selection_ordinary"][arm]
        event = population["selection_event"][arm]
        result[arm] = {
            "ungated": {role: measure(population[role][arm], 0.0)
                        for role in ROLES},
            "budgets": {},
        }
        for budget in BUDGETS:
            threshold, calibration = choose_threshold(ordinary, budget)
            result[arm]["budgets"][f"{budget:.2f}"] = {
                "ordinary_allowed_loss_rows": math.floor(budget * len(ordinary)),
                "threshold": threshold,
                "ordinary_calibration": calibration,
                "event_readout": measure(event, threshold),
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "complete", "stage": "exploratory_ordinary_calibrated_action_gate",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "input_status_sha256": {name: sha256(path / "status.json")
                                for name, path in dirs.items()},
        "selection_manifest_sha256":
            provenance["graph_only"]["selection_manifest_sha256"],
        "gate_model": "graph-only auxiliary head of each arm",
        "gate_score": GATE_FORM,
        "action_model": "graph-plus-repair-preservation auxiliary head of each arm",
        "action_score": ACTION_FORM,
        "abstention": "no action; zero selected safe repair and zero selected checkability loss",
        "threshold_selection": "maximize ordinary safe selections subject to ordinary checkability-loss count budget; ties use fewer losses then larger threshold",
        "budgets": list(BUDGETS),
        "results": result,
        "interpretation_limit": "Thresholds fit on ordinary validation rows with validation-selected warm starts after seed-42 event inspection. Event readout is exploratory; no sealed confirmation or pathway-causal claim.",
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "results": result},
                     sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--graph-directory", required=True)
    parser.add_argument("--action-directory", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
