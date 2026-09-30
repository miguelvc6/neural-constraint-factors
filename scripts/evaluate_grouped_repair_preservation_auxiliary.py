#!/usr/bin/env python3
"""Evaluate matched repair-preservation fine-tunes on fixed grouped pools.

Waits for the detached A1/B0 action-supervision queue, then scores the same
ordinary and held-out event rows as the graph-only auxiliary pilot. The
graph-only pilot is the matched comparison; no validation row selects a
checkpoint or changes the fixed training schedule.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SCORE_SOURCE_SHA256 = "f26c95b4296ba28f13d9a29f7b253eb0a34117c515dd6a542aaa9cff5f5e1378"
TRAIN_SOURCE_SHA256 = "6569560ce012f90833dfc19a8d95fd16f6b0667738f5be8d8bc176ccd380244a"
ROLES = {"selection_event": 7510, "selection_ordinary": 612}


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


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_source(name: str, path: Path, expected_sha256: str):
    if sha256(path) != expected_sha256:
        raise ValueError(f"Frozen {name} source differs")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def wait_for_training(directory: Path, *, timeout_seconds: int) -> dict:
    start = time.monotonic()
    while True:
        status_path = directory / "status.json"
        if status_path.exists():
            status = read_json(status_path)
            if status.get("status") == "complete":
                return status
            if status.get("status") == "failed":
                raise RuntimeError(f"Auxiliary training queue failed: {status.get('error')}")
        if time.monotonic() - start >= timeout_seconds:
            raise TimeoutError("Auxiliary training did not complete before wait deadline")
        live = subprocess.run(["tmux", "has-session", "-t",
                               "grouped-repair-preservation-aux-42"],
                              capture_output=True).returncode == 0
        if not live:
            raise RuntimeError("Auxiliary training queue has no live tmux session")
        print(json.dumps({"status": "waiting_for_auxiliary_training",
                          "elapsed_seconds": int(time.monotonic() - start)}),
              flush=True)
        time.sleep(60)


def checked_finetune(directory: Path, kind: str, initial_receipt: dict,
                     cache_provenance: dict, training_status: dict,
                     device, model):
    import torch

    arm_status_path = directory / "status.json"
    arm_status = read_json(arm_status_path)
    receipt = training_status["completed_arms"][kind]
    if (arm_status.get("status") != "complete" or
            sha256(arm_status_path) != receipt["status_sha256"] or
            sha256(directory / "config.json") != arm_status["config_sha256"] or
            sha256(directory / "training_curve.json") !=
            arm_status["training_curve_sha256"] or
            sha256(directory / "final.pt") != arm_status["final_checkpoint_sha256"]):
        raise ValueError(f"Completed {kind} fine-tune receipt differs")
    config = read_json(directory / "config.json")
    if (config.get("model") != kind or config.get("seed") != 42 or
            config.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
            config.get("cache_provenance") != cache_provenance or
            config.get("initial_head") != initial_receipt or
            config.get("epochs") != 2 or
            config.get("auxiliary_weight") != 0.5 or
            config.get("preservation_weight") != 0.5 or
            config.get("preservation_scope") !=
            "base-preserving primary-repair candidates on ordinary-subject train conflictWith rows"):
        raise ValueError(f"{kind} fine-tune training contract differs")
    checkpoint = torch.load(directory / "final.pt", map_location="cpu",
                            weights_only=False)
    if checkpoint.get("epoch") != 2 or checkpoint.get("config") != config:
        raise ValueError(f"{kind} final checkpoint/config differs")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, {"status_sha256": sha256(arm_status_path),
                   "config_sha256": sha256(directory / "config.json"),
                   "checkpoint_sha256": sha256(directory / "final.pt")}


def calibration(items: list[dict], *, form: str = "noisy_or_product") -> dict:
    probabilities = [min(max(item["graph_scores"][form], 1e-6), 1 - 1e-6)
                     for item in items]
    labels = [int(item["safe_exists"]) for item in items]
    return {
        "brier": sum((p - y) ** 2 for p, y in zip(probabilities, labels)) /
        len(items),
        "log_loss": -sum(y * math.log(p) + (1 - y) * math.log1p(-p)
                         for p, y in zip(probabilities, labels)) / len(items),
        "mean_predicted_safe_probability": sum(probabilities) / len(items),
        "observed_safe_fraction": sum(labels) / len(items),
    }


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import torch

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    training = Path(args.training_directory).resolve()
    baseline = Path(args.baseline_score_directory).resolve()
    event_source_path = Path(args.event_probe_source).resolve()
    score_source_path = Path(args.score_probe_source).resolve()
    output = Path(args.output_directory).resolve()
    if (output.exists() or any(not path.is_relative_to(repository) for path in
            (study, training, baseline, event_source_path, score_source_path, output))):
        raise ValueError("Inputs and fresh output must remain inside repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "waiting_for_auxiliary_training",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        training_status = wait_for_training(training,
                                            timeout_seconds=args.wait_timeout_seconds)
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        event_source = load_source("aux_eval_event_source", event_source_path,
                                   EVENT_SOURCE_SHA256)
        score_source = load_source("aux_eval_score_source", score_source_path,
                                   SCORE_SOURCE_SHA256)
        probe = event_source.load_probe(repository)
        seed = study / "seed42"
        cache = probe.Cache(train_directory=seed / "cache_train",
                            val_directory=seed / "cache_val")
        baseline_status = read_json(baseline / "status.json")
        baseline_provenance = read_json(baseline / "provenance.json")
        if (baseline_status.get("status") != "complete" or
                sha256(baseline / "provenance.json") !=
                baseline_status["provenance.json_sha256"] or
                baseline_provenance.get("cache_provenance") != cache.provenance):
            raise ValueError("Completed baseline score-form receipt differs")
        baseline_rows = {}
        for role in ROLES:
            baseline_rows[role] = {}
            for kind in ("a1", "b0"):
                name = f"{role}_{kind}_rows.jsonl"
                path = baseline / name
                if sha256(path) != baseline_status[name + "_sha256"]:
                    raise ValueError(f"Baseline row receipt differs: {name}")
                items = [json.loads(line) for line in path.open()]
                baseline_rows[role][kind] = {item["source_key"]: item
                                             for item in items}
                if len(baseline_rows[role][kind]) != len(items):
                    raise ValueError("Repeated baseline source key")
        manifest_path = seed / "cache_val" / "val" / "manifest.json"
        manifest = read_json(manifest_path)
        parquet = repository / manifest["samples"]["a1"]["source_parquet"]
        if sha256(parquet) != manifest["samples"]["a1"]["parquet_sha256"]:
            raise ValueError("Grouped selection Parquet differs")
        table = pq.read_table(parquet, columns=["source_key", "source_index",
                                                "constraint_type", "grouped_partition_role"])
        source = table.to_pydict()
        device = torch.device("cpu")
        heads, head_receipts = {}, {}
        for kind in ("a1", "b0"):
            model, stats, initial_receipt = event_source.load_head(
                probe, seed / ("head_" + kind), kind, cache, device)
            model, fine_receipt = checked_finetune(
                training / kind, kind, initial_receipt, cache.provenance,
                training_status, device, model)
            heads[kind] = (model, stats)
            head_receipts[kind] = {"initial": initial_receipt,
                                   "fine_tuned": fine_receipt}
        records = {role: {kind: [] for kind in ("a1", "b0")}
                   for role in ROLES}
        seen = set()
        write_json(output / "status.json", {
            "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
            "training_status_sha256": sha256(training / "status.json")})
        with torch.no_grad():
            for number, row in enumerate(cache.rows("val"), 1):
                identity = row["identity"]
                index = int(identity["split_row_index"])
                if not 0 <= index < table.num_rows or index in seen:
                    raise ValueError("Invalid or repeated grouped selection row")
                seen.add(index)
                for field in ("source_key", "source_index", "constraint_type"):
                    if identity[field] != source[field][index]:
                        raise ValueError(f"Cache/source identity differs: {index}/{field}")
                role = source["grouped_partition_role"][index]
                if role not in ROLES or identity["constraint_type"] != "conflictWith":
                    continue
                for kind, (model, stats) in heads.items():
                    features, families, _ = probe.prepare_row(
                        row, kind, stats, device)
                    probabilities = probe.probabilities_checked(
                        model(features, families), stats["weights"].to(device),
                        families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                    record = score_source.score_row(row, probabilities, event_source)
                    previous = baseline_rows[role][kind][record["source_key"]]
                    for field in ("source_index", "safe_exists", "safe_candidates"):
                        if record[field] != previous[field]:
                            raise ValueError(f"Fine-tune/baseline labels differ: {field}")
                    records[role][kind].append(record)
                if number % 4000 == 0:
                    print(json.dumps({"checked_selection_rows": number}), flush=True)
        if len(seen) != table.num_rows:
            raise ValueError("Incomplete validation cache coverage")
        summaries = {}
        for role, count in ROLES.items():
            summaries[role] = {}
            for kind, items in records[role].items():
                if len(items) != count or set(item["source_key"] for item in items) != set(baseline_rows[role][kind]):
                    raise ValueError("Fine-tune/baseline selected population differs")
                summary = score_source.summarize(items, event_source)
                summary["noisy_or_product"].update(calibration(items))
                summaries[role][kind] = {
                    "baseline": {**score_source.summarize(
                        list(baseline_rows[role][kind].values()), event_source)},
                    "fine_tuned": summary,
                }
                summaries[role][kind]["baseline"]["noisy_or_product"].update(
                    calibration(list(baseline_rows[role][kind].values())))
                path = output / f"{role}_{kind}_rows.jsonl"
                with path.open("w") as stream:
                    for item in items:
                        stream.write(json.dumps(item, sort_keys=True,
                                                allow_nan=False) + "\n")
        write_json(output / "summary.json", summaries)
        write_json(output / "provenance.json", {
            "stage": "exploratory_matched_train_only_repair_preservation_auxiliary_evaluation",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
            "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "event_source_sha256": EVENT_SOURCE_SHA256,
            "score_source_sha256": SCORE_SOURCE_SHA256,
            "training_status_sha256": sha256(training / "status.json"),
            "baseline_status_sha256": sha256(baseline / "status.json"),
            "cache_provenance": cache.provenance,
            "selection_manifest_sha256": sha256(manifest_path),
            "selection_parquet_sha256": sha256(parquet),
            "heads": head_receipts,
            "interpretation_limit": "Post-result seed-42 development pilot against graph-only auxiliary; original head checkpoints were validation-selected, the action-preservation objective used only ordinary training labels and fixed final epochs. Event is unseen in training, but the pilot was designed after inspecting event outcomes. No new frozen-gate or causal factor-pathway claim.",
        })
        names = ["summary.json", "provenance.json"] + [
            f"{role}_{kind}_rows.jsonl" for role in ROLES for kind in ("a1", "b0")]
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in names},
        })
        print(json.dumps({"status": "complete", "summary": summaries},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--training-directory", required=True)
    parser.add_argument("--baseline-score-directory", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--score-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--wait-timeout-seconds", type=int, default=86400)
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
