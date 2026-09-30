#!/usr/bin/env python3
"""Evaluate fixed seed-43/44 graph-only and action-supervised heads."""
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


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
TRAIN_SOURCE_SHA256 = "bf2978f8b47867540ef921860bc9aeffc62019772ac540074fa269c61acb7f07"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SCORE_SOURCE_SHA256 = "f26c95b4296ba28f13d9a29f7b253eb0a34117c515dd6a542aaa9cff5f5e1378"
SEEDS = (43, 44)
VARIANTS = ("graph_only", "graph_plus_action")
ARMS = ("a1", "b0")
ROLES = {"selection_event": 7510, "selection_ordinary": 612}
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
    began = time.monotonic()
    while True:
        path = directory / "status.json"
        if path.exists():
            status = read_json(path)
            if status.get("status") == "complete":
                return status
            if status.get("status") == "failed":
                raise RuntimeError(f"Replication training failed: {status.get('error')}")
        if time.monotonic() - began >= timeout_seconds:
            raise TimeoutError("Replication training wait deadline")
        if subprocess.run(["tmux", "has-session", "-t",
                           "grouped-action-aux-replication"],
                          capture_output=True).returncode:
            raise RuntimeError("Replication training queue is not live")
        print(json.dumps({"status": "waiting_for_replication_training",
                          "elapsed_seconds": int(time.monotonic() - began)}),
              flush=True)
        time.sleep(60)


def checked_head(probe, event_source, cache, training: Path,
                 queue: dict, seed_root: Path, seed: int,
                 arm: str, variant: str, device):
    import torch

    model, statistics, initial = event_source.load_head(
        probe, seed_root / f"head_{arm}", arm, cache, device)
    directory = training / f"seed{seed}" / variant / arm
    key = f"seed{seed}:{variant}:{arm}"
    queue_receipt = queue["completed_jobs"][key]
    status_path = directory / "status.json"
    status = read_json(status_path)
    config_path = directory / "config.json"
    config = read_json(config_path)
    checkpoint_path = directory / "final.pt"
    support_path = (seed_root.parents[1] /
                    f"grouped_conditional_repair_support_seed{seed}_v1.json")
    if (status.get("status") != "complete" or
            sha256(status_path) != queue_receipt["status_sha256"] or
            sha256(config_path) != status["config_sha256"] or
            sha256(directory / "training_curve.json") !=
            status["training_curve_sha256"] or
            sha256(checkpoint_path) != status["final_checkpoint_sha256"] or
            sha256(checkpoint_path) != queue_receipt["final_checkpoint_sha256"] or
            config.get("source_commit") != SOURCE_COMMIT or
            config.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
            config.get("seed") != seed or config.get("model") != arm or
            config.get("variant") != variant or
            config.get("cache_provenance") != cache.provenance or
            config.get("initial_head") != initial or
            config.get("support_audit_sha256") !=
            queue["support_audits"][str(seed)]["sha256"] or
            sha256(support_path) != config["support_audit_sha256"] or
            config.get("epochs") != 2 or
            config.get("auxiliary_weight") != 0.5 or
            config.get("preservation_weight") !=
            (0.5 if variant == "graph_plus_action" else 0.0)):
        raise ValueError(f"Replicated head receipt differs: {key}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=False)
    if checkpoint.get("epoch") != 2 or checkpoint.get("config") != config:
        raise ValueError(f"Final checkpoint/config differs: {key}")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    receipt = {"initial": initial,
               "status_sha256": sha256(status_path),
               "config_sha256": sha256(config_path),
               "checkpoint_sha256": sha256(checkpoint_path)}
    return model, statistics, receipt


def enrich(row: dict, probabilities, score_source, event_source) -> dict:
    scored = score_source.score_row(row, probabilities, event_source)
    labels = event_source.evaluate_row(row, probabilities)
    for field in ("source_key", "source_index", "safe_exists", "safe_candidates"):
        if scored[field] != labels[field]:
            raise ValueError("Score/validator label mismatch")
    scored["candidate_safe_labels"] = labels["candidate_safe_labels"]
    scored["candidate_harmful_repair_labels"] = labels[
        "candidate_harmful_repair_labels"]
    scored["harmful_repair_candidates"] = labels["harmful_repair_candidates"]
    scored["safe_vs_harmful_repair_pair_accuracy"] = {}
    scored["selected_harmful_repair"] = {}
    for form, score_field in FORMS.items():
        scores = scored[score_field]
        safe = [value for value, flag in zip(
            scores, labels["candidate_safe_labels"]) if flag]
        harmful = [value for value, flag in zip(
            scores, labels["candidate_harmful_repair_labels"]) if flag]
        scored["safe_vs_harmful_repair_pair_accuracy"][form] = (
            event_source.pair_accuracy(safe, harmful))
        selected = max(range(len(scores)), key=lambda i: scores[i])
        if bool(labels["candidate_safe_labels"][selected]) != scored[
                "selected_safe"][form]:
            raise ValueError("Candidate selector tie behavior differs")
        scored["selected_harmful_repair"][form] = bool(
            labels["candidate_harmful_repair_labels"][selected])
    return scored


def calibration(items: list[dict]) -> dict:
    probability = [min(max(row["graph_scores"]["noisy_or_product"], 1e-6),
                       1 - 1e-6) for row in items]
    labels = [int(row["safe_exists"]) for row in items]
    return {
        "brier": sum((p - y) ** 2 for p, y in zip(probability, labels)) /
        len(items),
        "log_loss": -sum(y * math.log(p) + (1-y) * math.log1p(-p)
                         for p, y in zip(probability, labels)) / len(items),
        "mean_predicted_safe_probability": sum(probability) / len(items),
        "observed_safe_fraction": sum(labels) / len(items),
    }


def summarize(items: list[dict], score_source, event_source) -> dict:
    result = score_source.summarize(items, event_source)
    result["noisy_or_product"].update(calibration(items))
    mixed = [row for row in items if row["safe_candidates"] and
             row["harmful_repair_candidates"]]
    result["mixed_safe_harmful_repair_rows"] = len(mixed)
    for form in FORMS:
        values = [row["safe_vs_harmful_repair_pair_accuracy"][form]
                  for row in mixed]
        if any(value is None for value in values):
            raise ValueError("Mixed repair row lacks pair accuracy")
        result[form].update({
            "mean_safe_vs_harmful_repair_pair_accuracy":
                sum(values) / len(values) if values else None,
            "mixed_selected_safe": sum(row["selected_safe"][form]
                                       for row in mixed),
            "mixed_selected_harmful_repair": sum(
                row["selected_harmful_repair"][form] for row in mixed),
            "checkability_loss_on_supported": sum(
                row["selected_checkability_loss"][form] for row in items
                if row["safe_exists"]),
            "checkability_loss_on_unsupported": sum(
                row["selected_checkability_loss"][form] for row in items
                if not row["safe_exists"]),
        })
    return result


def paired_mixed(rows: dict, subjects: dict[str, str], *, seed: int,
                 draws: int) -> dict:
    import numpy as np

    reference = rows["selection_event", "a1", "graph_plus_action"]
    keys = sorted(row["source_key"] for row in reference
                  if row["safe_candidates"] and row["harmful_repair_candidates"])
    by_condition = {(arm, variant): {row["source_key"]: row for row in
                    rows["selection_event", arm, variant]}
                    for arm in ARMS for variant in VARIANTS}
    for mapping in by_condition.values():
        if sorted(key for key, row in mapping.items() if row["safe_candidates"]
                  and row["harmful_repair_candidates"]) != keys:
            raise ValueError("Mixed event population differs between heads")
    groups = sorted({subjects[key] for key in keys})
    index = {subject: i for i, subject in enumerate(groups)}
    group_index = np.asarray([index[subjects[key]] for key in keys], dtype=np.int32)
    rng = np.random.default_rng(91432 + seed)
    result = {"rows": len(keys), "canonical_subject_groups": len(groups),
              "bootstrap_draws": draws, "forms": {}}
    for form in FORMS:
        arrays = {(arm, variant): np.asarray([
            by_condition[arm, variant][key][
                "safe_vs_harmful_repair_pair_accuracy"][form]
            for key in keys], dtype=np.float64)
            for arm in ARMS for variant in VARIANTS}
        if any(np.isnan(item).any() for item in arrays.values()):
            raise ValueError("Missing informative mixed repair pair")
        observed = {f"{arm}_{variant}": float(item.mean()) if len(item) else None
                    for (arm, variant), item in arrays.items()}
        contrast = (observed["a1_graph_plus_action"] -
                    observed["b0_graph_plus_action"]) if keys else None
        values = []
        if keys:
            for _ in range(draws):
                picked = rng.integers(0, len(groups), size=len(groups))
                weights = np.bincount(picked, minlength=len(groups))[group_index]
                left = np.average(arrays["a1", "graph_plus_action"],
                                  weights=weights)
                right = np.average(arrays["b0", "graph_plus_action"],
                                   weights=weights)
                values.append(float(left - right))
        result["forms"][form] = {
            "mean_pair_accuracy": observed,
            "a1_minus_b0_graph_plus_action": contrast,
            "paired_subject_bootstrap_ci95": [
                float(np.quantile(values, q)) for q in (0.025, 0.975)]
            if values else None,
        }
    return result


def evaluate_seed(args, seed: int, queue: dict, event_source,
                  score_source, repository: Path, study: Path,
                  training: Path, output: Path) -> dict:
    import pyarrow.parquet as pq
    import torch

    seed_root = study / f"seed{seed}"
    probe = event_source.load_probe(repository)
    cache = probe.Cache(
        train_directory=seed_root / "cache_train",
        val_directory=seed_root / "cache_val")
    device = torch.device("cpu")
    heads, receipts = {}, {}
    for arm in ARMS:
        for variant in VARIANTS:
            model, stats, receipt = checked_head(
                probe, event_source, cache, training, queue, seed_root,
                seed, arm, variant, device)
            heads[arm, variant] = (model, stats)
            receipts[f"{arm}_{variant}"] = receipt
    manifest_path = seed_root / "cache_val/val/manifest.json"
    manifest = read_json(manifest_path)
    samples = manifest["samples"]
    for field in ("source_parquet", "parquet_sha256", "sample_rows"):
        if samples["a1"][field] != samples["b0"][field]:
            raise ValueError("A1/B0 source selection differs")
    parquet = repository / samples["a1"]["source_parquet"]
    if sha256(parquet) != samples["a1"]["parquet_sha256"]:
        raise ValueError("Grouped selection Parquet differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "subject", "constraint_type",
                                            "grouped_partition_role"])
    source = table.to_pydict()
    if table.num_rows != samples["a1"]["sample_rows"]:
        raise ValueError("Selection source population differs")
    subjects = {}
    records = {(role, arm, variant): []
               for role in ROLES for arm in ARMS for variant in VARIANTS}
    seen = set()
    with torch.no_grad():
        for number, row in enumerate(cache.rows("val"), 1):
            identity = row["identity"]
            index = int(identity["split_row_index"])
            if not 0 <= index < table.num_rows or index in seen:
                raise ValueError("Invalid or repeated selection row")
            seen.add(index)
            for field in ("source_key", "source_index", "constraint_type"):
                if identity[field] != source[field][index]:
                    raise ValueError(f"Cache/source identity differs: {index}/{field}")
            role = source["grouped_partition_role"][index]
            if role not in ROLES or identity["constraint_type"] != "conflictWith":
                continue
            subjects[str(identity["source_key"])] = str(source["subject"][index])
            row_results = {}
            for arm in ARMS:
                for variant in VARIANTS:
                    model, stats = heads[arm, variant]
                    features, families, _ = probe.prepare_row(
                        row, arm, stats, device)
                    probabilities = probe.probabilities_checked(
                        model(features, families), stats["weights"].to(device),
                        families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                    scored = enrich(row, probabilities, score_source, event_source)
                    row_results[arm, variant] = scored
                    records[role, arm, variant].append(scored)
            reference = row_results["a1", "graph_only"]
            for result in row_results.values():
                for field in ("source_key", "source_index", "safe_exists",
                              "safe_candidates", "harmful_repair_candidates",
                              "candidate_safe_labels",
                              "candidate_harmful_repair_labels"):
                    if result[field] != reference[field]:
                        raise ValueError(f"A1/B0/variant label differs: {field}")
            if number % 4000 == 0:
                print(json.dumps({"seed": seed,
                                  "checked_selection_rows": number}), flush=True)
    if len(seen) != table.num_rows:
        raise ValueError("Incomplete selection-cache replay")
    summaries = {}
    directory = output / f"seed{seed}"
    directory.mkdir(parents=True)
    row_names = []
    for role, count in ROLES.items():
        summaries[role] = {}
        for arm in ARMS:
            summaries[role][arm] = {}
            for variant in VARIANTS:
                items = records[role, arm, variant]
                if len(items) != count or len({row["source_key"] for row in items}) != count:
                    raise ValueError(f"Incomplete {role}/{arm}/{variant} readout")
                summaries[role][arm][variant] = summarize(
                    items, score_source, event_source)
                name = f"{role}_{arm}_{variant}_rows.jsonl"
                with (directory / name).open("w") as stream:
                    for item in items:
                        stream.write(json.dumps(item, sort_keys=True,
                                                allow_nan=False) + "\n")
                row_names.append(name)
    paired = paired_mixed(records, subjects, seed=seed, draws=args.draws)
    write_json(directory / "summary.json", summaries)
    write_json(directory / "paired_mixed.json", paired)
    write_json(directory / "provenance.json", {
        "stage": "exploratory_grouped_action_supervision_model_seed_replication",
        "seed": seed, "source_commit": SOURCE_COMMIT,
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "event_source_sha256": EVENT_SOURCE_SHA256,
        "score_source_sha256": SCORE_SOURCE_SHA256,
        "training_status_sha256": sha256(training / "status.json"),
        "cache_provenance": cache.provenance,
        "selection_manifest_sha256": sha256(manifest_path),
        "selection_parquet_sha256": sha256(parquet),
        "heads": receipts,
        "interpretation_limit": "Model-seed replication on the same inspected grouped development population; product mixed-repair contrast fixed after seeing seed 42. Not independent confirmation or factor-pathway attribution.",
    })
    names = ["summary.json", "paired_mixed.json", "provenance.json", *row_names]
    write_json(directory / "status.json", {
        "status": "complete", "seed": seed,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **{name + "_sha256": sha256(directory / name) for name in names},
    })
    return {"status_sha256": sha256(directory / "status.json"),
            "summary_sha256": sha256(directory / "summary.json"),
            "paired_mixed_sha256": sha256(directory / "paired_mixed.json"),
            "mixed_event_rows": paired["rows"],
            "primary_product_pair_delta_a1_minus_b0":
                paired["forms"]["max_product"]["a1_minus_b0_graph_plus_action"]}


def run(args: argparse.Namespace) -> None:
    import torch

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    training = Path(args.training_directory).resolve()
    event_source_path = Path(args.event_probe_source).resolve()
    score_source_path = Path(args.score_probe_source).resolve()
    output = Path(args.output_directory).resolve()
    if (args.draws <= 0 or output.exists() or
            any(not path.is_relative_to(repository) for path in
                (study, training, event_source_path, score_source_path, output))):
        raise ValueError("Expected positive draws and fresh in-repository output")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    queue = read_json(training / "status.json")
    if (commit != SOURCE_COMMIT or queue.get("source_commit") != commit or
            queue.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
            queue.get("event_source_sha256") != EVENT_SOURCE_SHA256 or
            sha256(event_source_path) != EVENT_SOURCE_SHA256 or
            sha256(score_source_path) != SCORE_SOURCE_SHA256):
        raise ValueError("Frozen source or training queue differs")
    if args.preflight_only:
        print(json.dumps({"status": "ready_to_wait", "training_status":
                          queue.get("status"), "source_commit": commit,
                          "event_source_sha256": EVENT_SOURCE_SHA256,
                          "score_source_sha256": SCORE_SOURCE_SHA256},
                         sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "waiting_for_training",
        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        queue = wait_for_training(training, timeout_seconds=args.wait_timeout_seconds)
        if (commit != SOURCE_COMMIT or queue.get("source_commit") != commit or
                queue.get("training_source_sha256") != TRAIN_SOURCE_SHA256 or
                set(queue.get("completed_jobs", {})) != {
                    f"seed{seed}:{variant}:{arm}" for seed in SEEDS
                    for variant in VARIANTS for arm in ARMS}):
            raise ValueError("Completed training queue differs from replication protocol")
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        event_source = load_source("replication_event_source", event_source_path,
                                   EVENT_SOURCE_SHA256)
        score_source = load_source("replication_score_source", score_source_path,
                                   SCORE_SOURCE_SHA256)
        completed = {}
        write_json(output / "status.json", {
            "status": "running", "training_status_sha256":
            sha256(training / "status.json"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "completed_seeds": completed})
        for seed in SEEDS:
            completed[str(seed)] = evaluate_seed(
                args, seed, queue, event_source, score_source,
                repository, study, training, output)
            write_json(output / "status.json", {
                "status": "running", "training_status_sha256":
                sha256(training / "status.json"),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "completed_seeds": completed})
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "training_status_sha256": sha256(training / "status.json"),
            "completed_seeds": completed,
        })
        print(json.dumps({"status": "complete", "completed_seeds": completed},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--training-directory", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--score-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--wait-timeout-seconds", type=int, default=1209600)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
