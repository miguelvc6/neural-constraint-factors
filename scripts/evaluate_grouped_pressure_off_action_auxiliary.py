#!/usr/bin/env python3
"""Pair full and pressure-off A1 action-supervision readouts by subject."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SCORE_SOURCE_SHA256 = "f26c95b4296ba28f13d9a29f7b253eb0a34117c515dd6a542aaa9cff5f5e1378"
ON_EVALUATOR_SHA256 = "319e61d976eadf8d177f707215c2a243bd5d6c164f579753955f8ffc9f2200c6"
OFF_TRAINER_SHA256 = "ee34516cb168343143d5b031c1dad3551ac22913d6d74572bd3a350f7d94fc55"
RUNTIME = Path(".runtime/factor-consequence-20260928")
SEEDS = {"a30": (42,), "h100": (43, 44)}
VARIANTS = ("graph_only", "graph_plus_action")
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
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_source(name: str, path: Path, expected_sha256: str):
    if sha256(path) != expected_sha256:
        raise ValueError(f"Frozen source differs: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def wait_for_inputs(repository: Path, host: str, timeout: int) -> tuple[dict, dict]:
    began = time.monotonic()
    while True:
        off = read_json(repository / RUNTIME /
                        "grouped_pressure_off_action_aux_v1" /
                        f"queue_{host}_status.json")
        on = (read_json(repository / RUNTIME /
                        "grouped_action_aux_replication_v1_eval_v1/status.json")
              if host == "h100" else {"status": "complete"})
        if off.get("status") == "failed" or on.get("status") == "failed":
            raise RuntimeError("Full or pressure-off action input failed")
        if off.get("status") == "complete" and on.get("status") == "complete":
            return off, on
        if time.monotonic() - began >= timeout:
            raise TimeoutError("Action pathway evaluation prerequisite deadline")
        if (off.get("status") != "complete" and not session_alive(
                f"grouped-pressure-off-action-{host}")):
            raise RuntimeError("Pressure-off action queue is not live")
        if (host == "h100" and on.get("status") != "complete" and
                not session_alive("grouped-action-aux-replication-eval")):
            raise RuntimeError("Full-pathway action evaluator is not live")
        print(json.dumps({"status": "waiting_for_action_pathway_inputs",
                          "host": host, "pressure_off": off.get("status"),
                          "full_evaluation": on.get("status")}), flush=True)
        time.sleep(60)


def checked_on_rows(repository: Path, host: str, seed: int,
                    support: dict) -> tuple[dict, dict]:
    rows, receipts = {}, {}
    for variant in VARIANTS:
        if host == "a30":
            name = ("grouped_safe_existence_aux_seed42_v1_eval_v1" if
                    variant == "graph_only" else
                    "grouped_repair_preservation_aux_seed42_v1_eval_v1")
            root = repository / RUNTIME / name
            file_name = lambda role: f"{role}_a1_rows.jsonl"
        else:
            root = (repository / RUNTIME /
                    "grouped_action_aux_replication_v1_eval_v1" /
                    f"seed{seed}")
            file_name = lambda role, variant=variant: f"{role}_a1_{variant}_rows.jsonl"
        status = read_json(root / "status.json")
        provenance = read_json(root / "provenance.json")
        if (status.get("status") != "complete" or
                sha256(root / "provenance.json") !=
                status["provenance.json_sha256"] or
                provenance.get("source_commit") != SOURCE_COMMIT or
                provenance.get("score_source_sha256") != SCORE_SOURCE_SHA256 or
                provenance.get("event_source_sha256") != EVENT_SOURCE_SHA256 or
                provenance.get("cache_provenance") !=
                support["cache_provenance"]):
            raise ValueError(f"Full A1 score provenance differs: {seed}/{variant}")
        receipts[variant] = {"status_sha256": sha256(root / "status.json"),
                             "provenance_sha256": sha256(root / "provenance.json")}
        for role, expected in ROLES.items():
            name = file_name(role)
            path = root / name
            if sha256(path) != status[name + "_sha256"]:
                raise ValueError(f"Full A1 row receipt differs: {name}")
            items = [json.loads(line) for line in path.open()]
            if len(items) != expected:
                raise ValueError(f"Full A1 row count differs: {role}")
            mapping = {str(item["source_key"]): item for item in items}
            if len(mapping) != expected:
                raise ValueError("Duplicate full A1 source key")
            rows[role, variant] = mapping
            receipts[variant][name + "_sha256"] = sha256(path)
    return rows, receipts


def attach_labels(scored: dict, labels: dict, row: dict,
                  event_source) -> dict:
    scored = dict(scored)
    for field in ("source_key", "source_index", "safe_exists", "safe_candidates"):
        if scored[field] != labels[field]:
            raise ValueError(f"Full/pressure-off candidate label differs: {field}")
    safe = labels["candidate_safe_labels"]
    harmful = labels["candidate_harmful_repair_labels"]
    scored["candidate_safe_labels"] = safe
    scored["candidate_harmful_repair_labels"] = harmful
    scored["harmful_repair_candidates"] = labels["harmful_repair_candidates"]
    scored["safe_vs_harmful_repair_pair_accuracy"] = {}
    scored["selected_harmful_repair"] = {}
    known = row["pre_outcome"] != 2
    for form, score_field in FORMS.items():
        scores = scored[score_field]
        if len(scores) != len(safe):
            raise ValueError("Full/pressure-off candidate pool size differs")
        selected = max(range(len(scores)), key=lambda i: scores[i])
        loss = bool(((row["candidate_outcome"][selected] == 2) & known).any())
        if (scored["selected_safe"][form] != safe[selected] or
                scored["selected_checkability_loss"][form] != loss):
            raise ValueError("Full A1 chosen candidate labels differ")
        scored["selected_harmful_repair"][form] = harmful[selected]
        scored["safe_vs_harmful_repair_pair_accuracy"][form] = (
            event_source.pair_accuracy(
                [value for value, flag in zip(scores, safe) if flag],
                [value for value, flag in zip(scores, harmful) if flag]))
    return scored


def checked_off_heads(repository: Path, seed: int, queue: dict,
                      event_source, probe, cache, device) -> tuple[dict, dict]:
    import torch

    root = repository / RUNTIME / "grouped_pressure_off_consequence_v1" / f"seed{seed}"
    initial_model, statistics, initial = event_source.load_head(
        probe, root / "head_a1", "a1", cache, device)
    heads, receipts = {}, {}
    for variant in VARIANTS:
        key = f"seed{seed}:{variant}:a1_off"
        directory = (repository / RUNTIME / "grouped_pressure_off_action_aux_v1" /
                     f"seed{seed}" / variant / "a1_off")
        status_path = directory / "status.json"
        status = read_json(status_path)
        config_path = directory / "config.json"
        config = read_json(config_path)
        checkpoint_path = directory / "final.pt"
        if (status.get("status") != "complete" or
                sha256(status_path) != queue["completed_jobs"][key]["status_sha256"] or
                sha256(config_path) != status["config_sha256"] or
                sha256(checkpoint_path) != status["final_checkpoint_sha256"] or
                config.get("cache_provenance") != cache.provenance or
                config.get("initial_head") != initial or
                config.get("seed") != seed or config.get("model") != "a1" or
                config.get("pressure_mode") != "off" or
                config.get("variant") != variant or
                config.get("training_source_sha256") != OFF_TRAINER_SHA256):
            raise ValueError(f"Pressure-off A1 action head differs: {key}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu",
                                weights_only=False)
        if checkpoint.get("config") != config or checkpoint.get("epoch") != 2:
            raise ValueError("Pressure-off final checkpoint differs")
        model = event_source.load_head(
            probe, root / "head_a1", "a1", cache, device)[0]
        model.load_state_dict(checkpoint["model"])
        model.eval()
        heads[variant] = model
        receipts[variant] = {"status_sha256": sha256(status_path),
                             "config_sha256": sha256(config_path),
                             "checkpoint_sha256": sha256(checkpoint_path)}
    del initial_model
    return heads, statistics, receipts


def paired_contrast(records: dict, subjects: dict[str, str],
                    event_source, *, seed: int, draws: int) -> dict:
    import numpy as np

    reference = records["selection_event", "on", "graph_plus_action"]
    keys = sorted(row["source_key"] for row in reference
                  if row["safe_candidates"] and row["harmful_repair_candidates"])
    by_condition = {(mode, variant): {row["source_key"]: row for row in
                    records["selection_event", mode, variant]}
                    for mode in ("on", "off") for variant in VARIANTS}
    for mapping in by_condition.values():
        if sorted(key for key, row in mapping.items() if row["safe_candidates"]
                  and row["harmful_repair_candidates"]) != keys:
            raise ValueError("Mixed-repair cohort differs across pathway arms")
    if not keys:
        raise ValueError("No informative mixed-repair rows in the frozen seed pool")
    groups = sorted({subjects[key] for key in keys})
    group_index = {value: i for i, value in enumerate(groups)}
    row_group = np.asarray([group_index[subjects[key]] for key in keys],
                           dtype=np.int32)
    result = {"mixed_event_rows": len(keys),
              "canonical_subject_groups": len(groups),
              "bootstrap_unit": "canonical grouped subject",
              "bootstrap_draws": draws, "bootstrap_seed": 51931 + seed,
              "forms": {}}
    for form in FORMS:
        values = {(mode, variant): np.asarray([
            by_condition[mode, variant][key][
                "safe_vs_harmful_repair_pair_accuracy"][form]
            for key in keys], dtype=np.float64)
            for mode in ("on", "off") for variant in VARIANTS}
        if any(np.isnan(item).any() for item in values.values()):
            raise ValueError("Mixed-repair pair accuracy is missing")
        on_gain = values["on", "graph_plus_action"] - values["on", "graph_only"]
        off_gain = values["off", "graph_plus_action"] - values["off", "graph_only"]
        direct = (values["on", "graph_plus_action"] -
                  values["off", "graph_plus_action"])
        difference_in_differences = on_gain - off_gain
        rng = np.random.default_rng(51931 + seed)
        sampled = {"difference_in_differences": [],
                   "direct_on_minus_off_action": []}
        for _ in range(draws):
            chosen = rng.integers(0, len(groups), size=len(groups))
            weights = np.bincount(chosen, minlength=len(groups))[row_group]
            sampled["difference_in_differences"].append(float(
                np.average(difference_in_differences, weights=weights)))
            sampled["direct_on_minus_off_action"].append(float(
                np.average(direct, weights=weights)))
        result["forms"][form] = {
            "mean_pair_accuracy": {f"{mode}_{variant}": float(item.mean())
                                   for (mode, variant), item in values.items()},
            "on_action_gain": float(on_gain.mean()),
            "off_action_gain": float(off_gain.mean()),
            "difference_in_differences": float(difference_in_differences.mean()),
            "direct_on_minus_off_action": float(direct.mean()),
            "paired_subject_ci95": {name: [float(np.quantile(draws_list, q))
                                           for q in (0.025, 0.975)]
                                    for name, draws_list in sampled.items()},
        }
    return result


def evaluate_seed(args, seed: int, queue: dict, repository: Path,
                  output: Path, event_source, score_source, on_eval,
                  off_trainer) -> dict:
    import pyarrow.parquet as pq
    import torch

    on_seed = repository / RUNTIME / "grouped_full_consequence_v1" / f"seed{seed}"
    off_seed = repository / RUNTIME / "grouped_pressure_off_consequence_v1" / f"seed{seed}"
    support_path = repository / RUNTIME / f"grouped_conditional_repair_support_seed{seed}_v1.json"
    support = read_json(support_path)
    probe = event_source.load_probe(repository)
    cache = probe.Cache(train_directory=off_seed / "cache",
                        val_directory=off_seed / "cache")
    derived = off_trainer.verify_derived_cache(
        repository, seed, cache, support, on_seed, off_seed)
    on_rows, on_receipts = checked_on_rows(repository, args.host, seed, support)
    device = torch.device("cpu")
    heads, statistics, off_receipts = checked_off_heads(
        repository, seed, queue, event_source, probe, cache, device)
    manifest_path = off_seed / "cache/val/manifest.json"
    manifest = read_json(manifest_path)
    sample = manifest["samples"]["a1"]
    parquet = repository / sample["source_parquet"]
    if (sha256(parquet) != sample["parquet_sha256"] or
            manifest["derived_from_split_manifest_sha256"] !=
            support["val_manifest_sha256"]):
        raise ValueError("Fixed selection source differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "subject", "constraint_type",
                                            "grouped_partition_role"])
    source = table.to_pydict()
    if table.num_rows != sample["sample_rows"]:
        raise ValueError("Selection source row total differs")
    records = {(role, mode, variant): [] for role in ROLES
               for mode in ("on", "off") for variant in VARIANTS}
    subjects = {}
    seen = set()
    with torch.no_grad():
        for number, row in enumerate(cache.rows("val"), 1):
            identity = row["identity"]
            index = int(identity["split_row_index"])
            if index in seen or not 0 <= index < table.num_rows:
                raise ValueError("Duplicate or invalid pressure-off selection row")
            seen.add(index)
            for field in ("source_key", "source_index", "constraint_type"):
                if identity[field] != source[field][index]:
                    raise ValueError("Pressure-off selection identity differs")
            role = source["grouped_partition_role"][index]
            if role not in ROLES or identity["constraint_type"] != "conflictWith":
                continue
            key = str(identity["source_key"])
            subjects[key] = str(source["subject"][index])
            reference = None
            for variant in VARIANTS:
                model = heads[variant]
                features, families, _ = probe.prepare_row(
                    row, "a1", statistics, device)
                probability = probe.probabilities_checked(
                    model(features, families), statistics["weights"],
                    families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                off = on_eval.enrich(row, probability, score_source,
                                     event_source)
                on = attach_labels(on_rows[role, variant][key], off,
                                   row, event_source)
                if reference is None:
                    reference = off
                for item in (on, off):
                    for field in ("source_key", "source_index", "safe_exists",
                                  "safe_candidates", "harmful_repair_candidates",
                                  "candidate_safe_labels",
                                  "candidate_harmful_repair_labels"):
                        if item[field] != reference[field]:
                            raise ValueError("Full/pressure-off symbolic labels differ")
                records[role, "on", variant].append(on)
                records[role, "off", variant].append(off)
            if number % 4000 == 0:
                print(json.dumps({"seed": seed,
                                  "checked_selection_rows": number}), flush=True)
    if len(seen) != table.num_rows:
        raise ValueError("Pressure-off selection cache coverage differs")
    root = output / f"seed{seed}"
    root.mkdir(parents=True)
    summaries = {}
    output_files = []
    for role, expected in ROLES.items():
        summaries[role] = {}
        for mode in ("on", "off"):
            summaries[role][mode] = {}
            for variant in VARIANTS:
                items = records[role, mode, variant]
                if len(items) != expected or len({x["source_key"] for x in items}) != expected:
                    raise ValueError("Incomplete pathway action readout")
                summaries[role][mode][variant] = on_eval.summarize(
                    items, score_source, event_source)
                if mode == "off":
                    name = f"{role}_{variant}_a1_off_rows.jsonl"
                    with (root / name).open("w") as stream:
                        for item in items:
                            stream.write(json.dumps(item, sort_keys=True,
                                                    allow_nan=False) + "\n")
                    output_files.append(name)
    paired = paired_contrast(records, subjects, event_source,
                             seed=seed, draws=args.draws)
    write_json(root / "summary.json", summaries)
    write_json(root / "paired_contrast.json", paired)
    write_json(root / "provenance.json", {
        "stage": "exploratory_grouped_action_supervision_pressure_pathway_comparison",
        "seed": seed, "source_commit": SOURCE_COMMIT,
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "event_source_sha256": EVENT_SOURCE_SHA256,
        "score_source_sha256": SCORE_SOURCE_SHA256,
        "on_evaluator_source_sha256": ON_EVALUATOR_SHA256,
        "off_trainer_source_sha256": OFF_TRAINER_SHA256,
        "on_support_audit_sha256": sha256(support_path),
        "pressure_off_cache_provenance": cache.provenance,
        "derived_cache_receipt": derived,
        "selection_manifest_sha256": sha256(manifest_path),
        "selection_parquet_sha256": sha256(parquet),
        "full_on_input_receipts": on_receipts,
        "pressure_off_head_receipts": off_receipts,
        "pressure_off_queue_status_sha256": sha256(
            repository / RUNTIME / "grouped_pressure_off_action_aux_v1" /
            f"queue_{args.host}_status.json"),
        "interpretation_limit": "Post-seed-42 development comparison on the original pressure-on candidate pool and symbolic labels. Pressure-off disables explicit residual factor messages but keeps factor heads. Same cohort across model seeds is not independent confirmation.",
    })
    output_files.extend(("summary.json", "paired_contrast.json", "provenance.json"))
    write_json(root / "status.json", {"status": "complete", "seed": seed,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **{name + "_sha256": sha256(root / name) for name in output_files}})
    return {"status_sha256": sha256(root / "status.json"),
            "paired_contrast_sha256": sha256(root / "paired_contrast.json"),
            "primary_product_difference_in_differences":
            paired["forms"]["max_product"]["difference_in_differences"],
            "primary_product_direct_on_minus_off_action":
            paired["forms"]["max_product"]["direct_on_minus_off_action"]}


def run(args: argparse.Namespace) -> None:
    import torch

    repository = Path(args.repository_root).resolve()
    output = Path(args.output_directory).resolve()
    event_path = Path(args.event_probe_source).resolve()
    score_path = Path(args.score_probe_source).resolve()
    on_eval_path = Path(args.on_evaluator_source).resolve()
    off_trainer_path = Path(args.off_trainer_source).resolve()
    if (args.draws < 1 or args.cpu_threads < 1 or output.exists() or
            any(not path.is_relative_to(repository) for path in
                (output, event_path, score_path, on_eval_path, off_trainer_path))):
        raise ValueError("Expected fresh in-repository output and positive draws")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (commit != SOURCE_COMMIT or sha256(event_path) != EVENT_SOURCE_SHA256 or
            sha256(score_path) != SCORE_SOURCE_SHA256 or
            sha256(on_eval_path) != ON_EVALUATOR_SHA256 or
            sha256(off_trainer_path) != OFF_TRAINER_SHA256):
        raise ValueError("Frozen pathway analysis source differs")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": args.host,
                          "seeds": SEEDS[args.host], "source_commit": commit},
                         sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "waiting_for_inputs",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        queue, full_status = wait_for_inputs(
            repository, args.host, args.wait_timeout_seconds)
        expected = {f"seed{seed}:{variant}:a1_off"
                    for seed in SEEDS[args.host] for variant in VARIANTS}
        if (queue.get("source_commit") != SOURCE_COMMIT or
                set(queue.get("completed_jobs", {})) != expected):
            raise ValueError("Pressure-off action queue receipt differs")
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        event_source = load_source("pathway_event_source", event_path,
                                   EVENT_SOURCE_SHA256)
        score_source = load_source("pathway_score_source", score_path,
                                   SCORE_SOURCE_SHA256)
        on_eval = load_source("pathway_on_evaluator", on_eval_path,
                              ON_EVALUATOR_SHA256)
        off_trainer = load_source("pathway_off_trainer", off_trainer_path,
                                  OFF_TRAINER_SHA256)
        completed = {}
        write_json(output / "status.json", {"status": "running",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "completed_seeds": completed,
                    "pressure_off_queue_status_sha256": sha256(
                        repository / RUNTIME / "grouped_pressure_off_action_aux_v1" /
                        f"queue_{args.host}_status.json")})
        for seed in SEEDS[args.host]:
            completed[str(seed)] = evaluate_seed(
                args, seed, queue, repository, output, event_source,
                score_source, on_eval, off_trainer)
            write_json(output / "status.json", {
                "status": "running", "updated_at": datetime.now(timezone.utc).isoformat(),
                "completed_seeds": completed})
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_seeds": completed,
            "pressure_off_queue_status_sha256": sha256(
                repository / RUNTIME / "grouped_pressure_off_action_aux_v1" /
                f"queue_{args.host}_status.json"),
            "full_on_evaluation_status_sha256": sha256(
                repository / RUNTIME /
                "grouped_action_aux_replication_v1_eval_v1/status.json")
            if args.host == "h100" else None,
        })
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                    "error_type": type(error).__name__, "error": str(error),
                    "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--host", choices=("a30", "h100"), required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--score-probe-source", required=True)
    parser.add_argument("--on-evaluator-source", required=True)
    parser.add_argument("--off-trainer-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--wait-timeout-seconds", type=int, default=1209600)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
