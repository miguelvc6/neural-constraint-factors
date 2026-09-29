#!/usr/bin/env python3
"""Replay fixed A1/B0 heads on expanded oneOf pools and a shared policy."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, data) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_rows(path: Path, records: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    temp.replace(path)


def replacement_selection_metrics(probabilities, row, *, probe, action_rule,
                                  original_selection) -> dict:
    result = original_selection(probabilities, row, (0.0,))
    if row["identity"]["constraint_type"] != "oneOf":
        raise ValueError("Replacement policy must receive only oneOf rows")
    prefix = dict(row)
    for name in ("candidate_outcome", "base_preserved", "b0_scores"):
        prefix[name] = row[name][:8]
    for name in ("candidate_events", "candidate_fidelity"):
        if name in row:
            prefix[name] = row[name][:8]
    result["prefix8"] = original_selection(probabilities[:8], prefix, (0.0,))["0.0"]
    eligible = torch.tensor([
        action_rule(slots, base)
        for slots, base in zip(row["candidates"].tolist(),
                               row["base_preserved"].tolist())
    ], dtype=torch.float32)
    truth = F.one_hot(row["candidate_outcome"], 3).float()
    actual = probe.candidate_risks(truth, row) - eligible
    predicted = probe.candidate_risks(probabilities, row) - eligible
    index = int(predicted.argmin())
    oracle_index = int(actual.argmin())
    spread = float(actual.max() - actual.min())
    regret = float(actual[index] - actual.min())
    labels = row["candidate_outcome"][index]
    pre = row["pre_outcome"]
    primary = int(row["primary_factor_index"])
    secondary = pre == 1
    secondary[primary] = False
    known = pre != 2
    base_kept = int(row["base_preserved"][index])
    fixed = int(labels[primary] == 1)
    replacement = int(eligible[index])
    lost = int(((labels == 2) & known).sum())
    regressions = int(((labels == 0) & secondary).sum())
    selected = {"candidate_index": index, "risk": float(actual[index]),
                "oracle_risk": float(actual.min()), "regret": regret,
                "normalized_regret": regret / spread if spread > 0 else 0.0,
                "combined_utility_regret": regret,
                "normalized_combined_utility_regret": regret / spread if spread > 0 else 0.0,
                "risk_contrast": spread > 0, "primary_fix": fixed,
                "base_preserved": base_kept, "eppf": int(fixed and base_kept),
                "secondary_regressions": regressions,
                "secondary_eligible": int((secondary & (labels != 2)).sum()),
                "lost_checkable": lost, "pre_checkable": int(known.sum()),
                "structural_replacement": replacement,
                "safe_structural_fix": int(fixed and replacement and lost == 0 and regressions == 0),
                "oracle_candidate_index": oracle_index}
    if "candidate_events" in row:
        selected["validator_events"] = row["candidate_events"][index]
    if "candidate_fidelity" in row:
        selected["fidelity"] = row["candidate_fidelity"][index]
    result["replacement"] = selected
    return result


def compact_oneof(rows: list[dict], probe) -> dict:
    summary = probe.aggregate_rows(rows)
    for key in ("prefix8", "0.0", "replacement"):
        selected = [row["selection"][key] for row in rows]
        summary["selection"][key]["primary_fixes"] = sum(r["primary_fix"] for r in selected)
        if key == "replacement":
            summary["selection"][key]["structural_replacements"] = sum(
                r["structural_replacement"] for r in selected)
            summary["selection"][key]["safe_structural_fixes"] = sum(
                r["safe_structural_fix"] for r in selected)
    return summary


def validation_rows_for_scope(cache, trainer, *, per_family: int, seed: int,
                              scope: str, trained_selection: dict):
    selected, selected_receipt = trainer.select_rows(cache, "val", per_family, seed)
    if selected_receipt != trained_selection:
        raise ValueError("Checkpoint-selection validation identities differ from training")
    if scope == "selected":
        return selected, selected_receipt
    selected_keys = {str(row["identity"]["source_key"]) for row in selected}
    all_rows = list(cache.rows("val"))
    keys = [str(row["identity"]["source_key"]) for row in all_rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Full validation cache has duplicate source identities")
    if not selected_keys.issubset(keys):
        raise ValueError("Checkpoint-selection identities are absent from the full cache")
    rows = (all_rows if scope == "all" else
            [row for row in all_rows if str(row["identity"]["source_key"]) not in selected_keys]
            if scope == "remainder" else None)
    if rows is None:
        raise ValueError(f"Unknown validation scope: {scope}")
    rows.sort(key=lambda row: int(row["identity"]["split_row_index"]))
    counts = Counter(str(row["identity"]["constraint_type"]) for row in rows)
    receipt = {
        "split": "val", "scope": scope, "rows": len(rows),
        "per_family": dict(sorted(counts.items())),
        "families": sorted(counts),
        "selection": "all completed v2 validation cache rows" if scope == "all"
                     else "completed v2 validation cache rows excluding checkpoint-selection identities",
        "source_keys_sha256": hashlib.sha256(
            "\n".join(str(row["identity"]["source_key"]) for row in rows).encode()
        ).hexdigest(),
        "excluded_checkpoint_selection_sha256": selected_receipt["source_keys_sha256"],
    }
    if not rows:
        raise ValueError("Requested validation scope is empty")
    return rows, receipt


def run(args) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        receipt_path = study / "joint_v1" / f"collection-{args.a1_run_name}.json"
        if args.wait_seconds:
            deadline = time.monotonic() + args.wait_seconds
            atomic_json(output / "status.json", {"status": "waiting_for_collection",
                                                  "started_at": datetime.now(timezone.utc).isoformat()})
            while time.monotonic() < deadline:
                if receipt_path.exists():
                    received = json.loads(receipt_path.read_text())
                    if received.get("status") == "failed":
                        raise RuntimeError(f"Joint pilot collection failed: {received.get('error')}")
                    if received.get("status") == "complete":
                        break
                if subprocess.run(["tmux", "has-session", "-t", args.collection_session],
                                  capture_output=True).returncode != 0:
                    raise RuntimeError("Collection tmux handle disappeared before receipt")
                time.sleep(30)
            else:
                raise TimeoutError("Collection receipt did not arrive before replay deadline")
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        trainer = load_module("joint_pilot_replay_trainer", study / "train_joint_consequence_pilot_v4.py")
        collector = load_module("joint_pilot_replay_collector", study / "collect_joint_consequence_pilot_v1.py")
        probe = load_module("joint_pilot_replay_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("joint_pilot_replay_cache", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("joint_pilot_replay_evaluation", source / "src/09_eval.py")
        policy_audit = load_module("joint_pilot_oneof_policy", study / "audit_oneof_replacement_policy_v1.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        a1_dir = study / "incoming_h100_joint_v1" / args.a1_run_name
        b0_dir = study / "joint_v1" / args.b0_run_name
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") != "complete":
            raise ValueError("Paired A30 collection has not completed")
        collector.verify_bundle(a1_dir, run_name=args.a1_run_name)
        collector.verify_run(b0_dir, model="b0")
        pair = collector.paired_config_check(a1_dir, b0_dir)
        if (sha256(a1_dir / "best.pt") != receipt["a1_checkpoint_sha256"]
                or sha256(b0_dir / "best.pt") != receipt["b0_checkpoint_sha256"]):
            raise ValueError("Collected checkpoint differs from pairing receipt")
        configurations = {
            kind: json.loads((directory / "config.json").read_text())
            for kind, directory in (("a1", a1_dir), ("b0", b0_dir))
        }
        if sha256(study / "train_joint_consequence_pilot_v4.py") != pair["source_sha256"]:
            raise ValueError("Replay trainer differs from source used to train")
        # Check all architecture-specific frozen-head inputs before the costly
        # graph-shard replay. A30 originally owned only B0's head.
        for kind, config in configurations.items():
            head_dir = study / "results_v2" / f"{kind}-seed42"
            for name, key in (("config.json", "head_config_sha256"),
                              ("best.pt", "head_checkpoint_sha256"),
                              ("training_statistics.pt", "training_statistics_sha256")):
                path = head_dir / name
                if not path.is_file() or sha256(path) != config["head"][key]:
                    raise ValueError(f"{kind} frozen-head dependency is missing or differs: {name}")

        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=False)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        val_rows, selection = validation_rows_for_scope(
            cache, trainer,
            per_family=configurations["a1"]["args"]["val_per_family"],
            seed=configurations["a1"]["args"]["seed"],
            scope=args.validation_scope,
            trained_selection=configurations["a1"]["val_selection"],
        )
        if args.validation_scope != "remainder" or args.checkpoint_mode != "best":
            raise ValueError("This diagnostic requires complementary validation and fixed best checkpoints")
        val_rows = [row for row in val_rows
                    if row["identity"]["constraint_type"] == "oneOf"]
        if len(val_rows) != 96:
            raise ValueError("Expected exactly 96 complementary oneOf rows")
        extension_dir = study / "oneof_val_extension_remainder96_cap16_v2"
        extension_status = json.loads((extension_dir / "status.json").read_text())
        if extension_status.get("status") != "complete":
            raise ValueError("Expanded validation row extension is not complete")
        if (sha256(extension_dir / "summary.json") != extension_status["summary_sha256"]
                or sha256(extension_dir / "extensions.pt") != extension_status["extensions_sha256"]):
            raise ValueError("Expanded validation row extension hash mismatch")
        extension_summary = json.loads((extension_dir / "summary.json").read_text())
        if (extension_summary["rows"] != 96
                or extension_summary["cache_provenance"] != cache.provenance):
            raise ValueError("Expanded extension/cache provenance differs")
        extension_payload = torch.load(extension_dir / "extensions.pt", map_location="cpu", weights_only=False)
        if extension_payload.get("schema_version") != 1:
            raise ValueError("Unknown expanded extension schema")
        extension_rows = extension_payload["rows"]
        patches = {str(patch["identity"]["source_key"]): patch for patch in extension_rows}
        if len(extension_rows) != 96 or len(patches) != 96:
            raise ValueError("Expanded extension has duplicate or missing identities")
        for index, row in enumerate(val_rows):
            key = str(row["identity"]["source_key"])
            patch = patches.get(key)
            if patch is None or patch["identity"] != row["identity"]:
                raise ValueError(f"Expanded extension identity differs: {key}")
            for name in ("candidates", "candidate_outcome", "base_preserved",
                         "candidate_edit", "a1_scores", "b0_scores"):
                if not torch.equal(patch[name][:8], row[name]):
                    raise ValueError(f"Expanded extension changed registered prefix {name}: {key}")
            if patch["candidate_sources"][:8] != ["registered_v2"] * 8:
                raise ValueError(f"Expanded extension source prefix differs: {key}")
            val_rows[index] = {**row, **patch}
        selection = {**selection, "family_filter": "oneOf", "filtered_rows": len(val_rows),
                     "filtered_source_keys_sha256": hashlib.sha256(
                         "\n".join(str(row["identity"]["source_key"]) for row in val_rows).encode()
                     ).hexdigest()}
        comparison_dirs = {"remainder": study / "joint_v1/comparison-remainder-960-seed91427"}
        original_rows = {}
        for scope, directory in comparison_dirs.items():
            original_rows[scope] = {}
            replay = policy_audit.verified_rows(directory, ("a1_rows.jsonl", "b0_rows.jsonl"))
            for kind in ("a1", "b0"):
                rows = [row for row in replay[f"{kind}_rows.jsonl"]
                        if row["identity"]["constraint_type"] == "oneOf"]
                original_rows[scope][kind] = {str(row["identity"]["source_key"]): row for row in rows}
                if len(rows) != 96:
                    raise ValueError(f"Unexpected {scope} oneOf row count for {kind}")
        if any({str(row["identity"]["source_key"]) for row in val_rows}
               != set(original_rows["remainder"][kind]) for kind in ("a1", "b0")):
            raise ValueError("Expanded and original replay oneOf identities differ")
        original_selection = probe.selection_metrics
        probe.selection_metrics = lambda probability, row, weights=(0.0,): replacement_selection_metrics(
            probability, row, probe=probe,
            action_rule=policy_audit.structural_replacement,
            original_selection=original_selection,
        )
        a1_parent_config = study / "parents/a1/config.json"
        a1_cfg = ModelConfig.from_mapping(json.loads(a1_parent_config.read_text())["model_config"])
        a1_graphs, a1_graph_receipt = trainer.load_selected_graphs(source, a1_cfg, "val", val_rows)
        if args.validation_scope == "selected" and (
            a1_graph_receipt != configurations["a1"]["graph_receipts"]["a1_val"]
                or a1_graph_receipt != configurations["b0"]["graph_receipts"]["a1_val"]
        ):
            raise ValueError("A1 validation graph shards differ from trained pilot")
        b0_graphs = {}
        source_receipts = {"a1": a1_graph_receipt}
        replay_records = {}
        for kind, directory in (("a1", a1_dir), ("b0", b0_dir)):
            config = configurations[kind]
            parent = study / "parents" / kind
            parent_config = parent / "config.json"
            parent_checkpoint = parent / "checkpoint.pth"
            if sha256(parent_config) != config["parent_config_sha256"]:
                raise ValueError(f"{kind} parent config changed")
            if sha256(parent_checkpoint) != config["parent_checkpoint_sha256"]:
                raise ValueError(f"{kind} parent checkpoint changed")
            model_cfg = ModelConfig.from_mapping(json.loads(parent_config.read_text())["model_config"])
            if kind == "b0":
                b0_graphs, b0_graph_receipt = trainer.load_selected_graphs(source, model_cfg, "val", val_rows)
                if (args.validation_scope == "selected"
                        and b0_graph_receipt != config["graph_receipts"]["b0"]["val"]):
                    raise ValueError("B0 validation graph shards differ from trained pilot")
                source_receipts["b0"] = b0_graph_receipt
            model = evaluation.load_trained_model_for_eval(
                run_directory=parent, model_cfg=model_cfg, device=device
            )
            head, statistics, head_receipt = trainer.load_head(probe, kind, study, cache, device)
            if head_receipt != config["head"]:
                raise ValueError(f"{kind} frozen consequence head provenance differs")
            statistics = dict(statistics)
            statistics["mask_std_at_or_below"] = config["args"]["mask_std_at_or_below"]
            checkpoint = None
            if args.checkpoint_mode == "best":
                checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
                if checkpoint["config_sha256"] != sha256(directory / "config.json"):
                    raise ValueError(f"{kind} best checkpoint/config mismatch")
                model.load_state_dict(checkpoint["model"])
                head.load_state_dict(checkpoint["head"])
            metrics, records = trainer.evaluate(model, head, kind, val_rows, a1_graphs,
                                                 b0_graphs, statistics, device, probe, cache_builder)
            for record in records:
                key = str(record["identity"]["source_key"])
                expected = original_rows["remainder"][kind].get(key)
                if (expected is None or expected["identity"] != record["identity"]
                        or expected["selection"]["0.0"]["candidate_index"]
                        != record["selection"]["prefix8"]["candidate_index"]):
                    raise ValueError(f"{kind} eight-action prefix selection differs from common-device replay: {key}")
            replay_records[kind] = records
            atomic_json(output / f"{kind}_metrics.json", metrics)
            write_rows(output / f"{kind}_rows.jsonl", records)
            atomic_json(output / "status.json", {"status": "running", "completed_model": kind,
                                                  "updated_at": datetime.now(timezone.utc).isoformat()})
            print(json.dumps({"model": kind,
                              "best_epoch": checkpoint["epoch"] if checkpoint is not None else None,
                              "checkpoint_mode": args.checkpoint_mode,
                              "macro_family_nll": metrics["classification"]["macro_family"]["nll"]}), flush=True)
            del model, head, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
        comparison = {"stage": "oneof_shared_cap16_replacement_policy_development_replay",
                      "checkpoint_selection_complement": {
                          kind: compact_oneof(replay_records[kind], probe)
                          for kind in ("a1", "b0")}}
        atomic_json(output / "comparison.json", comparison)
        provenance = {
            "stage": "common_device_expanded_oneof_replacement_policy_replay",
            "source_sha256": sha256(Path(__file__).resolve()),
            "policy_source_sha256": sha256(study / "audit_oneof_replacement_policy_v1.py"),
            "extension_status_sha256": sha256(extension_dir / "status.json"),
            "remainder_original_replay_status_sha256": sha256(comparison_dirs["remainder"] / "status.json"),
            "trainer_source_sha256": pair["source_sha256"],
            "collection_receipt_sha256": sha256(receipt_path),
            "a1_config_sha256": sha256(a1_dir / "config.json"),
            "b0_config_sha256": sha256(b0_dir / "config.json"),
            "a1_best_sha256": sha256(a1_dir / "best.pt"),
            "b0_best_sha256": sha256(b0_dir / "best.pt"),
            "paired": pair, "graph_receipts": source_receipts,
            "validation_selection": selection, "validation_scope": args.validation_scope,
            "checkpoint_mode": args.checkpoint_mode,
            "checkpoint_selection_val": configurations["a1"]["val_selection"],
            "interpretation_limit": "Validation was inspected before this exploratory readout; complement is disjoint from checkpoint selection but not a fresh test. Sixteen-action pools and the replacement rule are shared by both arms, original EPPF is unchanged, and new object factual correctness is unverified.",
            "device": str(device),
            "rows_per_model": len(val_rows),
        }
        atomic_json(output / "provenance.json", provenance)
        atomic_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "provenance_sha256": sha256(output / "provenance.json"),
            "a1_metrics_sha256": sha256(output / "a1_metrics.json"),
            "b0_metrics_sha256": sha256(output / "b0_metrics.json"),
            "a1_rows_sha256": sha256(output / "a1_rows.jsonl"),
            "b0_rows_sha256": sha256(output / "b0_rows.jsonl"),
            "comparison_sha256": sha256(output / "comparison.json"),
        })
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--a1-run-name", default="a1-100x32-seed91427")
    parser.add_argument("--b0-run-name", default="b0-100x32-seed91427")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--validation-scope", choices=("selected", "remainder", "all"),
                        default="remainder")
    parser.add_argument("--checkpoint-mode", choices=("best", "parent"), default="best")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--collection-session", default="joint-a1-verify-v1")
    run(parser.parse_args())
