#!/usr/bin/env python3
"""Replay fixed grouped joint checkpoints with predicted-checkability penalties.

Development-only exploratory policy sweep. The trained models, candidate pools,
symbolic labels, graph inputs, and frozen main campaign are not changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as F


RUNTIME = Path(".runtime/factor-consequence-20260928")
SWEEP = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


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
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load source module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def choose(probabilities, row: dict, probe) -> dict[str, dict]:
    truth = F.one_hot(row["candidate_outcome"], 3).float()
    actual_risk = probe.candidate_risks(truth, row)
    predicted_risk = probe.candidate_risks(probabilities, row)
    known = row["pre_outcome"] != 2
    if not bool(known.any()):
        raise ValueError("Grouped event has no pre-edit checkable factor")
    predicted_unknown = probabilities[:, known, 2].mean(-1)
    primary = int(row["primary_factor_index"])
    secondary = (row["pre_outcome"] == 1).clone()
    secondary[primary] = False
    outcome = row["candidate_outcome"]
    minimum = float(actual_risk.min())
    result = {}
    for coefficient in SWEEP:
        index = int((predicted_risk + coefficient * predicted_unknown).argmin())
        selected = outcome[index]
        lost = int(((selected == 2) & known).sum())
        eppf = int(selected[primary] == 1 and bool(row["base_preserved"][index]))
        result[str(coefficient)] = {
            "candidate_index": index,
            "eppf": eppf,
            "safe_eppf": int(eppf and lost == 0),
            "lost_checkable": lost,
            "pre_checkable": int(known.sum()),
            "secondary_regressions": int(((selected == 0) & secondary).sum()),
            "secondary_eligible": int((secondary & (selected != 2)).sum()),
            "risk": float(actual_risk[index]),
            "oracle_risk": minimum,
            "regret": float(actual_risk[index]) - minimum,
            "predicted_risk": float(predicted_risk[index]),
            "predicted_unknown_rate": float(predicted_unknown[index]),
        }
    return result


def verify_baseline(actual: dict, saved: dict, key: str) -> None:
    observed = actual["0.0"]
    expected = saved["selection"]["0.0"]
    for field in ("candidate_index", "eppf", "lost_checkable", "pre_checkable",
                  "secondary_regressions", "secondary_eligible"):
        if observed[field] != expected[field]:
            raise ValueError(f"Sweep baseline differs from saved replay: {key}/{field}")
    for field in ("risk", "oracle_risk", "regret"):
        if abs(observed[field] - float(expected[field])) > 1e-5:
            raise ValueError(f"Sweep baseline risk differs from saved replay: {key}/{field}")


def summarize(rows: list[dict]) -> dict:
    if len(rows) != 7510:
        raise ValueError("Sweep must cover all grouped event rows")
    result = {}
    for coefficient in SWEEP:
        key = str(coefficient)
        selected = [row["selection"][key] for row in rows]
        totals = Counter()
        for item in selected:
            totals["repairs"] += item["eppf"]
            totals["safe_repairs"] += item["safe_eppf"]
            totals["loss_rows"] += item["lost_checkable"] > 0
            totals["lost_factors"] += item["lost_checkable"]
            totals["pre_checkable"] += item["pre_checkable"]
            totals["secondary_regressions"] += item["secondary_regressions"]
            totals["secondary_eligible"] += item["secondary_eligible"]
            totals["risk_sum"] += item["risk"]
            totals["regret_sum"] += item["regret"]
        result[key] = {
            "counts": dict(totals),
            "eppf": totals["repairs"] / len(rows),
            "safe_eppf": totals["safe_repairs"] / len(rows),
            "unsafe_eppf": (totals["repairs"] - totals["safe_repairs"]) / len(rows),
            "loss_given_repair": (totals["repairs"] - totals["safe_repairs"]) /
                                 totals["repairs"] if totals["repairs"] else None,
            "checkability_loss_rate": totals["lost_factors"] / totals["pre_checkable"],
            "secondary_regression_rate": (totals["secondary_regressions"] /
                                          totals["secondary_eligible"]
                                          if totals["secondary_eligible"] else None),
            "mean_risk": totals["risk_sum"] / len(rows),
            "mean_regret": totals["regret_sum"] / len(rows),
        }
    return result


def run(args: argparse.Namespace) -> None:
    source = Path(args.repository_root).resolve()
    replay = Path(args.replay_directory).resolve()
    output = Path(args.output_directory).resolve()
    if (output.exists() or not replay.is_relative_to(source) or
            not output.is_relative_to(source)):
        raise ValueError("Replay and new output must be inside the repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        paired = load_module("checkability_sweep_paired", source / RUNTIME /
                             "compare_grouped_joint_replay.py")
        provenance = paired.replay_receipt(replay)
        if (provenance.get("source_commit") != subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() or
                provenance.get("validation_scope") != "all"):
            raise ValueError("Completed grouped replay checkout or scope differs")
        roots = {name: Path(path).resolve()
                 for name, path in provenance["artifact_roots"].items()}
        evaluator_source = source / RUNTIME / "evaluate_grouped_joint_consequence_v2.py"
        if sha256(evaluator_source) != provenance["source_sha256"]:
            raise ValueError("Frozen joint evaluator differs from completed replay")
        evaluator = load_module("checkability_sweep_evaluator", evaluator_source)
        configs = {name: evaluator.checked_run(roots[name + "_run"], name)
                   for name in ("a1", "b0")}
        trainer_source = source / RUNTIME / "train_joint_consequence_grouped_v2.py"
        if (sha256(trainer_source) != provenance["trainer_source_sha256"] or
                configs["a1"]["cache_provenance"] != configs["b0"]["cache_provenance"]):
            raise ValueError("Joint trainer or paired cache provenance differs")
        trainer = load_module("checkability_sweep_trainer", trainer_source)
        probe = load_module("checkability_sweep_probe", source / "scripts" /
                            "train_factor_consequence_probe.py")
        cache_builder = load_module("checkability_sweep_cache_builder", source / "scripts" /
                                    "build_factor_consequence_cache.py")
        evaluation = load_module("checkability_sweep_eval_model", source / "src" / "09_eval.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        torch.set_num_threads(args.cpu_threads)
        policy = InferencePolicy("fp32", deterministic=False)
        policy.prepare_environment()
        device = torch.device(args.device)
        policy.configure(device)
        cache = probe.Cache(train_directory=roots["train_cache"],
                            val_directory=roots["val_cache"])
        if cache.provenance != provenance["cache_provenance"]:
            raise ValueError("Sweep cache differs from original joint replay")
        all_rows, selection = evaluator.selected_rows(cache, trainer, configs, "all")
        if selection != provenance["selection"]:
            raise ValueError("Sweep selection differs from original joint replay")
        parent_configs = {name: ModelConfig.from_mapping(
            read_json(roots[name + "_parent"] / "config.json")["model_config"])
            for name in ("a1", "b0")}
        role_map, role_receipt = evaluator.grouped_roles(
            source, roots["val_cache"], parent_configs["a1"], all_rows)
        if role_receipt != provenance["grouped_role_receipt"]:
            raise ValueError("Sweep grouped role receipt differs")
        rows = [row for row in all_rows
                if role_map[str(row["identity"]["source_key"])] == "selection_event"]
        if len(rows) != 7510:
            raise ValueError("Sweep event population differs")
        del all_rows
        paired_rows = paired.pair_rows(replay)
        if len(paired_rows) != provenance["rows_per_model"]:
            raise ValueError("Saved paired replay population differs")
        graphs = {}
        graph_receipts = {}
        for name in ("a1", "b0"):
            graphs[name], graph_receipts[name] = trainer.load_selected_graphs(
                source, parent_configs[name], "val", rows)
        summaries = {}
        for name in ("a1", "b0"):
            write_json(output / "status.json", {"status": "running", "model": name,
                                                "updated_at": datetime.now(timezone.utc).isoformat()})
            model = evaluation.load_trained_model_for_eval(
                run_directory=roots[name + "_parent"],
                model_cfg=parent_configs[name], device=device)
            head, statistics, head_receipt = trainer.load_head(
                probe, name, source, cache, device,
                head_directory=roots[name + "_head"])
            if head_receipt != configs[name]["head"]:
                raise ValueError(f"Sweep {name} head receipt differs")
            statistics = dict(statistics)
            statistics["mask_std_at_or_below"] = configs[name]["args"]["mask_std_at_or_below"]
            checkpoint = torch.load(roots[name + "_run"] / "best.pt",
                                    map_location="cpu", weights_only=False)
            if (sha256(roots[name + "_run"] / "best.pt") !=
                    provenance["joint_runs"][name]["best_sha256"] or
                    checkpoint.get("config_sha256") != sha256(roots[name + "_run"] / "config.json")):
                raise ValueError(f"Sweep {name} joint checkpoint differs")
            model.load_state_dict(checkpoint["model"])
            head.load_state_dict(checkpoint["head"])
            model.eval()
            head.eval()
            records = []
            with torch.no_grad():
                for number, row in enumerate(rows, 1):
                    index = int(row["identity"]["split_row_index"])
                    _, _, _, logits, family = trainer.loss_for_row(
                        model, head, name, row, graphs["a1"][index],
                        graphs["b0"][index], statistics, device, probe,
                        cache_builder, 0.0)
                    candidates, factors = row["candidate_outcome"].shape
                    probabilities = probe.probabilities_checked(
                        logits, statistics["weights"].to(device), family
                    ).reshape(candidates, factors, 3).cpu()
                    selected = choose(probabilities, row, probe)
                    key = str(row["identity"]["source_key"])
                    verify_baseline(selected, paired_rows[key][0 if name == "a1" else 1], key)
                    records.append({"identity": row["identity"], "selection": selected})
                    if number % 500 == 0:
                        print(json.dumps({"model": name, "checked_event_rows": number}), flush=True)
            summaries[name] = summarize(records)
            evaluator.write_rows(output / f"{name}_rows.jsonl", records)
            write_json(output / f"{name}_summary.json", summaries[name])
            del model, head, checkpoint, records
            if device.type == "cuda":
                torch.cuda.empty_cache()
        write_json(output / "provenance.json", {
            "stage": "exploratory_grouped_joint_checkability_policy_sweep",
            "source_commit": provenance["source_commit"],
            "source_sha256": sha256(Path(__file__).resolve()),
            "source_replay_status_sha256": sha256(replay / "status.json"),
            "source_replay_provenance_sha256": sha256(replay / "provenance.json"),
            "frozen_trainer_sha256": sha256(trainer_source),
            "frozen_evaluator_sha256": sha256(evaluator_source),
            "frozen_probe_sha256": sha256(source / "scripts" /
                                           "train_factor_consequence_probe.py"),
            "joint_checkpoint_sha256": {name: provenance["joint_runs"][name]["best_sha256"]
                                        for name in ("a1", "b0")},
            "cache_provenance": provenance["cache_provenance"],
            "graph_receipts": graph_receipts,
            "grouped_role_receipt": role_receipt,
            "event_rows": len(rows), "device": str(device),
            "coefficients": list(SWEEP),
            "policy": "frozen predicted candidate risk plus coefficient times mean predicted unknown probability over pre-edit known factors; zero proposal prior",
            "interpretation_limit": "Post-result development policy sensitivity only. Coefficients are not checkpoint-selected, the full three-seed gate is unchanged, and confirmation remains sealed.",
        })
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in
               ("provenance.json", "a1_rows.jsonl", "b0_rows.jsonl",
                "a1_summary.json", "b0_summary.json")},
        })
        print(json.dumps({"status": "complete", "event_rows": len(rows),
                          "summary": {name: {key: {metric: value for metric, value in item.items()
                                                  if metric in ("eppf", "safe_eppf", "checkability_loss_rate")}
                                            for key, item in summaries[name].items()}
                                      for name in ("a1", "b0")}}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--replay-directory", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
