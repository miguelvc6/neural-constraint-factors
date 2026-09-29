#!/usr/bin/env python3
"""Matched A1/B0 warm-start pilot with expanded oneOf validator supervision."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def overlay_rows(rows: list[dict], extension_dir: Path, cache_provenance: dict,
                 expected: int) -> tuple[list[dict], dict]:
    status = json.loads((extension_dir / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError(f"Incomplete candidate extension: {extension_dir}")
    for name, key in (("summary.json", "summary_sha256"),
                      ("extensions.pt", "extensions_sha256")):
        if sha256(extension_dir / name) != status[key]:
            raise ValueError(f"Extension hash mismatch: {extension_dir / name}")
    summary = json.loads((extension_dir / "summary.json").read_text())
    if summary["rows"] != expected or summary["cache_provenance"] != cache_provenance:
        raise ValueError("Extension/cache provenance differs")
    payload = torch.load(extension_dir / "extensions.pt", map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("Unknown candidate extension schema")
    patches = payload["rows"]
    by_key = {str(patch["identity"]["source_key"]): patch for patch in patches}
    if len(patches) != expected or len(by_key) != expected or len(rows) != expected:
        raise ValueError("Candidate extension identity count differs")
    output = []
    for row in rows:
        key = str(row["identity"]["source_key"])
        patch = by_key.get(key)
        if patch is None or patch["identity"] != row["identity"]:
            raise ValueError(f"Candidate extension identity differs: {key}")
        for name in ("candidates", "candidate_outcome", "base_preserved",
                     "candidate_edit", "a1_scores", "b0_scores"):
            if not torch.equal(patch[name][:8], row[name]):
                raise ValueError(f"Registered eight-action prefix differs for {name}: {key}")
        if not 8 <= patch["candidates"].size(0) <= 16:
            raise ValueError(f"Expanded candidate count differs: {key}")
        output.append({**row, **patch})
    return output, {"status_sha256": sha256(extension_dir / "status.json"),
                    "summary_sha256": sha256(extension_dir / "summary.json"),
                    "extensions_sha256": sha256(extension_dir / "extensions.pt"),
                    "rows": len(output)}


def symbolic_and_predicted_risk(probabilities: torch.Tensor, row: dict,
                                action_rule) -> tuple[torch.Tensor, torch.Tensor]:
    device = probabilities.device
    primary = int(row["primary_factor_index"])
    pre = row["pre_outcome"].to(device)
    labels = row["candidate_outcome"].to(device)
    secondary = pre == 1
    secondary[primary] = False
    base = row["base_preserved"].to(device).bool()
    replacement = torch.tensor([
        action_rule(slots, kept) for slots, kept in zip(
            row["candidates"].tolist(), row["base_preserved"].tolist())
    ], dtype=torch.bool, device=device)
    base_cost = (~base & ~replacement).float()
    predicted = 1 - probabilities[:, primary, 1]
    actual = (labels[:, primary] != 1).float()
    if bool(secondary.any()):
        predicted = predicted + 0.5 * (1 - probabilities[:, secondary, 1]).mean(-1)
        actual = actual + 0.5 * (labels[:, secondary] != 1).float().mean(-1)
    return actual + base_cost, predicted + base_cost


def extra_supervision(logits: torch.Tensor, family: torch.Tensor, row: dict,
                      statistics: dict, probe, action_rule,
                      temperature: float) -> tuple[torch.Tensor, torch.Tensor, dict]:
    device = logits.device
    c, f = row["candidate_outcome"].shape
    labels = row["candidate_outcome"].to(device)
    weights = statistics["weights"].to(device)
    losses = (F.cross_entropy(logits, labels.reshape(-1), reduction="none")
              * weights[family, labels.reshape(-1)]).reshape(c, f)
    varies = (labels != labels[0:1]).any(dim=0)
    contrast = losses[:, varies].mean() if bool(varies.any()) else logits.new_zeros(())
    probabilities = probe.probabilities_checked(logits, weights, family).reshape(c, f, 3)
    actual, predicted = symbolic_and_predicted_risk(probabilities, row, action_rule)
    with torch.no_grad():
        best = actual.min()
        optimal = torch.isclose(actual, best, atol=1e-6, rtol=0)
        informative = bool((actual.max() - best) > 1e-6)
    if informative:
        scores = -predicted / temperature
        listwise = torch.logsumexp(scores, dim=0) - torch.logsumexp(scores[optimal], dim=0)
    else:
        listwise = logits.new_zeros(())
    if not bool(torch.isfinite(contrast)) or not bool(torch.isfinite(listwise)):
        raise FloatingPointError("Nonfinite contrast or listwise loss")
    return contrast, listwise, {"varying_factors": int(varies.sum()),
                                "optimal_actions": int(optimal.sum()),
                                "risk_contrast": int(informative)}


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite oneOf rank pilot: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        if (args.epochs < 1 or args.batch_graphs < 1 or args.train_limit < 0
                or args.val_limit < 0 or args.temperature <= 0
                or min(args.contrast_weight, args.listwise_weight, args.imitation_weight) < 0):
            raise ValueError("Invalid pilot schedule or loss weights")
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        trainer = load_module("expanded_rank_trainer", study / "train_joint_consequence_pilot_v4.py")
        probe = load_module("expanded_rank_probe", source / "scripts/train_factor_consequence_probe.py")
        cache_builder = load_module("expanded_rank_cache", source / "scripts/build_factor_consequence_cache.py")
        evaluation = load_module("expanded_rank_evaluation", source / "src/09_eval.py")
        policy_module = load_module("expanded_rank_policy", study / "audit_oneof_replacement_policy_v1.py")
        replay_module = load_module("expanded_rank_replay", study / "evaluate_expanded_oneof_policy_v1.py")
        from modules.config import ModelConfig
        from modules.inference_policy import InferencePolicy

        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(args.cpu_threads)
        inference = InferencePolicy("fp32", deterministic=False)
        inference.prepare_environment()
        device = torch.device(args.device)
        inference.configure(device)
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        train = [row for row in cache.rows("train")
                 if row["identity"]["constraint_type"] == "oneOf"]
        val = [row for row in cache.rows("val")
               if row["identity"]["constraint_type"] == "oneOf"]
        if len(train) != 1000 or len(val) != 128:
            raise ValueError("Registered cache oneOf population differs")
        train, train_extension = overlay_rows(
            train, study / "oneof_train_extension_all1000_cap16_v1",
            cache.provenance, 1000)
        val_keys = {str(item["identity"]["source_key"]) for item in val}
        selected, selected_receipt = trainer.select_rows(cache, "val", 32, args.seed)
        selected_keys = {str(row["identity"]["source_key"]) for row in selected}
        val = [row for row in val if str(row["identity"]["source_key"]) not in selected_keys]
        if len(val) != 96 or len(val_keys) != 128:
            raise ValueError("Complementary oneOf validation partition differs")
        val, val_extension = overlay_rows(
            val, study / "oneof_val_extension_remainder96_cap16_v2",
            cache.provenance, 96)
        train.sort(key=lambda row: int(row["identity"]["split_row_index"]))
        val.sort(key=lambda row: int(row["identity"]["split_row_index"]))
        if args.train_limit:
            train = sorted(train, key=lambda row: hashlib.sha256(
                f"{args.seed}:train:{row['identity']['source_key']}".encode()).hexdigest())[:args.train_limit]
        if args.val_limit:
            val = sorted(val, key=lambda row: hashlib.sha256(
                f"{args.seed}:val:{row['identity']['source_key']}".encode()).hexdigest())[:args.val_limit]
        parent = study / "parents" / args.model
        parent_config = parent / "config.json"
        model_cfg = ModelConfig.from_mapping(json.loads(parent_config.read_text())["model_config"])
        model = evaluation.load_trained_model_for_eval(
            run_directory=parent, model_cfg=model_cfg, device=device)
        if args.model == "a1" and not getattr(model, "_pressure_enabled", False):
            raise ValueError("A1 warm-start parent has no enabled factor-pressure path")
        head, statistics, head_receipt = trainer.load_head(probe, args.model, study, cache, device)
        initial = (study / "joint_v1" / "a1-100x32-seed91427"
                   if args.model == "a1" else study / "joint_v1" / "b0-100x32-seed91427")
        initial_status = json.loads((initial / "status.json").read_text())
        initial_config = json.loads((initial / "config.json").read_text())
        if (initial_status.get("status") != "complete"
                or sha256(initial / "best.pt") != initial_status["best_checkpoint_sha256"]
                or initial_config["source_sha256"] != sha256(study / "train_joint_consequence_pilot_v4.py")
                or initial_config["head"] != head_receipt):
            raise ValueError("Warm-start joint checkpoint provenance differs")
        checkpoint = torch.load(initial / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint["config_sha256"] != sha256(initial / "config.json"):
            raise ValueError("Warm-start joint checkpoint/config mismatch")
        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        statistics = dict(statistics)
        statistics["mask_std_at_or_below"] = initial_config["args"]["mask_std_at_or_below"]
        a1_cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        a1_train, a1_train_receipt = trainer.load_selected_graphs(source, a1_cfg, "train", train)
        a1_val, a1_val_receipt = trainer.load_selected_graphs(source, a1_cfg, "val", val)
        b0_train, b0_val, b0_receipts = {}, {}, {}
        if args.model == "b0":
            b0_train, b0_receipts["train"] = trainer.load_selected_graphs(source, model_cfg, "train", train)
            b0_val, b0_receipts["val"] = trainer.load_selected_graphs(source, model_cfg, "val", val)
        original_selection = probe.selection_metrics
        probe.selection_metrics = lambda probability, row, weights=(0.0,): replay_module.replacement_selection_metrics(
            probability, row, probe=probe,
            action_rule=policy_module.structural_replacement,
            original_selection=original_selection)
        config = {"stage": "matched_oneof_cap16_contrast_listwise_warm_start_pilot",
                  "args": vars(args), "source_sha256": sha256(Path(__file__).resolve()),
                  "trainer_source_sha256": sha256(study / "train_joint_consequence_pilot_v4.py"),
                  "policy_source_sha256": sha256(study / "audit_oneof_replacement_policy_v1.py"),
                  "replay_source_sha256": sha256(study / "evaluate_expanded_oneof_policy_v1.py"),
                  "cache_provenance": cache.provenance,
                  "train_extension": train_extension, "val_extension": val_extension,
                  "initial_best_checkpoint_sha256": sha256(initial / "best.pt"),
                  "initial_config_sha256": sha256(initial / "config.json"),
                  "parent_config_sha256": sha256(parent_config),
                  "parent_checkpoint_sha256": sha256(parent / "checkpoint.pth"),
                  "head": head_receipt,
                  "selected_val_receipt": selected_receipt,
                  "train_rows": len(train), "val_rows": len(val),
                  "graph_receipts": {"a1_train": a1_train_receipt, "a1_val": a1_val_receipt,
                                     "b0": b0_receipts},
                  "loss": "weighted three-class CE + contrast_weight * within-graph varying-factor CE + listwise_weight * log inverse probability mass of minimum symbolic-risk action set + imitation_weight * historical six-slot CE; oneOf paired-replacement base waiver; no validation hyperparameter sweep",
                  "checkpoint_rule": "fixed final epoch; complementary validation recorded but not used to choose checkpoint",
                  "interpretation_limit": "Inspected development validation and warm-started encoders/heads; architecture claim requires fresh grouped partitions and independent full-training seeds."}
        atomic_json(output / "config.json", config)
        optimizer = torch.optim.AdamW([
            {"params": model.parameters(), "lr": args.backbone_lr},
            {"params": head.parameters(), "lr": args.head_lr},
        ], weight_decay=args.weight_decay)
        baseline, baseline_rows = trainer.evaluate(
            model, head, args.model, val, a1_val, b0_val,
            statistics, device, probe, cache_builder)
        atomic_json(output / "baseline_validation.json", baseline)
        trainer.atomic_json(output / "baseline_validation_rows.json", baseline_rows)
        history = []
        started = time.time()
        first_gradients = None
        for epoch in range(1, args.epochs + 1):
            trainer.set_training_mode(model, head, "frozen")
            order = list(range(len(train)))
            random.Random(args.seed + 1000 * epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            sums = {key: 0.0 for key in ("total", "consequence", "contrast",
                                           "listwise", "imitation")}
            support = {key: 0 for key in ("varying_factors", "optimal_actions", "risk_contrast")}
            for position, row_index in enumerate(order, 1):
                row = train[row_index]
                index = int(row["identity"]["split_row_index"])
                _, consequence, imitation, logits, family = trainer.loss_for_row(
                    model, head, args.model, row, a1_train[index],
                    b0_train.get(index), statistics, device, probe, cache_builder, 0.0)
                contrast, listwise, counts = extra_supervision(
                    logits, family, row, statistics, probe,
                    policy_module.structural_replacement, args.temperature)
                imitation_weight = 0.0 if epoch == 1 else args.imitation_weight
                total = (consequence + args.contrast_weight * contrast
                         + args.listwise_weight * listwise
                         + imitation_weight * imitation)
                if not bool(torch.isfinite(total)):
                    raise FloatingPointError("Nonfinite total training loss")
                (total / args.batch_graphs).backward()
                for key, value in (("total", total), ("consequence", consequence),
                                   ("contrast", contrast), ("listwise", listwise),
                                   ("imitation", imitation)):
                    sums[key] += float(value.detach())
                for key, value in counts.items():
                    support[key] += value
                if first_gradients is None:
                    first_gradients = trainer.gradient_groups(model, head, args.model)
                    atomic_json(output / "first_graph_gradients.json", first_gradients)
                if position % args.batch_graphs == 0 or position == len(order):
                    nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()),
                                             1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if position % args.progress_every == 0 or position == len(order):
                    print(json.dumps({"epoch": epoch, "processed": position,
                                      "total": len(order), "elapsed_seconds": time.time() - started}), flush=True)
            validation, records = trainer.evaluate(
                model, head, args.model, val, a1_val, b0_val,
                statistics, device, probe, cache_builder)
            record = {"epoch": epoch,
                      "imitation_weight": 0.0 if epoch == 1 else args.imitation_weight,
                      "train_mean": {key: value / len(order) for key, value in sums.items()},
                      "train_support": support,
                      "validation": validation,
                      "elapsed_seconds": time.time() - started}
            history.append(record)
            atomic_json(output / "learning_curve.json", history)
            trainer.atomic_torch(output / f"epoch{epoch}.pt", {
                "epoch": epoch, "model": model.state_dict(), "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config_sha256": sha256(output / "config.json"),
                "validation_macro_family_nll": validation["classification"]["macro_family"]["nll"]})
            with (output / f"validation_rows_epoch{epoch}.jsonl").open("w") as stream:
                for item in records:
                    stream.write(json.dumps(item, allow_nan=False) + "\n")
            atomic_json(output / "status.json", {"status": "running", "epoch": epoch,
                                                  "elapsed_seconds": time.time() - started})
        atomic_json(output / "status.json", {"status": "complete",
                                                 "epochs": args.epochs,
                                                 "config_sha256": sha256(output / "config.json"),
                                                 "final_checkpoint_sha256": sha256(output / f"epoch{args.epochs}.pt"),
                                                 "learning_curve_sha256": sha256(output / "learning_curve.json"),
                                                 "final_validation_rows_sha256": sha256(output / f"validation_rows_epoch{args.epochs}.jsonl"),
                                                 "elapsed_seconds": time.time() - started})
        print(json.dumps({"status": "complete", "model": args.model,
                          "rows": len(train), "epochs": args.epochs}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                                 "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", choices=("a1", "b0"), required=True)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-graphs", type=int, default=4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--contrast-weight", type=float, default=0.5)
    p.add_argument("--listwise-weight", type=float, default=0.2)
    p.add_argument("--imitation-weight", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=91427)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--progress-every", type=int, default=20)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
