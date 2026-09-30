#!/usr/bin/env python3
"""Replicate matched graph-only and graph-plus-action supervision by seed.

Only frozen ordinary training rows with primary conflictWith receive the
safe-existence graph target. The graph-plus-action variant also receives
repair-conditioned preservation labels on that same training cache. A1
and B0 share schedules and labels. No selection or confirmation outcome
is used for optimization or checkpoint choice.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys


EVENT_PROBE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SUPPORT_AUDIT_SHA256 = "27b2ab40fa4756a928b55a8a048f258343c94ed13124ead00e7aa418ebfe164b"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def load_event_probe(path: Path):
    if sha256(path) != EVENT_PROBE_SHA256:
        raise ValueError("Frozen event probe differs")
    spec = importlib.util.spec_from_file_location("safe_existence_event_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load event probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def graph_label(row: dict) -> tuple[int, int]:
    outcomes = row["candidate_outcome"]
    primary = int(row["primary_factor_index"])
    known = row["pre_outcome"] != 2
    if not bool(known[primary]):
        raise ValueError("Training primary outcome must be known before edit")
    lost = ((outcomes == 2) & known).sum(dim=1)
    repair = (outcomes[:, primary] == 1) & row["base_preserved"].bool()
    safe = repair & (lost == 0)
    return int(bool(safe.any())), int(safe.sum())


def graph_probability(probabilities, row: dict):
    import torch

    candidates, factors, outcomes = probabilities.shape
    if outcomes != 3 or (candidates, factors) != tuple(row["candidate_outcome"].shape):
        raise ValueError("Candidate/factor probability dimensions differ")
    primary = int(row["primary_factor_index"])
    known_other = (row["pre_outcome"] != 2).clone()
    known_other[primary] = False
    probability = probabilities[:, primary, 1]
    if bool(known_other.any()):
        probability = probability * (1.0 - probabilities[:, known_other, 2]).prod(dim=1)
    probability = probability * row["base_preserved"].to(
        device=probabilities.device, dtype=probabilities.dtype)
    if not bool(torch.isfinite(probability).all()):
        raise FloatingPointError("Non-finite candidate safe-repair probability")
    graph = 1.0 - torch.prod(1.0 - probability)
    return graph.clamp(1e-6, 1.0 - 1e-6)


def repair_preservation_loss(probabilities, row: dict):
    """BCE for retaining known non-primary factors, conditional on repair."""
    import torch
    import torch.nn.functional as F

    primary = int(row["primary_factor_index"])
    known_other = (row["pre_outcome"] != 2).clone()
    known_other[primary] = False
    outcomes = row["candidate_outcome"]
    repairs = (outcomes[:, primary] == 1) & row["base_preserved"].bool()
    safe = ~((outcomes[:, known_other] == 2).any(dim=1))
    target = safe[repairs].to(device=probabilities.device,
                               dtype=probabilities.dtype)
    count = int(repairs.sum())
    safe_count = int(target.sum())
    harmful_count = count - safe_count
    if count == 0:
        return probabilities.new_zeros(()), count, safe_count, harmful_count
    if bool(known_other.any()):
        prediction = (1.0 - probabilities[:, known_other, 2]).prod(dim=1)
    else:
        prediction = torch.ones(outcomes.shape[0], device=probabilities.device,
                                dtype=probabilities.dtype)
    prediction = prediction[repairs.to(probabilities.device)].clamp(
        1e-6, 1.0 - 1e-6)
    if not bool(torch.isfinite(prediction).all()):
        raise FloatingPointError("Non-finite repair preservation probability")
    return F.binary_cross_entropy(prediction, target), count, safe_count, harmful_count


def train_epoch(model, cache, statistics, probe, optimizer, device,
                *, epoch_seed: int, batch_rows: int, auxiliary_weight: float,
                preservation_weight: float, expected_support: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model.train()
    weights = statistics["weights"].to(device)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    totals = {"rows": 0, "conflictWith_rows": 0, "safe_supported_conflictWith_rows": 0,
              "repair_candidate_rows": 0, "repair_candidates": 0,
              "safe_repair_candidates": 0, "harmful_repair_candidates": 0,
              "factor_ce_sum": 0.0, "auxiliary_bce_sum": 0.0,
              "repair_preservation_bce_sum": 0.0,
              "optimization_loss_sum": 0.0, "optimizer_steps": 0}

    def step() -> None:
        combined = torch.stack(losses).mean()
        if not bool(torch.isfinite(combined)):
            raise FloatingPointError("Non-finite auxiliary training loss")
        combined.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                 error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.clear()
        totals["optimizer_steps"] += 1

    for row in cache.rows("train", seed=epoch_seed):
        x, family, labels = probe.prepare_row(row, model.kind, statistics, device)
        logits = model(x, family)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite consequence logits")
        factor_ce = (F.cross_entropy(logits, labels, reduction="none") *
                     weights[family, labels]).mean()
        auxiliary = logits.new_zeros(())
        preservation = logits.new_zeros(())
        if row["identity"]["constraint_type"] == "conflictWith":
            candidates, factors = row["candidate_outcome"].shape
            probabilities = probe.probabilities_checked(
                logits, weights, family).reshape(candidates, factors, 3)
            target, _ = graph_label(row)
            prediction = graph_probability(probabilities, row)
            auxiliary = F.binary_cross_entropy(
                prediction, prediction.new_tensor(float(target)))
            preservation, count, safe_count, harmful_count = (
                repair_preservation_loss(probabilities, row))
            totals["conflictWith_rows"] += 1
            totals["safe_supported_conflictWith_rows"] += target
            totals["auxiliary_bce_sum"] += float(auxiliary.detach())
            totals["repair_candidate_rows"] += int(count > 0)
            totals["repair_candidates"] += count
            totals["safe_repair_candidates"] += safe_count
            totals["harmful_repair_candidates"] += harmful_count
            totals["repair_preservation_bce_sum"] += float(preservation.detach())
        loss = (factor_ce + auxiliary_weight * auxiliary +
                preservation_weight * preservation)
        losses.append(loss)
        totals["rows"] += 1
        totals["factor_ce_sum"] += float(factor_ce.detach())
        totals["optimization_loss_sum"] += float(loss.detach())
        if len(losses) == batch_rows:
            step()
        if totals["rows"] % 500 == 0:
            print(json.dumps({"train_rows": totals["rows"],
                              "conflictWith_rows": totals["conflictWith_rows"]}),
                  flush=True)
    if losses:
        step()
    if (totals["rows"] != 10000 or
            totals["conflictWith_rows"] != expected_support["rows"] or
            totals["safe_supported_conflictWith_rows"] !=
            expected_support["any_safe_repair_rows"] or
            totals["repair_candidate_rows"] !=
            expected_support["any_repair_rows"] or
            totals["repair_candidates"] != expected_support["repair_candidates"] or
            totals["safe_repair_candidates"] !=
            expected_support["safe_repair_candidates"] or
            totals["harmful_repair_candidates"] !=
            expected_support["unsafe_repair_candidates"]):
        raise ValueError("Grouped training support differs from frozen cache audit")
    totals["mean_factor_ce"] = totals["factor_ce_sum"] / totals["rows"]
    totals["mean_auxiliary_bce_on_conflictWith"] = (
        totals["auxiliary_bce_sum"] / totals["conflictWith_rows"])
    totals["mean_preservation_bce_on_repair_rows"] = (
        totals["repair_preservation_bce_sum"] / totals["repair_candidate_rows"])
    totals["mean_optimization_loss"] = totals["optimization_loss_sum"] / totals["rows"]
    return totals


def run(args: argparse.Namespace) -> None:
    import torch

    if (args.seed not in (43, 44) or args.epochs != 2 or args.batch_rows != 16 or
            args.learning_rate != 1e-4 or args.auxiliary_weight != 0.5 or
            args.weight_decay != 1e-4 or args.device != "cuda"):
        raise ValueError("Replication training schedule differs from fixed protocol")
    preservation_weight = 0.5 if args.variant == "graph_plus_action" else 0.0
    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    source_path = Path(args.event_probe_source).resolve()
    support_path = Path(args.support_audit).resolve()
    output = Path(args.output_directory).resolve()
    if (output.exists() or any(not path.is_relative_to(repository)
                               for path in (study, source_path, support_path, output))):
        raise ValueError("Inputs and fresh output must remain inside repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        event_source = load_event_probe(source_path)
        probe = event_source.load_probe(repository)
        seed = study / f"seed{args.seed}"
        cache = probe.Cache(train_directory=seed / "cache_train",
                            val_directory=seed / "cache_val")
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
        support = read_json(support_path)
        if (commit != SOURCE_COMMIT or support.get("status") != "complete" or
                support.get("source_commit") != commit or
                support.get("analysis_source_sha256") != SUPPORT_AUDIT_SHA256 or
                support.get("cache_provenance") != cache.provenance or
                support.get("train_manifest_sha256") !=
                sha256(seed / "cache_train/train/manifest.json") or
                support.get("val_manifest_sha256") !=
                sha256(seed / "cache_val/val/manifest.json")):
            raise ValueError("Frozen checkout or seed-specific support audit differs")
        expected_support = support["cohorts"]["training_conflictWith"]
        if (expected_support["rows"] != 1000 or
                expected_support["any_safe_repair_rows"] <= 0 or
                expected_support["any_unsafe_repair_rows"] <= 0 or
                expected_support["repair_candidates"] !=
                expected_support["safe_repair_candidates"] +
                expected_support["unsafe_repair_candidates"]):
            raise ValueError("Seed-specific training support is invalid")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
        initial = seed / ("head_" + args.model)
        model, statistics, initial_receipt = event_source.load_head(
            probe, initial, args.model, cache, device)
        config = {
            "status": "fixed_exploratory_model_seed_replication",
            "source_commit": commit,
            "training_source_sha256": sha256(Path(__file__).resolve()),
            "event_probe_source_sha256": EVENT_PROBE_SHA256,
            "model": args.model,
            "seed": args.seed,
            "variant": args.variant,
            "support_audit_sha256": sha256(support_path),
            "expected_train_conflictWith_support": expected_support,
            "device": str(device),
            "torch_version": torch.__version__,
            "initial_head": initial_receipt,
            "cache_provenance": cache.provenance,
            "epochs": args.epochs,
            "batch_rows": args.batch_rows,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "auxiliary_weight": args.auxiliary_weight,
            "preservation_weight": preservation_weight,
            "auxiliary_scope": "ordinary-subject train rows with primary conflictWith",
            "auxiliary_target": "any candidate satisfies primary, preserves base and retains all pre-edit known factors",
            "auxiliary_prediction": "noisy OR over candidate primary-satisfaction probability times other-known-factor preservation probabilities, exact base-preservation mask",
            "preservation_scope": "base-preserving primary-repair candidates on ordinary-subject train conflictWith rows",
            "preservation_target": "all pre-edit known non-primary factors remain checkable",
            "preservation_prediction": "product of one minus unknown-class probability for pre-edit known non-primary factors",
            "factor_loss": "original class-weighted three-outcome cross-entropy on every train row",
            "checkpoint_selection": "fixed final epoch; no selection or confirmation labels read for optimization or checkpoint choice",
            "interpretation_limit": "Model-seed replication after inspecting seed 42; target interaction absent from training. Equal schedule and labels for A1/B0; same development population is not independent confirmation. Architecture attribution requires pressure-off control.",
        }
        write_json(output / "config.json", config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                       weight_decay=args.weight_decay)
        curves = []
        for epoch in range(1, args.epochs + 1):
            record = train_epoch(
                model, cache, statistics, probe, optimizer, device,
                epoch_seed=args.seed + 1000 * epoch,
                batch_rows=args.batch_rows,
                auxiliary_weight=args.auxiliary_weight,
                preservation_weight=preservation_weight,
                expected_support=expected_support)
            record["epoch"] = epoch
            curves.append(record)
            write_json(output / "training_curve.json", {"epochs": curves})
            write_json(output / "status.json", {
                "status": "running", "completed_epochs": epoch,
                "updated_at": datetime.now(timezone.utc).isoformat()})
            print(json.dumps({"epoch": epoch, "mean_factor_ce": record["mean_factor_ce"],
                              "mean_auxiliary_bce_on_conflictWith":
                              record["mean_auxiliary_bce_on_conflictWith"],
                              "mean_preservation_bce_on_repair_rows":
                              record["mean_preservation_bce_on_repair_rows"]}),
                  flush=True)
        checkpoint = {
            "epoch": args.epochs,
            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "config": config,
        }
        temporary = output / "final.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "final.pt")
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256(output / "config.json"),
            "training_curve_sha256": sha256(output / "training_curve.json"),
            "final_checkpoint_sha256": sha256(output / "final.pt"),
        })
        print(json.dumps({"status": "complete", "model": args.model,
                          "epochs": args.epochs}), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__,
                                            "error": str(error),
                                            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--support-audit", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--model", choices=("a1", "b0"), required=True)
    parser.add_argument("--variant", choices=("graph_only", "graph_plus_action"),
                        required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-rows", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--auxiliary-weight", type=float, default=0.5)
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
