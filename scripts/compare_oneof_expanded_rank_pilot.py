#!/usr/bin/env python3
"""Verify and pair the matched expanded-oneOf warm-start pilot outputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random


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


def keyed(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = str(row["identity"]["source_key"])
        if key in result:
            raise ValueError(f"Duplicate source identity: {key}")
        result[key] = row
    return result


def read_run(directory: Path) -> dict:
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError(f"Pilot incomplete: {directory}: {status}")
    config = json.loads((directory / "config.json").read_text())
    epochs = int(status["epochs"])
    for name, key in (("config.json", "config_sha256"),
                      (f"epoch{epochs}.pt", "final_checkpoint_sha256"),
                      ("learning_curve.json", "learning_curve_sha256"),
                      (f"validation_rows_epoch{epochs}.jsonl", "final_validation_rows_sha256")):
        if sha256(directory / name) != status[key]:
            raise ValueError(f"Pilot hash mismatch: {directory / name}")
    curve = json.loads((directory / "learning_curve.json").read_text())
    if len(curve) != epochs or [record["epoch"] for record in curve] != list(range(1, epochs + 1)):
        raise ValueError("Pilot epoch sequence differs")
    baseline = json.loads((directory / "baseline_validation.json").read_text())
    baseline_rows = keyed(json.loads((directory / "baseline_validation_rows.json").read_text()))
    with (directory / f"validation_rows_epoch{epochs}.jsonl").open() as stream:
        final_rows = keyed([json.loads(line) for line in stream])
    if len(baseline_rows) != config["val_rows"] or set(baseline_rows) != set(final_rows):
        raise ValueError("Pilot baseline/final validation identities differ")
    return {"status": status, "config": config, "curve": curve,
            "baseline": baseline, "baseline_rows": baseline_rows,
            "final_rows": final_rows}


def assert_matched(a1: dict, b0: dict) -> list[str]:
    ac, bc = a1["config"], b0["config"]
    for key in ("stage", "source_sha256", "trainer_source_sha256",
                "policy_source_sha256", "replay_source_sha256",
                "cache_provenance", "train_extension", "val_extension",
                "selected_val_receipt", "train_rows", "val_rows", "loss",
                "checkpoint_rule"):
        if ac[key] != bc[key]:
            raise ValueError(f"Matched protocol differs: {key}")
    for key in ("train_limit", "val_limit", "epochs", "batch_graphs",
                "backbone_lr", "head_lr", "weight_decay", "contrast_weight",
                "listwise_weight", "imitation_weight", "temperature", "seed"):
        if ac["args"][key] != bc["args"][key]:
            raise ValueError(f"Matched argument differs: {key}")
    if ac["args"]["model"] != "a1" or bc["args"]["model"] != "b0":
        raise ValueError("A1/B0 model identities differ")
    if ac["train_rows"] != 1000 or ac["val_rows"] != 96:
        raise ValueError("Comparison requires the full 1000/96 pilot")
    for stage in ("baseline_rows", "final_rows"):
        ar, br = a1[stage], b0[stage]
        if set(ar) != set(br):
            raise ValueError(f"Paired {stage} identities differ")
        for key in ar:
            if ar[key]["identity"] != br[key]["identity"]:
                raise ValueError(f"Paired {stage} row differs: {key}")
    return sorted(a1["final_rows"])


def compact(rows: dict[str, dict], keys: list[str]) -> dict:
    selected = [rows[key]["selection"]["replacement"] for key in keys]
    count = len(selected)
    if not count:
        raise ValueError("Empty comparison sample")
    checks = sum(int(row["pre_checkable"]) for row in selected)
    secondary = sum(int(row["secondary_eligible"]) for row in selected)
    return {"rows": count,
            "primary_fixes": sum(int(row["primary_fix"]) for row in selected),
            "safe_structural_fixes": sum(int(row["safe_structural_fix"]) for row in selected),
            "structural_replacements": sum(int(row["structural_replacement"]) for row in selected),
            "eppf": sum(int(row["eppf"]) for row in selected),
            "lost_checkable": sum(int(row["lost_checkable"]) for row in selected),
            "pre_checkable": checks,
            "checkability_loss_rate": sum(int(row["lost_checkable"]) for row in selected) / checks if checks else None,
            "secondary_regressions": sum(int(row["secondary_regressions"]) for row in selected),
            "secondary_eligible": secondary,
            "secondary_regression_rate": sum(int(row["secondary_regressions"]) for row in selected) / secondary if secondary else None,
            "mean_risk": sum(float(row["risk"]) for row in selected) / count,
            "mean_regret": sum(float(row["regret"]) for row in selected) / count}


def interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[max(0, math.floor(0.025 * (len(ordered) - 1)))],
            ordered[min(len(ordered) - 1, math.ceil(0.975 * (len(ordered) - 1)))]]


def bootstrap(a1: dict, b0: dict, keys: list[str], draws: int, seed: int) -> dict:
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    rng = random.Random(seed)
    metrics = ("primary_fixes", "safe_structural_fixes", "checkability_loss_rate",
               "secondary_regression_rate", "mean_risk", "mean_regret")
    samples = {name: [] for name in metrics}
    observed_a = compact(a1["final_rows"], keys)
    observed_b = compact(b0["final_rows"], keys)
    for _ in range(draws):
        picked = [rng.choice(keys) for _ in keys]
        am = compact(a1["final_rows"], picked)
        bm = compact(b0["final_rows"], picked)
        for name in metrics:
            if am[name] is not None and bm[name] is not None:
                samples[name].append(am[name] - bm[name])
    return {name: {"a1_minus_b0": observed_a[name] - observed_b[name]
                   if observed_a[name] is not None and observed_b[name] is not None else None,
                   "paired_bootstrap_ci95": interval(samples[name]) if samples[name] else None,
                   "valid_draws": len(samples[name])}
            for name in metrics}


def run(args) -> None:
    a1_dir, b0_dir = Path(args.a1_dir).resolve(), Path(args.b0_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite paired pilot analysis: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        a1, b0 = read_run(a1_dir), read_run(b0_dir)
        keys = assert_matched(a1, b0)
        summary = {"stage": "paired_expanded_oneof_rank_pilot_development_analysis",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "interpretation_limit": "Warm-started parents and inspected development validation; this is not an architectural or fresh-test claim. New object factual truth is unverified.",
                   "a1_status_sha256": sha256(a1_dir / "status.json"),
                   "b0_status_sha256": sha256(b0_dir / "status.json"),
                   "paired_source_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                   "bootstrap": {"method": "paired source-row resampling", "draws": args.draws,
                                 "seed": args.seed},
                   "results": {kind: {
                       "baseline": compact(run["baseline_rows"], keys),
                       "final": compact(run["final_rows"], keys),
                       "macro_nll": {"baseline": run["baseline"]["classification"]["macro_family"]["nll"],
                                     "final": run["curve"][-1]["validation"]["classification"]["macro_family"]["nll"]},
                       "learning_curve": run["curve"]}
                       for kind, run in (("a1", a1), ("b0", b0))},
                   "paired": bootstrap(a1, b0, keys, args.draws, args.seed),
                   "same_final_candidate_choice": sum(
                       a1["final_rows"][key]["selection"]["replacement"]["candidate_index"]
                       == b0["final_rows"][key]["selection"]["replacement"]["candidate_index"]
                       for key in keys)}
        atomic_json(output / "comparison.json", summary)
        atomic_json(output / "status.json", {"status": "complete",
                                             "comparison_sha256": sha256(output / "comparison.json"),
                                             "completed_at": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"status": "complete", "rows": len(keys),
                          "a1_fixes": summary["results"]["a1"]["final"]["primary_fixes"],
                          "b0_fixes": summary["results"]["b0"]["final"]["primary_fixes"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a1-dir", required=True)
    p.add_argument("--b0-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--seed", type=int, default=91427)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
