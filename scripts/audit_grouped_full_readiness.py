#!/usr/bin/env python3
"""Measure grouped pilot integrity, stability and capacity before full seeds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess


RUNTIME = Path(".runtime/factor-consequence-20260928")
STUDY = RUNTIME / "grouped_parent_plan_v1"
CACHE = RUNTIME / "grouped_profile_seed42_v1"
PILOT = RUNTIME / "grouped_profile_pilot_seed42_v1"
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PILOT_SOURCE_SHA256 = "2429900e22a5efb1c7422a73155db9d94435c2d17fd858807e4b032be7dbd226"
STAGES = ("head_a1", "head_b0", "joint_a1", "joint_b0", "replay_all", "compare")
FULL_ROWS = {"train": 10_000, "val": 15_659}
GIB = 1024 ** 3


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


def nll(payload: dict) -> float:
    value = float(payload["classification"]["macro_family"]["nll"])
    if not math.isfinite(value) or value < 0:
        raise ValueError("Grouped pilot has invalid macro-family NLL")
    return value


def finite_numbers(value) -> bool:
    if isinstance(value, dict):
        return all(finite_numbers(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_numbers(item) for item in value)
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return math.isfinite(value)
    return True


def completed_cache(repo: Path, split: str, profile: dict) -> dict:
    directory = repo / CACHE / split
    summary_path = directory / "summary.json"
    summary = read_json(summary_path)
    if (summary.get("status") != "complete" or
            summary.get("split") != split or
            sha256(summary_path) != profile["completed"][split]["summary_sha256"]):
        raise ValueError(f"Grouped {split} profile summary differs")
    rows = 0
    bytes_total = 0
    for item in summary["chunks"]:
        path = directory / item["path"]
        receipt = read_json(path.with_suffix(".json"))
        if (receipt.get("sha256") != item["sha256"] or
                sha256(path) != item["sha256"] or
                path.stat().st_size != receipt["bytes"] or
                item["rows"] != receipt["end"] - receipt["begin"]):
            raise ValueError(f"Grouped {split} profile chunk differs: {path}")
        rows += item["rows"]
        bytes_total += path.stat().st_size
    if rows != summary["rows"] or rows != profile["completed"][split]["rows"]:
        raise ValueError(f"Grouped {split} profile row counts differ")
    return {"rows": rows, "chunk_bytes": bytes_total,
            "bytes_per_row": bytes_total / rows,
            "extraction_seconds": summary.get("elapsed_seconds_this_invocation"),
            "summary_sha256": sha256(summary_path)}


def completed_training(repo: Path, pilot: dict, arm: str) -> dict:
    head = repo / PILOT / f"head_{arm}"
    joint = repo / PILOT / f"joint_{arm}"
    for stage, directory in ((f"head_{arm}", head), (f"joint_{arm}", joint)):
        status_path = directory / "status.json"
        status = read_json(status_path)
        if (status.get("status") != "complete" or
                pilot["completed"][stage]["status_sha256"] != sha256(status_path) or
                sha256(directory / "best.pt") != status["best_checkpoint_sha256"]):
            raise ValueError(f"Grouped pilot {stage} completion differs")
    baseline = nll(read_json(joint / "baseline_validation.json"))
    curve = json.loads((joint / "learning_curve.json").read_text())
    if not isinstance(curve, list) or len(curve) != 2:
        raise ValueError(f"Grouped pilot {arm} has incomplete joint curve")
    nlls = [nll(item["validation"]) for item in curve]
    if not finite_numbers(curve):
        raise ValueError(f"Grouped pilot {arm} has nonfinite learning history")
    gradients = read_json(joint / "first_graph_gradients.json")
    if not finite_numbers(gradients):
        raise ValueError(f"Grouped pilot {arm} has nonfinite gradients")
    required = ("head", "proposal_all", "factor_executors") if arm == "a1" else (
        "head", "proposal_all")
    if any(float(gradients.get(name, 0)) <= 0 for name in required):
        raise ValueError(f"Grouped pilot {arm} lost an expected gradient path")
    best = min(nlls)
    return {"baseline_macro_nll": baseline,
            "joint_epoch_macro_nll": nlls,
            "best_joint_macro_nll": best,
            "best_vs_baseline_ratio": best / baseline if baseline > 0 else None,
            "gradient_norms_first_graph": gradients,
            "head_elapsed_seconds": read_json(head / "status.json").get("elapsed_seconds"),
            "joint_elapsed_seconds": read_json(joint / "status.json").get("elapsed_seconds"),
            "head_checkpoint_sha256": sha256(head / "best.pt"),
            "joint_checkpoint_sha256": sha256(joint / "best.pt")}


def audit(repo: Path, *, disk_free_bytes: int | None = None) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / STUDY / "plan.json") != PLAN_SHA256:
        raise ValueError("Grouped pilot source or parent plan moved")
    parent_plan = read_json(repo / STUDY / "plan.json")
    if parent_plan.get("confirmation_rows_used") != 0:
        raise ValueError("Grouped pilot crossed confirmation boundary")
    if sha256(repo / RUNTIME / "queue_grouped_profile_pilot.py") != PILOT_SOURCE_SHA256:
        raise ValueError("Grouped pilot queue source changed")
    profile = read_json(repo / STUDY / "grouped_profile_status.json")
    selection_audit = read_json(repo / STUDY / "grouped_profile_audit_status.json")
    pilot = read_json(repo / PILOT / "status.json")
    for label, item in (("profile", profile), ("selection_audit", selection_audit),
                        ("pilot", pilot)):
        if item.get("status") == "failed":
            raise RuntimeError(f"Grouped {label} failed: {item}")
    if any(item.get("status") != "complete"
           for item in (profile, selection_audit, pilot)):
        return {"status": "waiting", "profile": profile.get("status"),
                "selection_audit": selection_audit.get("status"),
                "pilot": pilot.get("status")}
    if (pilot.get("profile_audit_sha256") != selection_audit.get("audit_sha256") or
            set(pilot.get("completed", {})) != set(STAGES)):
        raise ValueError("Grouped pilot stage roster or selection audit differs")
    support_path = repo / CACHE / "selection_support_audit.json"
    support = read_json(support_path)
    event = support["by_role_and_primary_family"].get(
        "selection_event", {}).get("conflictWith", {})
    if (sha256(support_path) != selection_audit["audit_sha256"] or
            support.get("status") != "complete" or
            event.get("rows_with_primary_safe_unsafe_contrast", 0) < 1):
        raise ValueError("Grouped event profile lacks verified informative support")
    caches = {split: completed_cache(repo, split, profile)
              for split in ("train", "val")}
    models = {arm: completed_training(repo, pilot, arm)
              for arm in ("a1", "b0")}
    replay = repo / PILOT / "replay_all"
    replay_status = read_json(replay / "status.json")
    provenance = read_json(replay / "provenance.json")
    comparison_path = replay / "paired_subject_analysis_v2.json"
    comparison = read_json(comparison_path)
    if (replay_status.get("status") != "complete" or
            provenance.get("validation_scope") != "all" or
            provenance.get("rows_per_model") != caches["val"]["rows"] or
            comparison.get("status") != "complete" or
            comparison.get("replay_status_sha256") != sha256(replay / "status.json") or
            comparison.get("replay_provenance_sha256") != sha256(replay / "provenance.json") or
            comparison.get("analyses", {}).get("all", {}).get("rows") != caches["val"]["rows"]):
        raise ValueError("Grouped pilot replay or comparison is incomplete")
    projection = sum(caches[split]["bytes_per_row"] * FULL_ROWS[split]
                     for split in FULL_ROWS)
    free = disk_free_bytes if disk_free_bytes is not None else shutil.disk_usage(repo).free
    reserve = 40 * GIB
    margin = 1.5
    stability_flags = {
        arm: (models[arm]["best_vs_baseline_ratio"] is not None and
              models[arm]["best_vs_baseline_ratio"] <= 1.5)
        for arm in ("a1", "b0")}
    return {
        "status": "ready_for_recipe" if all(stability_flags.values())
        else "needs_training_stability_review",
        "stage": "grouped_full_development_readiness_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve()),
        "parent_plan_sha256": PLAN_SHA256,
        "pilot_status_sha256": sha256(repo / PILOT / "status.json"),
        "profile_audit_sha256": selection_audit["audit_sha256"],
        "profile": caches,
        "pilot_models": models,
        "pilot_comparison_sha256": sha256(comparison_path),
        "event_support": {
            "rows": event["rows"],
            "primary_safe_unsafe_contrast_rows":
                event["rows_with_primary_safe_unsafe_contrast"]},
        "stability_flags": stability_flags,
        "storage_projection": {
            "measured_chunk_bytes_per_row": {
                split: caches[split]["bytes_per_row"] for split in FULL_ROWS},
            "projected_one_seed_cache_gib": projection / GIB,
            "one_seed_with_1_5x_margin_gib": projection * margin / GIB,
            "free_gib": free / GIB, "reserve_gib": reserve / GIB,
            "one_seed_fits_estimate": projection * margin + reserve <= free,
            "two_seeds_fit_estimate": projection * margin * 2 + reserve <= free,
            "limitation": "Linear cache-size extrapolation from 100 rows/family; recheck actual disk and GPU fit before each full seed."},
        "interpretation_limit": "Operational development gate on a small profile and two-epoch pilot. No grouped confirmation outcomes were opened.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    output = Path(args.output).resolve()
    if not output.is_relative_to(repo):
        raise ValueError("Grouped readiness output must remain inside checkout")
    result = audit(repo)
    if not args.preflight_only:
        if result["status"] == "waiting":
            raise RuntimeError("Grouped pilot is not ready for the full campaign audit")
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, sort_keys=True, indent=2,
                                     allow_nan=False) + "\n")
    print(json.dumps(result if args.preflight_only else {
        "status": result["status"], "output": str(output),
        "one_seed_fits_estimate":
            result["storage_projection"]["one_seed_fits_estimate"]},
        sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
