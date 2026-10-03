#!/usr/bin/env python3
"""Finish seed 44 after removing the seed-42-only informative-count assertion."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


RUNTIME = Path(".runtime/factor-consequence-20260928")
OUTPUT = RUNTIME / "grouped_pressure_off_action_aux_eval_v1"
ARCHIVE = RUNTIME / "grouped_action_pathway_evaluation_recovery_v2"
ORIGINAL = RUNTIME / "evaluate_grouped_pressure_off_action_auxiliary_v1.py"
ORIGINAL_SHA256 = "47b3feaefc35fbcf302a8a4ad9f723e2efa7fa6e7ad3e1931c6520f2103bf11c"
REVISED = RUNTIME / "evaluate_grouped_pressure_off_action_auxiliary_v2.py"
REVISED_SHA256 = "3480682e1aba731e2993609570dd3649fd9c94ce45618da6c45e845b25364921"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location("revised_action_pathway_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def completed_record(module, root):
    status = module.read_json(root / "status.json")
    if status.get("status") != "complete":
        raise ValueError("Seed evaluation is incomplete")
    for name, expected in status.items():
        if name.endswith("_sha256") and digest(root / name[:-7]) != expected:
            raise ValueError("Completed seed artifact differs")
    paired = module.read_json(root / "paired_contrast.json")
    return {"status_sha256": digest(root / "status.json"),
            "paired_contrast_sha256": digest(root / "paired_contrast.json"),
            "primary_product_difference_in_differences": paired["forms"]["max_product"]["difference_in_differences"],
            "primary_product_direct_on_minus_off_action": paired["forms"]["max_product"]["direct_on_minus_off_action"]}


def run(args):
    repo = Path(args.repository_root).resolve()
    if repo != Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"):
        raise ValueError("Expected frozen H100 worktree")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != SOURCE_COMMIT:
        raise ValueError("Source checkout differs")
    for name, expected in ((ORIGINAL, ORIGINAL_SHA256), (REVISED, REVISED_SHA256)):
        if digest(repo / name) != expected:
            raise ValueError("Evaluation recovery source differs")
    module = load(repo / REVISED)
    output = repo / OUTPUT
    failed = module.read_json(output / "status.json")
    if failed.get("status") != "failed" or failed.get("error") != "Fixed mixed-repair event cohort differs":
        raise ValueError("Evaluation did not stop at the known count assertion")
    if subprocess.run(["tmux", "has-session", "-t", "=grouped-pressure-off-action-eval-h100"], capture_output=True).returncode == 0:
        raise RuntimeError("Original evaluator session is still live")
    retained = completed_record(module, output / "seed43")
    queue_path = repo / RUNTIME / "grouped_pressure_off_action_aux_v1/queue_h100_status.json"
    queue = module.read_json(queue_path)
    full_path = repo / RUNTIME / "grouped_action_aux_replication_v1_eval_v1/status.json"
    full = module.read_json(full_path)
    if queue.get("status") != "complete" or full.get("status") != "complete":
        raise ValueError("Scientific training/evaluation inputs are incomplete")
    partial = output / "seed44"
    expected_names = {f"{role}_{variant}_a1_off_rows.jsonl" for role in module.ROLES for variant in module.VARIANTS}
    if {path.name for path in partial.iterdir()} != expected_names:
        raise ValueError("Unexpected partial seed-44 output inventory")
    partial_hashes = {name: digest(partial / name) for name in expected_names}
    archive = repo / ARCHIVE
    if archive.exists():
        raise FileExistsError("Recovery already attempted; inspect its records")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "retained_seed": 43, "evaluation_seed": 44}), flush=True)
        return
    lock = (output / "recovery_v2.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    archive.mkdir()
    shutil.copy2(output / "status.json", archive / "failed_status.json")
    partial.rename(archive / "seed44_failed_outputs")
    module.write_json(archive / "manifest.json", {
        "stage": "seed44_informative_count_evaluation_recovery", "source_commit": SOURCE_COMMIT,
        "created_at": datetime.now(timezone.utc).isoformat(), "training_changed": False,
        "original_evaluation_source_sha256": ORIGINAL_SHA256,
        "revised_evaluation_source_sha256": REVISED_SHA256,
        "retained_seed43_status_sha256": retained["status_sha256"],
        "failed_status_sha256": digest(archive / "failed_status.json"),
        "partial_seed44_files": partial_hashes})
    completed = {"43": retained}
    module.write_json(output / "status.json", {"status": "recovering", "completed_seeds": completed,
        "recovery_manifest_sha256": digest(archive / "manifest.json")})
    try:
        os.chdir(repo)
        sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
        import torch
        torch.set_num_threads(2)
        sources = [
            ("event", "probe_grouped_event_repairability_head_v1.py", module.EVENT_SOURCE_SHA256),
            ("score", "probe_grouped_repairability_score_forms_v1.py", module.SCORE_SOURCE_SHA256),
            ("on", "evaluate_grouped_action_auxiliary_replication_v1.py", module.ON_EVALUATOR_SHA256),
            ("off", "train_grouped_pressure_off_action_auxiliary_v1.py", module.OFF_TRAINER_SHA256)]
        loaded = [module.load_source("recovery_" + name, repo / RUNTIME / filename, expected)
                  for name, filename, expected in sources]
        completed["44"] = module.evaluate_seed(Namespace(host="h100", draws=2000), 44,
            queue, repo, output, *loaded)
        for name, expected in partial_hashes.items():
            if digest(output / "seed44" / name) != expected:
                raise ValueError("Revised evaluation changed a saved seed-44 score row")
        if digest(output / "seed43/status.json") != retained["status_sha256"]:
            raise ValueError("Retained seed-43 evaluation changed")
        module.write_json(output / "status.json", {"status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(), "completed_seeds": completed,
            "pressure_off_queue_status_sha256": digest(queue_path),
            "full_on_evaluation_status_sha256": digest(full_path),
            "recovery_manifest_sha256": digest(archive / "manifest.json")})
        print(json.dumps({"status": "complete", "evaluated_seed": 44,
                          "retained_seed43": True, "saved_score_rows_unchanged": True}), flush=True)
    except Exception as error:
        module.write_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "recovery_manifest_sha256": digest(archive / "manifest.json")})
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())
