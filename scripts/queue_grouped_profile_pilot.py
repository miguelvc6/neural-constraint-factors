#!/usr/bin/env python3
"""Run the paired seed-42 grouped engineering pilot after the profile audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
CACHE = Path(".runtime/factor-consequence-20260928/grouped_profile_seed42_v1")
PILOT = Path(".runtime/factor-consequence-20260928/grouped_profile_pilot_seed42_v1")
RUNTIME = Path(".runtime/factor-consequence-20260928")
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
SOURCES = {
    "head": (RUNTIME / "train_factor_consequence_probe_grouped_v2.py",
             "cedaea901017cc682fac0416f58577e6c8e3b90f7cd24db89f4dc5b5a7978be0"),
    "joint": (RUNTIME / "train_joint_consequence_grouped_v2.py",
              "ece88193651b23207af0aa067681d3c5f76ad5ecae0318912305150301942c11"),
    "replay": (RUNTIME / "evaluate_grouped_joint_consequence_v2.py",
               "87ad4b453e06e1e0538957f084e31ac7096b5a95d836135c7d0071275953211a"),
    "compare": (RUNTIME / "compare_grouped_joint_replay.py",
                "d83d2165106ae2b8d0d3f14a1df2de7f3fb640d6aa68a68d71925f1f331e3344"),
}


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


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_sources(repo: Path, expected_commit: str) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                     text=True).strip()
    if commit != expected_commit:
        raise ValueError(f"Grouped checkout moved: {commit} != {expected_commit}")
    if sha256(repo / STUDY / "plan.json") != PLAN_SHA256:
        raise ValueError("Grouped parent plan changed")
    plan = read_json(repo / STUDY / "plan.json")
    if (plan.get("confirmation_rows_used") != 0 or plan.get("seeds") != [42, 43, 44]):
        raise ValueError("Grouped pilot parent roster changed")
    for name, (relative, expected) in SOURCES.items():
        if sha256(repo / relative) != expected:
            raise ValueError(f"Grouped pilot {name} source changed")


def profile_ready(repo: Path) -> tuple[bool, str, dict]:
    study = repo / STUDY
    profile = read_json(study / "grouped_profile_status.json")
    audit = read_json(study / "grouped_profile_audit_status.json")
    for label, state in (("profile", profile), ("audit", audit)):
        if state.get("status") == "failed":
            raise RuntimeError(f"Grouped {label} failed: {state.get('error')}")
    if profile.get("status") != "complete":
        if subprocess.run(["tmux", "has-session", "-t", "grouped-consequence-profile"],
                          capture_output=True).returncode:
            raise RuntimeError("Grouped profile watcher vanished before completion")
        return False, "waiting_for_profile", {}
    if audit.get("status") != "complete":
        if subprocess.run(["tmux", "has-session", "-t", "grouped-profile-audit"],
                          capture_output=True).returncode:
            raise RuntimeError("Grouped profile audit watcher vanished before completion")
        return False, "waiting_for_audit", {}
    support_path = repo / CACHE / "selection_support_audit.json"
    if sha256(support_path) != audit.get("audit_sha256"):
        raise ValueError("Grouped profile audit artifact differs from watcher receipt")
    support = read_json(support_path)
    if (support.get("status") != "complete" or
            support.get("val_summary_sha256") != profile["completed"]["val"]["summary_sha256"] or
            support.get("role_counts") != audit.get("role_counts") or
            support.get("rows") != audit.get("rows")):
        raise ValueError("Grouped profile audit and cache receipts disagree")
    event = support["by_role_and_primary_family"].get("selection_event", {}).get("conflictWith", {})
    if (event.get("rows", 0) < 1 or
            event.get("rows_with_primary_safe_unsafe_contrast", 0) < 1):
        raise ValueError("Grouped event profile lacks an informative primary candidate contrast")
    for split in ("train", "val"):
        path = repo / CACHE / split / "summary.json"
        if (sha256(path) != profile["completed"][split]["summary_sha256"] or
                read_json(path).get("status") != "complete"):
            raise ValueError(f"Grouped {split} cache differs from profile receipt")
    manifest = read_json(repo / CACHE / "manifest.json")
    parents = profile["parents"]
    for name in ("a1", "b0"):
        directory = Path(parents[f"{name}_run_directory"]).resolve()
        if not directory.is_relative_to(repo):
            raise ValueError(f"Grouped {name} parent lies outside checkout")
        if (sha256(directory / "checkpoint.pth") != parents[f"{name}_checkpoint_sha256"] or
                manifest["parents"][name]["checkpoint_sha256"] != parents[f"{name}_checkpoint_sha256"] or
                sha256(directory / "config.json") != manifest["parents"][name]["config_sha256"]):
            raise ValueError(f"Grouped {name} parent/cache hash differs")
    return True, "ready", {"parents": parents, "profile": profile, "audit": audit,
                            "support_sha256": audit["audit_sha256"]}


def complete_status(directory: Path, names: dict[str, str]) -> dict:
    status = read_json(directory / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Grouped pilot stage has no completion receipt: {directory}")
    for name, key in names.items():
        if sha256(directory / name) != status.get(key):
            raise ValueError(f"Grouped pilot artifact differs: {directory / name}")
    return {"status_sha256": sha256(directory / "status.json"),
            "artifacts": {name: sha256(directory / name) for name in names}}


def execute(repo: Path, root: Path, stage: str, command: list[str],
            receipt: dict, completed: dict) -> None:
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"{stage}.log"
    exit_path = logs / f"{stage}.exit"
    if log_path.exists() or exit_path.exists():
        raise FileExistsError(f"Grouped pilot stage already attempted: {stage}")
    write_json(root / "status.json", {"status": "running", "stage": stage,
                                      "completed": completed, "updated_at": now()})
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    with log_path.open("x") as stream:
        result = subprocess.run(command, cwd=repo, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT)
    exit_path.write_text(str(result.returncode) + "\n")
    if result.returncode:
        raise RuntimeError(f"Grouped pilot {stage} exited {result.returncode}: {log_path}")
    completed[stage] = {**receipt, "log_sha256": sha256(log_path),
                        "exit_sha256": sha256(exit_path), "argv": command}
    write_json(root / "status.json", {"status": "stage_complete", "stage": stage,
                                      "completed": completed, "updated_at": now()})


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    check_sources(repo, args.expected_commit)
    ready, reason, evidence = profile_ready(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "ready": ready,
                          "reason": reason, "plan_sha256": PLAN_SHA256},
                         sort_keys=True), flush=True)
        return
    root = repo / PILOT
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    completed: dict = {}
    write_json(root / "status.json", {"status": reason, "started_at": now()})
    started = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Grouped profile pilot prerequisite did not finish")
            time.sleep(args.poll_seconds)
            check_sources(repo, args.expected_commit)
            ready, reason, evidence = profile_ready(repo)
            write_json(root / "status.json", {"status": reason,
                                              "updated_at": now()})
        parents = evidence["parents"]
        python = str(repo / ".venv/bin/python")
        cache = str(repo / CACHE)
        source = str(repo)
        for model in ("a1", "b0"):
            head = root / f"head_{model}"
            command = [python, str(repo / SOURCES["head"][0]),
                       "--train-cache", cache, "--val-cache", cache,
                       "--output-dir", str(head), "--model", model,
                       "--seed", "42", "--device", "cuda", "--epochs", "8",
                       "--patience", "3", "--batch-rows", "16"]
            execute(repo, root, f"head_{model}", command,
                    {}, completed)
            completed[f"head_{model}"].update(complete_status(
                head, {"summary.json": "summary_sha256",
                       "best.pt": "best_checkpoint_sha256",
                       "validation_rows.jsonl": "validation_rows_sha256"}))
        for model in ("a1", "b0"):
            joint = root / f"joint_{model}"
            command = [python, str(repo / SOURCES["joint"][0]),
                       "--study-root", str(root), "--source-root", source,
                       "--train-cache-directory", cache,
                       "--val-cache-directory", cache,
                       "--head-directory", str(root / f"head_{model}"),
                       "--a1-parent-directory", parents["a1_run_directory"],
                       "--b0-parent-directory", parents["b0_run_directory"],
                       "--output-dir", str(joint), "--model", model,
                       "--train-per-family", "100", "--val-per-family", "32",
                       "--allow-capped-val", "--seed", "91427",
                       "--epochs", "2", "--consequence-only-epochs", "1",
                       "--imitation-weight", "0.1", "--batchnorm-mode", "frozen",
                       "--mask-std-at-or-below", "0.0001", "--device", "cuda"]
            execute(repo, root, f"joint_{model}", command,
                    {}, completed)
            completed[f"joint_{model}"].update(complete_status(
                joint, {"config.json": "config_sha256",
                        "best.pt": "best_checkpoint_sha256",
                        "learning_curve.json": "learning_curve_sha256",
                        "best_validation_rows.jsonl": "best_validation_rows_sha256"}))
        replay = root / "replay_all"
        command = [python, str(repo / SOURCES["replay"][0]),
                   "--source-root", source,
                   "--trainer-source", str(repo / SOURCES["joint"][0]),
                   "--a1-run-directory", str(root / "joint_a1"),
                   "--b0-run-directory", str(root / "joint_b0"),
                   "--a1-parent-directory", parents["a1_run_directory"],
                   "--b0-parent-directory", parents["b0_run_directory"],
                   "--a1-head-directory", str(root / "head_a1"),
                   "--b0-head-directory", str(root / "head_b0"),
                   "--train-cache-directory", cache,
                   "--val-cache-directory", cache,
                   "--output-dir", str(replay), "--validation-scope", "all",
                   "--device", "cuda"]
        execute(repo, root, "replay_all", command, {}, completed)
        completed["replay_all"].update(complete_status(
            replay, {name: name + "_sha256"
                     for name in ("provenance.json", "a1_metrics.json", "b0_metrics.json",
                                  "a1_by_role.json", "b0_by_role.json",
                                  "a1_rows.jsonl", "b0_rows.jsonl")}))
        comparison = replay / "paired_subject_analysis_v2.json"
        command = [python, str(repo / SOURCES["compare"][0]),
                   "--replay-directory", str(replay), "--source-root", source,
                   "--output", str(comparison), "--draws", "2000",
                   "--seed", "91427"]
        execute(repo, root, "compare", command, {}, completed)
        analysis = read_json(comparison)
        if analysis.get("status") != "complete":
            raise ValueError("Grouped profile pilot comparison incomplete")
        completed["compare"]["analysis_sha256"] = sha256(comparison)
        write_json(root / "status.json", {
            "status": "complete", "stage": "grouped_seed42_engineering_pilot",
            "source_sha256": sha256(Path(__file__).resolve()),
            "profile_audit_sha256": evidence["support_sha256"],
            "completed": completed, "completed_at": now(),
            "interpretation_limit": "Small grouped checkpoint-selection engineering pilot; confirmation remains sealed."})
    except Exception as error:
        write_json(root / "status.json", {"status": "failed", "stage": "grouped_seed42_engineering_pilot",
                                          "error_type": type(error).__name__,
                                          "error": str(error), "completed": completed,
                                          "updated_at": now()})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--expected-commit", required=True)
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid polling interval")
    return args


if __name__ == "__main__":
    run(parser())
