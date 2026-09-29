#!/usr/bin/env python3
"""Prepare one receipt-bound grouped development seed for the durable runner.

This is a plan generator, not a launcher. The small engineering pilot and
parent transfers must finish before a plan can be written. A separate explicit
recipe fixes the expensive training schedule after the pilot resource audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from verify_grouped_parent_config import effective_model_matches_plan


STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
RUNTIME = STUDY.parent
FULL = RUNTIME / "grouped_full_consequence_v1"
PILOT = RUNTIME / "grouped_profile_pilot_seed42_v1/status.json"
READINESS = RUNTIME / "grouped_full_readiness_v1.json"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
SOURCES = {
    "runner": Path("scripts/run_factor_consequence_pilot.py"),
    "cache": Path("scripts/build_factor_consequence_cache.py"),
    "head": RUNTIME / "train_factor_consequence_probe_grouped_v2.py",
    "joint": RUNTIME / "train_joint_consequence_grouped_v2.py",
    "replay": RUNTIME / "evaluate_grouped_joint_consequence_v2.py",
    "compare": RUNTIME / "compare_grouped_joint_replay.py",
    "config_helper": RUNTIME / "verify_grouped_parent_config.py",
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


def safe_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Expected contained relative path: {value}")
    return path


def check_recipe(recipe: dict) -> None:
    if (recipe.get("schema_version") != 1 or
            recipe.get("stage") != "grouped_full_equal_supervision_development" or
            recipe.get("source_commit") != SOURCE_COMMIT or
            recipe.get("parent_plan_sha256") != PARENT_PLAN_SHA256 or
            recipe.get("confirmation_rows_used") != 0 or
            set(recipe.get("source_sha256", {})) != set(SOURCES)):
        raise ValueError("Recipe is not the frozen grouped development contract")
    for key in ("pilot_status_sha256", "profile_audit_sha256",
                "readiness_audit_sha256"):
        if not isinstance(recipe.get(key), str) or not re.fullmatch(
                r"[0-9a-f]{64}", recipe[key]):
            raise ValueError(f"Missing frozen {key}")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in recipe["source_sha256"].values()):
        raise ValueError("Invalid frozen source SHA256")
    for key in ("cache_batch_size", "validator_workers", "head_epochs",
                "head_patience", "head_batch_rows", "joint_epochs",
                "consequence_only_epochs", "min_free_gib"):
        if type(recipe.get(key)) is not int or recipe[key] < 1:
            raise ValueError(f"Invalid recipe {key}")
    if (recipe["consequence_only_epochs"] >= recipe["joint_epochs"] or
            recipe["head_patience"] > recipe["head_epochs"] or
            recipe["min_free_gib"] < 40):
        raise ValueError("Invalid training schedule or disk reserve")
    if recipe.get("joint_imitation_weight") != 0.1:
        raise ValueError("Grouped equal-supervision anchor must be 0.1")


def check_gate(repo: Path, recipe: dict) -> None:
    path = repo / PILOT
    if sha256(path) != recipe["pilot_status_sha256"]:
        raise ValueError("Grouped pilot status differs from frozen recipe")
    pilot = read_json(path)
    if (pilot.get("status") != "complete" or
            pilot.get("profile_audit_sha256") != recipe["profile_audit_sha256"] or
            set(pilot.get("completed", {})) !=
            {"head_a1", "head_b0", "joint_a1", "joint_b0", "replay_all", "compare"}):
        raise ValueError("Grouped pilot/audit gate is not complete")
    readiness_path = repo / READINESS
    if sha256(readiness_path) != recipe["readiness_audit_sha256"]:
        raise ValueError("Grouped readiness audit differs from frozen recipe")
    readiness = read_json(readiness_path)
    if (readiness.get("status") != "ready_for_recipe" or
            readiness.get("parent_plan_sha256") != PARENT_PLAN_SHA256 or
            readiness.get("pilot_status_sha256") != recipe["pilot_status_sha256"] or
            readiness.get("profile_audit_sha256") != recipe["profile_audit_sha256"] or
            readiness.get("stability_flags") != {"a1": True, "b0": True} or
            readiness.get("storage_projection", {}).get("one_seed_fits_estimate") is not True):
        raise ValueError("Grouped readiness audit does not authorize a full recipe")


def check_parent(repo: Path, plan: dict, seed: int, arm: str, host: str) -> tuple[Path, dict, Path]:
    key = f"{arm.upper()}:{seed}"
    expected_initial_host = "h100" if arm == "a1" else "a30"
    if plan["runs"][key].get("host_initial_assignment") != expected_initial_host:
        raise ValueError(f"Parent initial host differs: {key}")
    run_relative = safe_relative(plan["runs"][key]["config"]).parent
    if not run_relative.parts or run_relative.parts[0] != "models":
        raise ValueError(f"Unsafe parent run path: {key}")
    run = repo / run_relative
    receipt_path = run / "training_complete.json"
    receipt = read_json(receipt_path)
    if (receipt.get("status") != "complete" or
            set(receipt.get("artifacts", {})) !=
            {"checkpoint.pth", "config.json", "training_history.json"}):
        raise ValueError(f"Parent is incomplete: {key}")
    for name, item in receipt["artifacts"].items():
        path = run / name
        if (path.is_symlink() or not path.is_file() or
                path.stat().st_size != item["size_bytes"] or
                sha256(path) != item["sha256"]):
            raise ValueError(f"Parent artifact differs: {key}/{name}")
    config = read_json(run / "config.json")
    protocol = config.get("comparison_protocol", {})
    identity_path = repo / "data/interim" / plan["variant"] / "identity_contract.json"
    if (sha256(identity_path) != plan["identity_contract_sha256"] or
            config.get("identity_contract") != read_json(identity_path)):
        raise ValueError(f"Parent grouped identity differs: {key}")
    prepared = read_json(repo / STUDY / "prepared_manifest.json")
    snapshot = prepared["configs"][key]
    snapshot_path = repo / safe_relative(snapshot["snapshot"])
    if (prepared.get("plan_sha256") != PARENT_PLAN_SHA256 or
            snapshot.get("sha256") != plan["runs"][key]["sha256"] or
            sha256(snapshot_path) != snapshot["sha256"]):
        raise ValueError(f"Parent prepared configuration differs: {key}")
    initial = read_json(snapshot_path)
    if (protocol.get("system") != arm.upper() or protocol.get("seed") != seed or
            protocol.get("confirmation_rows_used") != 0 or
            protocol != initial["comparison_protocol"] or
            config.get("training_config") != initial["training_config"] or
            not effective_model_matches_plan(repo, initial["model_config"],
                                             config.get("model_config", {}),
                                             arm.upper())):
        raise ValueError(f"Parent protocol differs: {key}")
    exit_path = repo / STUDY / f"{arm}_seed{seed}.exit"
    log_path = repo / STUDY / f"{arm}_seed{seed}.log"
    if (exit_path.read_text().strip() != "0" or
            log_path.is_symlink() or not log_path.is_file()):
        raise ValueError(f"Parent exit/log differs: {key}")
    if (host == "a30" and arm == "a1"):
        transfer = repo / STUDY / f"collection_a1_seed{seed}.json"
    elif host == "h100" and arm == "b0":
        transfer = repo / STUDY / f"b0_import_seed{seed}.json"
    else:
        transfer = receipt_path
    transfer_receipt = read_json(transfer)
    if (transfer_receipt.get("status") not in {"verified", "complete"} or
            transfer_receipt.get("checkpoint_sha256",
                                 receipt["artifacts"]["checkpoint.pth"]["sha256"]) !=
            receipt["artifacts"]["checkpoint.pth"]["sha256"] or
            transfer_receipt.get("plan_sha256", PARENT_PLAN_SHA256) !=
            PARENT_PLAN_SHA256):
        raise ValueError(f"Parent transfer receipt differs: {key}")
    if host == "a30" and arm == "a1":
        manifest = repo / STUDY / f"a1_seed{seed}_export_manifest.json"
        if transfer_receipt.get("manifest_sha256") != sha256(manifest):
            raise ValueError(f"A1 export manifest differs: {key}")
    if host == "h100" and arm == "b0":
        if transfer_receipt.get("training_receipt_sha256") != sha256(receipt_path):
            raise ValueError(f"B0 import completion receipt differs: {key}")
    return run_relative, receipt, transfer.relative_to(repo)


def build_jobs(repo: Path, seed: int, runs: dict[str, Path],
               recipe: dict) -> list[dict]:
    root = FULL / f"seed{seed}"
    train = root / "cache_train"
    val = root / "cache_val"
    a1, b0 = runs["a1"], runs["b0"]
    joint_seed = 91427 + seed - 42
    python = ".venv/bin/python"
    jobs = []
    def add(job_id: str, argv: list[str], artifacts: list[Path]) -> None:
        jobs.append({"id": job_id, "kind": "command", "argv": argv,
                     "expected_artifacts": [str(path) for path in artifacts]})
    for split, output, count, sample_seed in (
            ("train", train, 1000, 20260928),
            ("val", val, 1_000_000, 91427)):
        add(f"cache_{split}", [python, str(SOURCES["cache"]),
            "--repository-root", str(repo),
            "--a1-run-directory", str(repo / a1),
            "--b0-run-directory", str(repo / b0),
            "--output-dir", str(repo / output), "--split", split,
            "--per-family", str(count), "--seed", str(sample_seed),
            "--chunk-size", "128",
            "--batch-size", str(recipe["cache_batch_size"]),
            "--validator-workers", str(recipe["validator_workers"]),
            "--device", "cuda", "--precision", "bf16"],
            [output / split / "summary.json", output / "manifest.json"])
    for arm in ("a1", "b0"):
        head = root / f"head_{arm}"
        add(f"head_{arm}", [python, str(SOURCES["head"]),
            "--train-cache", str(repo / train), "--val-cache", str(repo / val),
            "--output-dir", str(repo / head), "--model", arm,
            "--seed", str(seed), "--device", "cuda",
            "--epochs", str(recipe["head_epochs"]),
            "--patience", str(recipe["head_patience"]),
            "--batch-rows", str(recipe["head_batch_rows"])],
            [head / "status.json", head / "summary.json", head / "best.pt"])
    for arm in ("a1", "b0"):
        joint = root / f"joint_{arm}"
        add(f"joint_{arm}", [python, str(SOURCES["joint"]),
            "--study-root", str(repo / root), "--source-root", str(repo),
            "--train-cache-directory", str(repo / train),
            "--val-cache-directory", str(repo / val),
            "--head-directory", str(repo / root / f"head_{arm}"),
            "--a1-parent-directory", str(repo / a1),
            "--b0-parent-directory", str(repo / b0),
            "--output-dir", str(repo / joint), "--model", arm,
            "--train-per-family", "1000", "--val-per-family", "128",
            "--allow-capped-val", "--seed", str(joint_seed),
            "--epochs", str(recipe["joint_epochs"]),
            "--consequence-only-epochs", str(recipe["consequence_only_epochs"]),
            "--imitation-weight", "0.1", "--batchnorm-mode", "frozen",
            "--mask-std-at-or-below", "0.0001", "--device", "cuda"],
            [joint / "status.json", joint / "config.json",
             joint / "best.pt", joint / "learning_curve.json"])
    replay = root / "replay_all"
    add("replay_all", [python, str(SOURCES["replay"]),
        "--source-root", str(repo),
        "--trainer-source", str(repo / SOURCES["joint"]),
        "--a1-run-directory", str(repo / root / "joint_a1"),
        "--b0-run-directory", str(repo / root / "joint_b0"),
        "--a1-parent-directory", str(repo / a1),
        "--b0-parent-directory", str(repo / b0),
        "--a1-head-directory", str(repo / root / "head_a1"),
        "--b0-head-directory", str(repo / root / "head_b0"),
        "--train-cache-directory", str(repo / train),
        "--val-cache-directory", str(repo / val),
        "--output-dir", str(repo / replay),
        "--validation-scope", "all", "--device", "cuda"],
        [replay / "status.json", replay / "provenance.json",
         replay / "a1_rows.jsonl", replay / "b0_rows.jsonl"])
    comparison = replay / "paired_subject_analysis_v2.json"
    add("compare", [python, str(SOURCES["compare"]),
        "--replay-directory", str(repo / replay),
        "--source-root", str(repo), "--output", str(repo / comparison),
        "--draws", "2000", "--seed", "91427"], [comparison])
    return jobs


def prepare(repo: Path, seed: int, host: str, recipe_path: Path) -> dict:
    recipe = read_json(recipe_path)
    check_recipe(recipe)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Grouped training checkout moved")
    plan_path = repo / STUDY / "plan.json"
    if sha256(plan_path) != PARENT_PLAN_SHA256:
        raise ValueError("Frozen grouped parent plan changed")
    plan = read_json(plan_path)
    if (plan.get("confirmation_rows_used") != 0 or
            plan.get("seeds") != [42, 43, 44] or seed not in plan["seeds"]):
        raise ValueError("Grouped development seed or confirmation scope differs")
    if host not in {"a30", "h100"}:
        raise ValueError("Unknown grouped GPU host")
    check_gate(repo, recipe)
    for name, relative in SOURCES.items():
        if sha256(repo / relative) != recipe["source_sha256"][name]:
            raise ValueError(f"Grouped full source differs: {name}")
    parents = {arm: check_parent(repo, plan, seed, arm, host)
               for arm in ("a1", "b0")}
    free = shutil.disk_usage(repo).free
    if free < recipe["min_free_gib"] * 1024 ** 3:
        raise ValueError("Insufficient free disk for full grouped seed")
    sources = {str(relative): recipe["source_sha256"][name]
               for name, relative in SOURCES.items()}
    sources[str(STUDY / "plan.json")] = PARENT_PLAN_SHA256
    sources[str(PILOT)] = recipe["pilot_status_sha256"]
    sources[str(READINESS)] = recipe["readiness_audit_sha256"]
    for arm in ("a1", "b0"):
        sources[str(parents[arm][2])] = sha256(repo / parents[arm][2])
    recipe_relative = recipe_path.relative_to(repo)
    sources[str(recipe_relative)] = sha256(recipe_path)
    return {
        "campaign_id": f"grouped-full-{seed}-{sha256(recipe_path)[:12]}",
        "host": f"{host}-seed{seed}",
        "source_commit": SOURCE_COMMIT,
        "source_files": sources,
        "runtime_dir": str(FULL / "runner"),
        "min_free_gib": recipe["min_free_gib"],
        "parent_checkpoint_sha256": {
            arm: parents[arm][1]["artifacts"]["checkpoint.pth"]["sha256"]
            for arm in ("a1", "b0")},
        "research_scope": "grouped checkpoint-selection development; confirmation sealed",
        "jobs": build_jobs(repo, seed,
                           {arm: parents[arm][0] for arm in ("a1", "b0")},
                           recipe),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--host", choices=("a30", "h100"), required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    recipe = Path(args.recipe).resolve()
    output = Path(args.output).resolve()
    if not recipe.is_relative_to(repo) or not output.is_relative_to(repo):
        raise ValueError("Recipe and output must lie inside the isolated checkout")
    plan = prepare(repo, args.seed, args.host, recipe)
    if not args.preflight_only:
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(plan, sort_keys=True, indent=2,
                                     allow_nan=False) + "\n")
    print(json.dumps({"status": "preflight_ok" if args.preflight_only else "prepared",
                      "seed": args.seed, "host": args.host,
                      "jobs": [job["id"] for job in plan["jobs"]],
                      "parent_checkpoint_sha256": plan["parent_checkpoint_sha256"]},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
