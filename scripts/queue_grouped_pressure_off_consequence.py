#!/usr/bin/env python3
"""Queue matched pressure-off A1 consequence runs after both primary GPU gates.

A30 owns seed 42 after direct parent transfer. H100 owns seeds 43 and 44.
Each seed reuses the exact pressure-on candidate pool and symbolic labels,
re-extracts pressure-off features, trains a new head and joint model, replays
all grouped selection rows, and computes a subject-paired on/off comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


REPOS = {
    "a30": Path("/home/mvazquez/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
    "h100": Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree"),
}
SEEDS = {"a30": (42,), "h100": (43, 44)}
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
OFF_PLAN_SHA256 = "8e161b8788582ea8aa0926d410d1262fa02123d41872ea037ba66c5bce17bae9"
RUNTIME = Path(".runtime/factor-consequence-20260928")
FULL = RUNTIME / "grouped_full_consequence_v1"
OFF = RUNTIME / "grouped_pressure_off_consequence_v1"
PARENT_PLAN = RUNTIME / "grouped_parent_plan_v1/plan.json"
OFF_PLAN = RUNTIME / "grouped_pressure_off_parent_plan_v2/plan.json"
OFF_PREP_A30 = RUNTIME / "incoming_h100_pressure_off_prep_v2/plan.json"
RECIPE = FULL / "recipe_v1.json"
TRANSFER_IMPORT = RUNTIME / "grouped_pressure_off_parent_transfer_v1/import_status.json"
OFF_PARENT_QUEUE = RUNTIME / "grouped_pressure_off_parent_plan_v2/pressure_off_queue_status_v1.json"
SOURCE_SHA256 = {
    Path("scripts/run_factor_consequence_pilot.py"): "a51c9572bffb328686977034d5e04472c8f6f315b5cb304eec0562b3040d26e8",
    Path("scripts/build_factor_consequence_cache.py"): "fbcc4c16745d386ad13911952f45a85c170c7c99fa2401efe37a7a807c300861",
    RUNTIME / "train_factor_consequence_probe_grouped_v2.py": "cedaea901017cc682fac0416f58577e6c8e3b90f7cd24db89f4dc5b5a7978be0",
    RUNTIME / "recode_grouped_pressure_off_cache_v1.py": "4e83b00c10081e7b3ae9a3be61b3f5685c96346b3a51c16b12b1e786c8a80da6",
    RUNTIME / "train_joint_consequence_pressure_off_parent_v1.py": "2189a6d08a684bdc4fe71457175c9aef0020f7cea1adae051092896837c9b045",
    RUNTIME / "evaluate_grouped_pressure_off_a1_v1.py": "d681f449339f7721d99691236cb4d5598ab2ad07281ef5373f3a378ce0cd1915",
    RUNTIME / "compare_grouped_pressure_control_v1.py": "5a635f0ba851f748844e8637f0fd7a6d546569eb130d2dfb6077f78a2fb74e67",
    RUNTIME / "evaluate_grouped_joint_consequence_v2.py": "87ad4b453e06e1e0538957f084e31ac7096b5a95d836135c7d0071275953211a",
    RUNTIME / "compare_grouped_joint_replay.py": "d83d2165106ae2b8d0d3f14a1df2de7f3fb640d6aa68a68d71925f1f331e3344",
    RUNTIME / "transfer_grouped_pressure_off_parent_v1.py": "931d48d0e59665fd0805740bab44718b6d62dc2ad4807ca5b79ecb84a5a1fad4",
}
JOB_NAMES = ("recode_train", "recode_val", "head_a1", "joint_a1", "replay_a1", "compare")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                   allow_nan=False) + "\n")
    temporary.replace(path)


def has_session(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name],
                          capture_output=True).returncode == 0


def check_sources(repo: Path, host: str) -> None:
    if repo != REPOS[host]:
        raise ValueError("Pressure-off consequence queue is on the wrong VM")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    plan = repo / (OFF_PLAN if host == "h100" else OFF_PREP_A30)
    if (commit != SOURCE_COMMIT or sha256(repo / PARENT_PLAN) != PARENT_PLAN_SHA256 or
            sha256(plan) != OFF_PLAN_SHA256):
        raise ValueError("Pressure-off queue checkout or parent plans differ")
    for path, expected in SOURCE_SHA256.items():
        if sha256(repo / path) != expected:
            raise ValueError(f"Pressure-off consequence source differs: {path}")


def ready(repo: Path, host: str) -> tuple[bool, str]:
    main_path = repo / FULL / f"release_{host}_status_v1.json"
    main = read_json(main_path)
    if main.get("status") == "failed":
        raise RuntimeError(f"Primary {host} grouped campaign failed: {main}")
    if main.get("status") != "complete":
        if not has_session(f"grouped-full-{host}-release"):
            raise RuntimeError(f"Primary {host} grouped release session missing")
        return False, "waiting_for_primary_release"
    dependent_path = repo / (OFF_PARENT_QUEUE if host == "h100" else TRANSFER_IMPORT)
    dependent = read_json(dependent_path)
    if dependent.get("status") == "failed":
        raise RuntimeError(f"Pressure-off parent dependency failed: {dependent}")
    expected = "complete" if host == "h100" else "verified"
    if dependent.get("status") != expected:
        session = "grouped-pressure-off-parents-v2" if host == "h100" else "grouped-pressure-off-import"
        if not has_session(session):
            raise RuntimeError(f"Pressure-off parent dependency session missing: {session}")
        return False, "waiting_for_off_parent"
    return True, "ready"


def preconditions(repo: Path, host: str, seed: int) -> tuple[dict, dict, dict]:
    if seed not in SEEDS[host]:
        raise ValueError("Pressure-off seed is assigned to another VM")
    main = read_json(repo / FULL / f"release_{host}_status_v1.json")
    recipe_path = repo / RECIPE
    recipe = read_json(recipe_path)
    if (main.get("status") != "complete" or
            main.get("recipe_sha256") != sha256(recipe_path) or
            recipe.get("source_commit") != SOURCE_COMMIT or
            recipe.get("confirmation_rows_used") != 0 or
            recipe.get("min_free_gib", 0) < 40 or
            recipe.get("joint_imitation_weight") != 0.1):
        raise ValueError("Primary recipe or release differs for pressure control")
    parent = read_json(repo / PARENT_PLAN)
    off_plan = read_json(repo / OFF_PLAN)
    if (sha256(repo / OFF_PLAN) != OFF_PLAN_SHA256 or
            off_plan.get("confirmation_rows_used") != 0):
        raise ValueError("Imported pressure-off plan differs")
    root = repo / FULL / f"seed{seed}"
    ledger = read_json(repo / FULL / "runner" / f"{host}-seed{seed}.json")
    if (ledger.get("status") != "complete" or
            read_json(root / "replay_all/status.json").get("status") != "complete" or
            read_json(root / "replay_all/paired_subject_analysis_v2.json").get("status") != "complete"):
        raise ValueError("Primary full grouped seed is not complete")
    for split, expected in (("train", 10_000), ("val", 15_659)):
        summary = read_json(root / f"cache_{split}" / split / "summary.json")
        if summary.get("status") != "complete" or summary.get("rows") != expected:
            raise ValueError(f"Primary seed {seed} {split} cache differs")
    off_dir = (repo / off_plan["runs"][str(seed)]["config"]).parent
    off_receipt_path = off_dir / "training_complete.json"
    off_receipt = read_json(off_receipt_path)
    if (off_receipt.get("status") != "complete" or
            off_receipt["artifacts"]["checkpoint.pth"]["sha256"] !=
            sha256(off_dir / "checkpoint.pth")):
        raise ValueError("Pressure-off parent is incomplete")
    dependency = read_json(repo / (OFF_PARENT_QUEUE if host == "h100" else TRANSFER_IMPORT))
    if host == "h100":
        if dependency["completed_seeds"][str(seed)]["completion_sha256"] != sha256(off_receipt_path):
            raise ValueError("Pressure-off H100 queue/parent differs")
    elif dependency.get("seed42_checkpoint_sha256") != sha256(off_dir / "checkpoint.pth"):
        raise ValueError("Transferred pressure-off A30 parent differs")
    if shutil.disk_usage(repo).free < recipe["min_free_gib"] * 1024 ** 3:
        raise ValueError("Insufficient free disk for pressure-off seed")
    return recipe, parent, off_plan


def build_plan(repo: Path, host: str, seed: int) -> dict:
    recipe, parent, off_plan = preconditions(repo, host, seed)
    on_a1 = Path(parent["runs"][f"A1:{seed}"]["config"]).parent
    b0 = Path(parent["runs"][f"B0:{seed}"]["config"]).parent
    off_a1 = Path(off_plan["runs"][str(seed)]["config"]).parent
    on_root = FULL / f"seed{seed}"
    root = OFF / f"seed{seed}"
    cache = root / "cache"
    head = root / "head_a1"
    joint = root / "joint_a1"
    replay = root / "replay_a1"
    comparison = root / "paired_pressure_analysis_v1.json"
    py = ".venv/bin/python"
    def command(name: str, argv: list[str], artifacts: list[Path]) -> dict:
        return {"id": name, "kind": "command", "argv": argv,
                "expected_artifacts": [str(path) for path in artifacts]}
    jobs = []
    for split in ("train", "val"):
        jobs.append(command(f"recode_{split}", [py,
            str(RUNTIME / "recode_grouped_pressure_off_cache_v1.py"),
            "--repository-root", str(repo),
            "--source-cache", str(repo / on_root / f"cache_{split}"),
            "--output-dir", str(repo / cache), "--split", split,
            "--on-a1-parent", str(repo / on_a1),
            "--off-a1-parent", str(repo / off_a1),
            "--batch-size", str(recipe["cache_batch_size"]),
            "--device", "cuda", "--resume"],
            [cache / "manifest.json", cache / split / "summary.json"]))
    jobs.append(command("head_a1", [py,
        str(RUNTIME / "train_factor_consequence_probe_grouped_v2.py"),
        "--train-cache", str(repo / cache), "--val-cache", str(repo / cache),
        "--output-dir", str(repo / head), "--model", "a1", "--seed", str(seed),
        "--device", "cuda", "--epochs", str(recipe["head_epochs"]),
        "--patience", str(recipe["head_patience"]),
        "--batch-rows", str(recipe["head_batch_rows"])],
        [head / "status.json", head / "summary.json", head / "best.pt"]))
    joint_seed = 91427 + seed - 42
    jobs.append(command("joint_a1", [py,
        str(RUNTIME / "train_joint_consequence_pressure_off_parent_v1.py"),
        "--study-root", str(repo / root), "--source-root", str(repo),
        "--train-cache-directory", str(repo / cache),
        "--val-cache-directory", str(repo / cache),
        "--head-directory", str(repo / head),
        "--a1-parent-directory", str(repo / off_a1),
        "--b0-parent-directory", str(repo / b0),
        "--output-dir", str(repo / joint), "--model", "a1",
        "--pressure-mode", "off", "--train-per-family", "1000",
        "--val-per-family", "128", "--allow-capped-val",
        "--seed", str(joint_seed), "--epochs", str(recipe["joint_epochs"]),
        "--consequence-only-epochs", str(recipe["consequence_only_epochs"]),
        "--imitation-weight", "0.1", "--batchnorm-mode", "frozen",
        "--mask-std-at-or-below", "0.0001", "--device", "cuda"],
        [joint / "status.json", joint / "config.json", joint / "best.pt",
         joint / "learning_curve.json"]))
    jobs.append(command("replay_a1", [py,
        str(RUNTIME / "evaluate_grouped_pressure_off_a1_v1.py"),
        "--source-root", str(repo),
        "--trainer-source", str(repo / RUNTIME / "train_joint_consequence_pressure_off_parent_v1.py"),
        "--paired-replay-helper", str(repo / RUNTIME / "evaluate_grouped_joint_consequence_v2.py"),
        "--a1-run-directory", str(repo / joint),
        "--a1-parent-directory", str(repo / off_a1),
        "--b0-parent-directory", str(repo / b0),
        "--a1-head-directory", str(repo / head),
        "--train-cache-directory", str(repo / cache),
        "--val-cache-directory", str(repo / cache),
        "--output-dir", str(repo / replay),
        "--validation-scope", "all", "--device", "cuda"],
        [replay / "status.json", replay / "provenance.json",
         replay / "a1_rows.jsonl", replay / "a1_by_role.json"]))
    jobs.append(command("compare", [py,
        str(RUNTIME / "compare_grouped_pressure_control_v1.py"),
        "--source-root", str(repo),
        "--pressure-on-replay", str(repo / on_root / "replay_all"),
        "--pressure-off-replay", str(repo / replay),
        "--paired-analysis-helper", str(repo / RUNTIME / "compare_grouped_joint_replay.py"),
        "--output", str(repo / comparison), "--draws", "2000", "--seed", "91427"],
        [comparison]))
    source_files = {str(path): expected for path, expected in SOURCE_SHA256.items()}
    for relative in (PARENT_PLAN, OFF_PLAN, RECIPE,
                     FULL / f"release_{host}_status_v1.json",
                     FULL / f"seed{seed}/replay_all/status.json",
                     (OFF_PARENT_QUEUE if host == "h100" else TRANSFER_IMPORT),
                     Path(off_plan["runs"][str(seed)]["config"]).parent / "training_complete.json"):
        source_files[str(relative)] = sha256(repo / relative)
    return {"campaign_id": f"grouped-pressure-off-{seed}-{sha256(repo / RECIPE)[:12]}",
        "host": f"{host}-seed{seed}", "source_commit": SOURCE_COMMIT,
        "source_files": source_files, "runtime_dir": str(OFF / "runner"),
        "min_free_gib": recipe["min_free_gib"],
        "research_scope": "grouped pressure-path development; fixed candidate pool; confirmation sealed",
        "parent_checkpoint_sha256": {
            "pressure_on_a1": sha256(repo / on_a1 / "checkpoint.pth"),
            "pressure_off_a1": sha256(repo / off_a1 / "checkpoint.pth"),
            "b0": sha256(repo / b0 / "checkpoint.pth")},
        "jobs": jobs}


def verify_seed_result(repo: Path, host: str, seed: int, plan_path: Path) -> dict:
    ledger_path = repo / OFF / "runner" / f"{host}-seed{seed}.json"
    ledger = read_json(ledger_path)
    if (ledger.get("status") != "complete" or
            ledger.get("plan_sha256") != sha256(plan_path) or
            set(ledger.get("jobs", {})) != set(JOB_NAMES) or
            any(ledger["jobs"][name].get("status") != "complete" for name in JOB_NAMES)):
        raise ValueError("Pressure-off seed runner did not complete all jobs")
    root = repo / OFF / f"seed{seed}"
    comparison = read_json(root / "paired_pressure_analysis_v1.json")
    if (comparison.get("status") != "complete" or
            comparison.get("analyses", {}).get("all", {}).get("rows") != 15_659 or
            read_json(root / "replay_a1/status.json").get("status") != "complete" or
            read_json(root / "joint_a1/status.json").get("status") != "complete" or
            read_json(root / "head_a1/status.json").get("status") != "complete"):
        raise ValueError("Pressure-off seed result receipts are incomplete")
    return {"plan_sha256": sha256(plan_path), "ledger_sha256": sha256(ledger_path),
            "comparison_sha256": sha256(root / "paired_pressure_analysis_v1.json"),
            "rows": comparison["analyses"]["all"]["rows"]}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    host = args.host
    check_sources(repo, host)
    available, reason = ready(repo, host)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "host": host,
                          "seeds": SEEDS[host], "ready": available,
                          "reason": reason}), flush=True)
        return
    root = repo / OFF
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f"queue_{host}.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / f"queue_{host}_status_v1.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    source_hash = sha256(Path(__file__).resolve())
    state = {"status": "waiting_for_prerequisites", "host": host,
             "seeds": list(SEEDS[host]), "source_sha256": source_hash,
             "started_at": now(), "updated_at": now(), "completed_seeds": {}}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        while not available:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Pressure-off full prerequisites did not finish")
            time.sleep(args.poll_seconds)
            check_sources(repo, host)
            if sha256(Path(__file__).resolve()) != source_hash:
                raise ValueError("Pressure-off queue source changed while waiting")
            available, reason = ready(repo, host)
            state.update(status="running" if available else "waiting_for_prerequisites",
                         reason=reason, updated_at=now())
            write_json(status_path, state)
        for seed in SEEDS[host]:
            check_sources(repo, host)
            plan = build_plan(repo, host, seed)
            plan_path = repo / OFF / "plans" / f"{host}_seed{seed}.json"
            if plan_path.exists():
                if read_json(plan_path) != plan:
                    raise ValueError(f"Pressure-off seed plan differs: {seed}")
            else:
                write_json(plan_path, plan)
            state.update(status="running", seed=seed,
                         plan_sha256=sha256(plan_path), updated_at=now())
            write_json(status_path, state)
            log_path = repo / OFF / f"queue_{host}_seed{seed}.log"
            with log_path.open("a") as stream:
                result = subprocess.run([str(repo / ".venv/bin/python"),
                    "scripts/run_factor_consequence_pilot.py", "--root", str(repo),
                    "--plan", str(plan_path)], cwd=repo,
                    stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Pressure-off seed {seed} runner failed: {log_path}")
            state["completed_seeds"][str(seed)] = verify_seed_result(repo, host, seed, plan_path)
            state.update(status="seed_complete", seed=seed, updated_at=now())
            write_json(status_path, state)
        state.update(status="complete", completed_at=now(), updated_at=now())
        write_json(status_path, state)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__,
                     error=str(error), updated_at=now())
        write_json(status_path, state)
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--host", required=True, choices=("a30", "h100"))
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=1209600)
    result.add_argument("--preflight-only", action="store_true")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.poll_seconds < 1 or arguments.timeout_seconds < 1:
        parser().error("Pressure-off queue intervals must be positive")
    run(arguments)
