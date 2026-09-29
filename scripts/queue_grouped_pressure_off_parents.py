#!/usr/bin/env python3
"""Train the paired grouped pressure-off historical parents after H100 full seeds.

The queue waits for the primary H100 consequence campaign to finish before
using the GPU. It verifies the frozen off-parent plan and every completed run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from verify_grouped_parent_config import effective_model_matches_plan


REPO = Path("/home/wucloud/fidelity-safety-gap-validator-work/.runtime/grouped-training-worktree")
SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PLAN_SHA256 = "8e161b8788582ea8aa0926d410d1262fa02123d41872ea037ba66c5bce17bae9"
RUNTIME = Path(".runtime/factor-consequence-20260928")
PLAN = RUNTIME / "grouped_pressure_off_parent_plan_v2/plan.json"
OUTPUT = RUNTIME / "grouped_pressure_off_parent_plan_v2"
AUDIT = RUNTIME / "grouped_pressure_initialization_effective_audit_v2.json"
AUDIT_SHA256 = "840f385122eccc1732cf1f8453d6eef9233581a1422a04eb0088a45e77f0a792"
AUDIT_SOURCE = RUNTIME / "audit_grouped_pressure_effective_initialization_v2.py"
AUDIT_SOURCE_SHA256 = "ba15a561e964a6e8186d4c8daa9014d0513a65dd6a5214b829584401316fd5fb"
PARENT_PLAN = RUNTIME / "grouped_parent_plan_v1/plan.json"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
MAIN_RELEASE = RUNTIME / "grouped_full_consequence_v1/release_h100_status_v1.json"
MAIN_SESSION = "grouped-full-h100-release"
EXPECTED_SOURCES = {
    Path("src/07_train.py"): "59273c09a73b03caa711559e54a3ae27c5ddae83bd8e6b10658bd5c2062464d7",
    Path("src/modules/models.py"): "2e9beb74d0d861f0d573b7dc98243580cb350f172ffc23fc2f784f8b9b29d473",
    RUNTIME / "verify_grouped_parent_config.py":
        "3163ba071a263941687f10007d971ef2bab038e46da17be97845a0bdbd9b2eaf",
    RUNTIME / "queue_grouped_parent_runs_v1.py":
        "552952f96cce1b901b675d346de099795f6dad6bdfe6a155048ac78952916f92",
}
SEEDS = (42, 43, 44)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def check_sources(repo: Path) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if (commit != SOURCE_COMMIT or sha256(repo / PLAN) != PLAN_SHA256 or
            sha256(repo / AUDIT) != AUDIT_SHA256 or
            sha256(repo / AUDIT_SOURCE) != AUDIT_SOURCE_SHA256 or
            sha256(repo / PARENT_PLAN) != PARENT_PLAN_SHA256):
        raise ValueError("Pressure-off checkout or frozen plan differs")
    for relative, expected in EXPECTED_SOURCES.items():
        if sha256(repo / relative) != expected:
            raise ValueError(f"Pressure-off training source differs: {relative}")
    plan = read_json(repo / PLAN)
    if (plan.get("source_commit") != SOURCE_COMMIT or
            plan.get("trainer_effective_audit_sha256") != AUDIT_SHA256 or
            plan.get("seeds") != list(SEEDS) or
            plan.get("confirmation_rows_used") != 0 or
            plan.get("training_started") is not False):
        raise ValueError("Pressure-off plan has wrong training scope")
    return plan


def check_prepared_configs(repo: Path, plan: dict) -> None:
    for seed in SEEDS:
        item = plan["runs"][str(seed)]
        path = repo / item["config"]
        if (item["host_initial_assignment"] != "h100" or
                not path.is_relative_to(repo / "models") or
                sha256(path) != item["sha256"]):
            raise ValueError(f"Pressure-off seed {seed} config differs before launch")
        config = read_json(path)
        if (config["model_config"].get("pressure_enabled") is not False or
                config["comparison_protocol"].get("confirmation_rows_used") != 0 or
                config["training_config"].get("seed") != seed or
                config["pressure_ablation"]["paired_on_prepared_config_sha256"] !=
                item["paired_on_config_sha256"] or
                config["pressure_ablation"]["trainer_effective_audit_sha256"] !=
                AUDIT_SHA256):
            raise ValueError(f"Pressure-off seed {seed} config has wrong protocol")
        if any((path.parent / name).exists() for name in
               ("checkpoint.pth", "last_checkpoint.pth", "training_complete.json")):
            raise FileExistsError(f"Pressure-off seed {seed} already has training artifacts")


def main_ready(repo: Path) -> tuple[bool, str, dict]:
    state = read_json(repo / MAIN_RELEASE)
    status = state.get("status")
    if status == "complete":
        if (state.get("host") != "h100" or state.get("seeds") != [43, 44] or
                not isinstance(state.get("recipe_sha256"), str)):
            raise ValueError("Primary H100 release completion differs")
        return True, status, state
    if status == "failed":
        raise RuntimeError(f"Primary H100 full campaign failed: {state}")
    if subprocess.run(["tmux", "has-session", "-t", MAIN_SESSION],
                      capture_output=True).returncode:
        raise RuntimeError("Primary H100 full campaign has no live tmux session")
    return False, str(status), state


def check_actual_on_models(repo: Path, plan: dict) -> None:
    """Resolve the derived seed-43/44 role expansion against trained parents."""
    audit = read_json(repo / AUDIT)
    parents = read_json(repo / PARENT_PLAN)
    if (audit.get("status") != "verified" or
            audit.get("source_commit") != SOURCE_COMMIT or
            parents.get("confirmation_rows_used") != 0):
        raise ValueError("Pressure-off effective audit or parent scope differs")
    for seed in SEEDS:
        item = plan["runs"][str(seed)]
        evidence = audit["seeds"][str(seed)]
        parent_path = repo / parents["runs"][f"A1:{seed}"]["config"]
        receipt_path = parent_path.parent / "training_complete.json"
        receipt = read_json(receipt_path)
        if (receipt.get("status") != "complete" or
                sha256(parent_path) != receipt["artifacts"]["config.json"]["sha256"] or
                sha256(parent_path.parent / "checkpoint.pth") !=
                receipt["artifacts"]["checkpoint.pth"]["sha256"]):
            raise ValueError(f"Pressure-on seed {seed} parent has no verified completion")
        actual = read_json(parent_path)
        prepared = read_json(repo / item["paired_on_config"])
        off_prepared = read_json(repo / item["config"])
        off_expected = {**off_prepared["model_config"], "num_role_types": 8}
        if (actual.get("identity_contract") != prepared["identity_contract"] or
                actual.get("training_config") != prepared["training_config"] or
                actual.get("comparison_protocol") != prepared["comparison_protocol"] or
                digest_json(actual["model_config"]) !=
                item["trainer_effective_on_model_config_sha256"] or
                digest_json(off_expected) !=
                item["trainer_effective_off_model_config_sha256"] or
                item["trainer_effective_initial_state_sha256"] !=
                evidence["initial_state_sha256"]):
            raise ValueError(f"Actual seed {seed} trainer-effective pressure pair differs")


def save_snapshot(repo: Path, seed: int, item: dict) -> Path:
    origin = repo / item["config"]
    snapshot = repo / OUTPUT / "prepared_configs" / f"seed{seed}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.exists():
        if sha256(snapshot) != item["sha256"]:
            raise ValueError(f"Pressure-off seed {seed} snapshot differs")
    else:
        with snapshot.open("xb") as stream:
            stream.write(origin.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        if sha256(snapshot) != item["sha256"]:
            raise ValueError(f"Pressure-off seed {seed} snapshot write differs")
    return snapshot


def verify_seed(repo: Path, seed: int, item: dict) -> dict:
    from queue_grouped_parent_runs_v1 import verify_completion

    config_path = repo / item["config"]
    snapshot = repo / OUTPUT / "prepared_configs" / f"seed{seed}.json"
    initial = read_json(snapshot)
    identity_path = repo / "data/interim" / read_json(repo / PLAN)["variant"] / "identity_contract.json"
    identity = read_json(identity_path)
    receipt = verify_completion(repo, config_path, identity)
    effective = read_json(config_path)
    if (sha256(snapshot) != item["sha256"] or
            effective.get("training_config") != initial["training_config"] or
            effective.get("comparison_protocol") != initial["comparison_protocol"] or
            effective.get("pressure_ablation") != initial["pressure_ablation"] or
            not effective_model_matches_plan(repo, initial["model_config"],
                                             effective.get("model_config", {}), "A1") or
            digest_json(effective["model_config"]) !=
            item["trainer_effective_off_model_config_sha256"]):
        raise ValueError(f"Pressure-off seed {seed} effective config differs")
    exit_path = repo / OUTPUT / f"seed{seed}.exit"
    log_path = repo / OUTPUT / f"seed{seed}.log"
    if (exit_path.read_text().strip() != "0" or
            log_path.is_symlink() or not log_path.is_file()):
        raise ValueError(f"Pressure-off seed {seed} exit/log differs")
    return {"checkpoint_sha256": receipt["artifacts"]["checkpoint.pth"]["sha256"],
            "completion_sha256": sha256(config_path.parent / "training_complete.json"),
            "best_epoch": receipt["best_epoch"],
            "completed_epochs": receipt["completed_epochs"],
            "prepared_config_sha256": item["sha256"],
            "log_sha256": sha256(log_path)}


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    if repo != REPO:
        raise ValueError("Pressure-off queue requires the H100 isolated checkout")
    plan = check_sources(repo)
    ready, reason, main = main_ready(repo)
    if args.preflight_only:
        check_prepared_configs(repo, plan)
        print(json.dumps({"status": "preflight_ok", "seeds": list(SEEDS),
                          "main_ready": ready, "main_status": reason},
                         sort_keys=True), flush=True)
        return
    check_prepared_configs(repo, plan)
    root = repo / OUTPUT
    lock = (root / "pressure_off_queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / "pressure_off_queue_status_v1.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    state = {"status": "waiting_for_primary_h100_release",
             "source_sha256": sha256(Path(__file__).resolve()),
             "plan_sha256": PLAN_SHA256, "started_at": now(),
             "updated_at": now(), "completed_seeds": {}}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        while not ready:
            if time.monotonic() - started >= args.timeout_seconds:
                raise TimeoutError("Primary H100 full campaign did not finish")
            time.sleep(args.poll_seconds)
            check_sources(repo)
            ready, reason, main = main_ready(repo)
            state.update(status="starting" if ready else
                         "waiting_for_primary_h100_release",
                         main_status=reason, updated_at=now())
            write_json(status_path, state)
        state.update(status="starting", primary_recipe_sha256=main["recipe_sha256"],
                     primary_release_status_sha256=sha256(repo / MAIN_RELEASE),
                     updated_at=now())
        write_json(status_path, state)
        check_actual_on_models(repo, plan)
        state.update(actual_pressure_on_configs_verified=True, updated_at=now())
        write_json(status_path, state)
        for seed in SEEDS:
            check_sources(repo)
            item = plan["runs"][str(seed)]
            config_path = repo / item["config"]
            if sha256(config_path) != item["sha256"]:
                raise ValueError(f"Pressure-off seed {seed} config changed before training")
            save_snapshot(repo, seed, item)
            log_path = root / f"seed{seed}.log"
            exit_path = root / f"seed{seed}.exit"
            if log_path.exists() or exit_path.exists():
                raise FileExistsError(f"Pressure-off seed {seed} already attempted")
            state.update(status="training", seed=seed, updated_at=now())
            write_json(status_path, state)
            environment = os.environ.copy()
            environment["PYTHONPATH"] = "src"
            command = [str(repo / ".venv/bin/python"), "src/07_train.py",
                       "--experiment-config", str(config_path.relative_to(repo))]
            with log_path.open("x") as stream:
                result = subprocess.run(command, cwd=repo, env=environment,
                                        stdout=stream, stderr=subprocess.STDOUT)
            exit_path.write_text(str(result.returncode) + "\n")
            if result.returncode:
                raise RuntimeError(f"Pressure-off seed {seed} exited {result.returncode}: {log_path}")
            state["completed_seeds"][str(seed)] = verify_seed(repo, seed, item)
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
    result.add_argument("--poll-seconds", type=int, default=60)
    result.add_argument("--timeout-seconds", type=int, default=604800)
    result.add_argument("--preflight-only", action="store_true")
    args = result.parse_args()
    if args.poll_seconds < 1 or args.timeout_seconds < 1:
        result.error("Invalid pressure-off wait interval")
    return args


if __name__ == "__main__":
    run(parser())
