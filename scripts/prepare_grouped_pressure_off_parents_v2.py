#!/usr/bin/env python3
"""Supersede the untrained pressure-off roster with trainer-effective parity."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
RUNTIME = Path(".runtime/factor-consequence-20260928")
V1_PLAN = RUNTIME / "grouped_pressure_off_parent_plan_v1/plan.json"
V1_PLAN_SHA256 = "f27486feace7ba285de144e5c52a6345055feb8f75d438c5453b2db8de526a74"
V2_AUDIT = RUNTIME / "grouped_pressure_initialization_effective_audit_v2.json"
V2_AUDIT_SHA256 = "840f385122eccc1732cf1f8453d6eef9233581a1422a04eb0088a45e77f0a792"
OUTPUT = RUNTIME / "grouped_pressure_off_parent_plan_v2"
SEEDS = (42, 43, 44)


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


def write_new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(repo: Path) -> tuple[dict, dict[Path, dict]]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / V1_PLAN) != V1_PLAN_SHA256 or (
            sha256(repo / V2_AUDIT) != V2_AUDIT_SHA256):
        raise ValueError("Pressure-off source checkout, prior plan or effective audit differs")
    old = read_json(repo / V1_PLAN)
    audit = read_json(repo / V2_AUDIT)
    if (old.get("seeds") != list(SEEDS) or old.get("training_started") is not False or
            old.get("confirmation_rows_used") != 0 or
            audit.get("status") != "verified" or
            audit.get("source_commit") != SOURCE_COMMIT or
            audit.get("role_expansion") != {
                "planned": 4, "trainer_effective": 8, "observed_seed": 42} or
            set(audit.get("seeds", {})) != {str(seed) for seed in SEEDS}):
        raise ValueError("Pressure-off prior plan or effective audit has wrong scope")
    configs: dict[Path, dict] = {}
    runs = {}
    for seed in SEEDS:
        item = old["runs"][str(seed)]
        old_path = repo / item["config"]
        if sha256(old_path) != item["sha256"]:
            raise ValueError(f"Untrained pressure-off seed {seed} config differs")
        prior = read_json(old_path)
        if any((old_path.parent / name).exists() for name in
               ("checkpoint.pth", "last_checkpoint.pth", "training_complete.json")):
            raise ValueError(f"Pressure-off seed {seed} already trained")
        on_path = repo / item["paired_on_config"]
        if sha256(on_path) != item["paired_on_config_sha256"]:
            raise ValueError(f"Pressure-on prepared config changed: {seed}")
        on = read_json(on_path)
        if ({key for key in on["model_config"]
             if on["model_config"][key] != prior["model_config"][key]} !=
                {"pressure_enabled"} or
                on["training_config"] != prior["training_config"] or
                on["identity_contract"] != prior["identity_contract"]):
            raise ValueError(f"Pressure-off seed {seed} no longer pairs with A1")
        evidence = audit["seeds"][str(seed)]
        if (evidence.get("prepared_config_sha256") != item["paired_on_config_sha256"] or
                evidence.get("parameters_each") != 32601689 or
                evidence.get("differing_initial_tensors") != 0):
            raise ValueError(f"Trainer-effective seed {seed} parity differs")
        corrected = deepcopy(prior)
        metadata = corrected["pressure_ablation"]
        metadata["prepared_construction_initial_state_sha256"] = metadata.pop(
            "paired_initial_state_sha256")
        metadata["trainer_effective_initial_state_sha256"] = evidence[
            "initial_state_sha256"]
        metadata["trainer_effective_on_model_config_sha256"] = evidence[
            "expected_effective_on_model_config_sha256"]
        metadata["trainer_effective_off_model_config_sha256"] = evidence[
            "expected_effective_off_model_config_sha256"]
        metadata["trainer_effective_audit_sha256"] = V2_AUDIT_SHA256
        metadata["role_expansion"] = audit["role_expansion"]
        metadata["actual_on_config_verified_before_training"] = seed == 42
        name = f"grouped_parent_a1_pressureoff_v2_seed{seed}__{old['variant']}__node_id"
        path = repo / "models" / name / "config.json"
        if path.parent.exists():
            raise FileExistsError(path.parent)
        configs[path] = corrected
        runs[str(seed)] = {
            "config": str(path.relative_to(repo)),
            "paired_on_config": item["paired_on_config"],
            "paired_on_config_sha256": item["paired_on_config_sha256"],
            "trainer_effective_on_model_config_sha256": evidence[
                "expected_effective_on_model_config_sha256"],
            "trainer_effective_off_model_config_sha256": evidence[
                "expected_effective_off_model_config_sha256"],
            "trainer_effective_initial_state_sha256": evidence[
                "initial_state_sha256"],
            "host_initial_assignment": "h100",
        }
    plan = {
        "stage": "grouped_pressure_off_historical_parent_roster_v2",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": sha256(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "supersedes_plan_sha256": V1_PLAN_SHA256,
        "trainer_effective_audit_sha256": V2_AUDIT_SHA256,
        "parent_plan_sha256": old["parent_plan_sha256"],
        "identity_contract_sha256": old["identity_contract_sha256"],
        "variant": old["variant"], "seeds": list(SEEDS), "runs": runs,
        "training_started": False, "confirmation_rows_used": 0,
        "interpretation_limit": (
            "The role-expanded initialization is verified for seed 42 and derived "
            "for seeds 43/44; the queue must verify both actual pressure-on trainer "
            "configs before off training. Candidate-pool recoding remains separate."
        ),
    }
    return plan, configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    output = repo / OUTPUT
    if output.exists():
        raise FileExistsError(output)
    plan, configs = prepare(repo)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "seeds": list(SEEDS),
                          "configs": len(configs)}, sort_keys=True), flush=True)
        return
    for path, config in configs.items():
        write_new_json(path, config)
        plan["runs"][str(config["training_config"]["seed"])]["sha256"] = sha256(path)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "plan.json").open("x") as stream:
        json.dump(plan, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "prepared", "seeds": list(SEEDS),
                      "plan_sha256": sha256(output / "plan.json")},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
