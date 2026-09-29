#!/usr/bin/env python3
"""Freeze three pressure-off A1 parents paired to the grouped on parents.

Preparation creates configs and an immutable plan only; it never launches
training or accesses confirmation outcomes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
PARITY_AUDIT_SHA256 = "71386e4d3ee5a7d4db27e2595de3ec019b9194d328d0e841113f4dd9511c00ae"
PARITY_SOURCE_SHA256 = "11e5c696ed7d9af601d256bb2863a0b0a98ad15182f0f2d12a7bbc9d140b15ca"
STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
RUNTIME = STUDY.parent
OUTPUT = RUNTIME / "grouped_pressure_off_parent_plan_v1"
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
    if commit != SOURCE_COMMIT or sha256(repo / STUDY / "plan.json") != PARENT_PLAN_SHA256:
        raise ValueError("Grouped source checkout or parent plan differs")
    parent_plan = read_json(repo / STUDY / "plan.json")
    prepared = read_json(repo / STUDY / "prepared_manifest.json")
    if (parent_plan.get("seeds") != list(SEEDS) or
            parent_plan.get("confirmation_rows_used") != 0 or
            prepared.get("plan_sha256") != PARENT_PLAN_SHA256):
        raise ValueError("Grouped parent roster or confirmation boundary differs")
    parity_path = repo / RUNTIME / "grouped_pressure_initialization_audit_v1.json"
    parity_source = repo / RUNTIME / "audit_grouped_pressure_initialization_v1.py"
    if (sha256(parity_path) != PARITY_AUDIT_SHA256 or
            sha256(parity_source) != PARITY_SOURCE_SHA256):
        raise ValueError("Grouped pressure initialization audit differs")
    parity = read_json(parity_path)
    if (parity.get("status") != "verified" or
            parity.get("source_commit") != SOURCE_COMMIT or
            parity.get("parent_plan_sha256") != PARENT_PLAN_SHA256 or
            parity.get("source_sha256") != PARITY_SOURCE_SHA256 or
            set(parity.get("seeds", {})) != {str(seed) for seed in SEEDS}):
        raise ValueError("Grouped pressure initialization audit has wrong scope")

    identity_path = (repo / "data/interim" / parent_plan["variant"] /
                     "identity_contract.json")
    identity = read_json(identity_path)
    if sha256(identity_path) != parent_plan["identity_contract_sha256"]:
        raise ValueError("Grouped semantic identity contract changed")
    configs: dict[Path, dict] = {}
    runs = {}
    for seed in SEEDS:
        key = f"A1:{seed}"
        snapshot = prepared["configs"][key]
        on_path = repo / snapshot["snapshot"]
        if (sha256(on_path) != snapshot["sha256"] or
                snapshot["sha256"] != parent_plan["runs"][key]["sha256"] or
                parity["seeds"][str(seed)]["prepared_config_sha256"] != snapshot["sha256"] or
                parity["seeds"][str(seed)]["differing_initial_tensors"] != 0 or
                parity["seeds"][str(seed)]["parameters_each"] != 32601625):
            raise ValueError(f"Grouped seed {seed} pressure-on start differs")
        on = read_json(on_path)
        if (on.get("identity_contract") != identity or
                on.get("comparison_protocol", {}).get("confirmation_rows_used") != 0 or
                on["comparison_protocol"].get("seed") != seed or
                on["comparison_protocol"].get("system") != "A1" or
                on["training_config"].get("seed") != seed or
                on["training_config"].get("initialization_checkpoint") is not None or
                on["model_config"].get("pressure_enabled") is not True or
                on["model_config"].get("constraint_representation") != "factorized"):
            raise ValueError(f"Grouped seed {seed} A1 parent is unsuitable for pressure control")
        off = deepcopy(on)
        off["model_config"]["pressure_enabled"] = False
        off["comparison_protocol"].update(
            name="grouped_conflictwith_type_pressure_off_historical_parent_v1",
            role="pressure_off_factorized_historical_parent_with_factor_auxiliary",
            interpretation_limit=(
                "Pressure-off retains the factorized graph, neural factor executors and "
                "factor auxiliary losses. It isolates the explicit pressure messages, "
                "not the whole neural-factor architecture or a confirmation claim."
            ),
        )
        off["pressure_ablation"] = {
            "paired_on_prepared_config_sha256": snapshot["sha256"],
            "paired_initial_state_sha256": parity["seeds"][str(seed)]["initial_state_sha256"],
            "initialization_audit_sha256": PARITY_AUDIT_SHA256,
            "only_model_config_difference": "pressure_enabled: true -> false",
            "candidate_pool_requirement": (
                "Use fixed source rows, action identities and symbolic validator labels; "
                "recompute pressure-off model-dependent features and normalizers."
            ),
            "confirmation_rows_used": 0,
        }
        changed = {name for name in on["model_config"]
                   if on["model_config"][name] != off["model_config"][name]}
        if changed != {"pressure_enabled"} or off["training_config"] != on["training_config"]:
            raise ValueError(f"Grouped pressure-off intervention drifted: {seed}")
        run_name = f"grouped_parent_a1_pressureoff_seed{seed}__{parent_plan['variant']}__node_id"
        config_path = repo / "models" / run_name / "config.json"
        if config_path.parent.exists():
            raise FileExistsError(config_path.parent)
        configs[config_path] = off
        runs[str(seed)] = {
            "config": str(config_path.relative_to(repo)),
            "paired_on_config": str(on_path.relative_to(repo)),
            "paired_on_config_sha256": snapshot["sha256"],
            "paired_initial_state_sha256": parity["seeds"][str(seed)]["initial_state_sha256"],
            "host_initial_assignment": "h100",
        }
    plan = {
        "stage": "grouped_pressure_off_historical_parent_roster",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "source_sha256": sha256(Path(__file__).resolve()),
        "parent_plan_sha256": PARENT_PLAN_SHA256,
        "initialization_audit_sha256": PARITY_AUDIT_SHA256,
        "identity_contract_sha256": sha256(identity_path),
        "variant": parent_plan["variant"],
        "seeds": list(SEEDS),
        "runs": runs,
        "training_started": False,
        "confirmation_rows_used": 0,
        "interpretation_limit": (
            "Preparation only. Full pressure-off training and fixed-pool recoding "
            "must complete before comparing the pressure pathway."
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
