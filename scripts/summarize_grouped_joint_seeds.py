#!/usr/bin/env python3
"""Summarize three independent paired grouped seeds without pooling labels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


SCOPES = ("all", "selection_event", "selection_ordinary")
PARENT_PLAN = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1/plan.json")
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
LOWER_IS_BETTER = {"risk", "regret", "normalized_regret",
                   "checkability_loss_rate", "secondary_regression_rate"}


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


def local_parent_bindings(path: Path, seed: int, provenance: dict,
                          repository_root: Path) -> dict:
    """Rebind portable replay evidence to matching verified local parents."""
    plan_path = repository_root / PARENT_PLAN
    if sha256(plan_path) != PARENT_PLAN_SHA256:
        raise ValueError("A30 grouped parent plan differs")
    plan = read_json(plan_path)
    if (plan.get("confirmation_rows_used") != 0 or
            plan.get("seeds") != [42, 43, 44]):
        raise ValueError("A30 grouped parent plan is not the development roster")
    result = {}
    seed_root = path.parent.parent
    for model in ("a1", "b0"):
        key = f"{model.upper()}:{seed}"
        relative = Path(plan["runs"][key]["config"]).parent
        if (relative.is_absolute() or ".." in relative.parts or
                not relative.parts or relative.parts[0] != "models"):
            raise ValueError(f"Unsafe A30 grouped parent path: {key}")
        parent = repository_root / relative
        config_path = parent / "config.json"
        checkpoint_path = parent / "checkpoint.pth"
        config = read_json(config_path)
        protocol = config.get("comparison_protocol", {})
        if (protocol.get("system") != model.upper() or
                protocol.get("seed") != seed or
                protocol.get("confirmation_rows_used") != 0):
            raise ValueError(f"Grouped seed {seed} {model} parent protocol differs")
        joint = seed_root / f"joint_{model}"
        joint_config = joint / "config.json"
        joint_checkpoint = joint / "best.pt"
        binding = provenance.get("joint_runs", {}).get(model, {})
        if (sha256(joint_config) != binding.get("config_sha256") or
                sha256(joint_checkpoint) != binding.get("best_sha256")):
            raise ValueError(f"Grouped seed {seed} {model} joint artifacts differ")
        joint_payload = read_json(joint_config)
        if (joint_payload.get("parent_config_sha256") != sha256(config_path) or
                joint_payload.get("parent_checkpoint_sha256") != sha256(checkpoint_path) or
                joint_payload.get("source_commit") != provenance.get("source_commit") or
                joint_payload.get("args", {}).get("model") != model):
            raise ValueError(f"Grouped seed {seed} {model} parent binding differs")
        result[model] = {"parent_config_sha256": sha256(config_path),
                         "parent_checkpoint_sha256": sha256(checkpoint_path),
                         "joint_config_sha256": binding["config_sha256"],
                         "joint_checkpoint_sha256": binding["best_sha256"]}
    return result


def load_seed(path: Path, seed: int,
              parent_plan_root: Path | None = None) -> tuple[dict, dict]:
    report = read_json(path)
    if (report.get("status") != "complete" or
            report.get("stage") != "paired_grouped_joint_development_comparison"):
        raise ValueError(f"Grouped seed {seed} comparison is incomplete")
    replay = path.parent
    provenance_path = replay / "provenance.json"
    status_path = replay / "status.json"
    if (sha256(provenance_path) != report["replay_provenance_sha256"] or
            sha256(status_path) != report["replay_status_sha256"] or
            read_json(status_path).get("status") != "complete"):
        raise ValueError(f"Grouped seed {seed} replay differs from comparison")
    provenance = read_json(provenance_path)
    if (provenance.get("stage") != "grouped_common_device_joint_replay" or
            provenance.get("validation_scope") != "all"):
        raise ValueError(f"Grouped seed {seed} is not a complete development replay")
    if parent_plan_root is not None:
        local_parent_bindings(path, seed, provenance, parent_plan_root)
    else:
        for model in ("a1", "b0"):
            parent = Path(provenance["artifact_roots"][model + "_parent"])
            config = read_json(parent / "config.json")
            protocol = config.get("comparison_protocol", {})
            if (protocol.get("system") != model.upper() or
                    protocol.get("seed") != seed or
                    protocol.get("confirmation_rows_used") != 0):
                raise ValueError(f"Grouped seed {seed} {model} parent is not a clean independent run")
    if set(report["analyses"]) != set(SCOPES):
        raise ValueError(f"Grouped seed {seed} scope roster differs")
    return report, provenance


def summarize(reports: dict[int, dict], scope: str) -> dict:
    members = {seed: report["analyses"][scope] for seed, report in reports.items()}
    metrics = set.intersection(*(set(member["metrics"]) for member in members.values()))
    if any(set(member["metrics"]) != metrics for member in members.values()):
        raise ValueError(f"Grouped {scope} metric roster differs across seeds")
    counts = {"rows": {str(seed): member["rows"] for seed, member in members.items()},
              "subject_groups": {str(seed): member["subject_groups"]
                                 for seed, member in members.items()},
              "informative_rows": {str(seed): member["informative_rows"]
                                   for seed, member in members.items()}}
    for name in ("rows", "subject_groups"):
        if len(set(counts[name].values())) != 1:
            raise ValueError(f"Grouped {scope} {name} differs across seeds")
    output = {"support": counts, "metrics": {}}
    for name in sorted(metrics):
        observed = {seed: members[seed]["metrics"][name] for seed in members}
        values = {key: [observed[seed][key] for seed in sorted(observed)]
                  for key in ("a1", "b0", "delta_a1_minus_b0")}
        if any(any(value is None for value in values[key]) for key in values):
            output["metrics"][name] = {"status": "insufficient_support",
                                       "per_seed": {str(seed): observed[seed] for seed in sorted(observed)}}
            continue
        differences = values["delta_a1_minus_b0"]
        direction = -1 if name in LOWER_IS_BETTER else 1
        output["metrics"][name] = {
            "status": "summarized", "per_seed": {str(seed): observed[seed] for seed in sorted(observed)},
            "mean_a1": sum(values["a1"]) / 3,
            "mean_b0": sum(values["b0"]) / 3,
            "mean_delta_a1_minus_b0": sum(differences) / 3,
            "delta_range": [min(differences), max(differences)],
            "favorable_seed_count": sum(direction * value > 0 for value in differences),
            "same_favorable_direction_all_three": all(direction * value > 0 for value in differences),
        }
    return output


def development_gate(summary: dict) -> dict:
    event = summary["selection_event"]["metrics"]
    contrast = event["known_contrast_accuracy"]
    regret = event["regret"]
    checkability = event["checkability_loss_rate"]
    if any(item["status"] != "summarized" for item in (contrast, regret, checkability)):
        return {"status": "inconclusive", "reason": "Metric denominator or informative contrast missing"}
    b0_regret = regret["mean_b0"]
    if b0_regret <= 1e-9:
        return {"status": "inconclusive", "reason": "B0 regret is negligible; relative reduction is unstable",
                "absolute_regret_delta": regret["mean_delta_a1_minus_b0"]}
    relative_reduction = -regret["mean_delta_a1_minus_b0"] / b0_regret
    criteria = {
        "mean_known_contrast_gain_at_least_2pp": contrast["mean_delta_a1_minus_b0"] >= 0.02,
        "mean_relative_regret_reduction_at_least_5pct": relative_reduction >= 0.05,
        "checkability_loss_not_worse": checkability["mean_delta_a1_minus_b0"] <= 0,
        "contrast_direction_all_three": contrast["same_favorable_direction_all_three"],
        "regret_direction_all_three": regret["same_favorable_direction_all_three"],
    }
    return {"status": "exploratory_resource_gate_pass" if all(criteria.values())
            else "exploratory_resource_gate_fail",
            "criteria": criteria, "relative_regret_reduction": relative_reduction,
            "interpretation": "Development resource-allocation gate, not a confirmation claim or significance test."}


def run(args: argparse.Namespace) -> None:
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    paths = {42: Path(args.seed42).resolve(), 43: Path(args.seed43).resolve(),
             44: Path(args.seed44).resolve()}
    parent_root_arg = getattr(args, "parent_plan_root", None)
    parent_root = Path(parent_root_arg).resolve() if parent_root_arg else None
    loaded = {seed: load_seed(path, seed, parent_root)
              for seed, path in paths.items()}
    reports = {seed: pair[0] for seed, pair in loaded.items()}
    provenances = {seed: pair[1] for seed, pair in loaded.items()}
    for key in ("source_keys_sha256", "subject_role_map_sha256",
                "parquet_sha256", "rows_by_role", "subjects_by_role"):
        values = [reports[seed]["metadata"][key] for seed in sorted(reports)]
        if values[1:] != values[:-1]:
            raise ValueError(f"Grouped paired seed populations differ: {key}")
    for key in ("unit", "paired", "strata", "draws", "seed"):
        values = [reports[seed]["bootstrap"][key] for seed in sorted(reports)]
        if values[1:] != values[:-1]:
            raise ValueError(f"Grouped paired bootstrap protocol differs: {key}")
    if len({provenances[seed]["source_commit"] for seed in provenances}) != 1:
        raise ValueError("Grouped full-seed source commits differ")
    if len({reports[seed]["source_sha256"] for seed in reports}) != 1:
        raise ValueError("Grouped paired comparison implementations differ")
    summaries = {scope: summarize(reports, scope) for scope in SCOPES}
    result = {
        "status": "complete", "stage": "three_independent_grouped_joint_seed_summary",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__).resolve()),
        "independent_seeds": [42, 43, 44],
        "analysis_sha256": {str(seed): sha256(paths[seed]) for seed in sorted(paths)},
        "source_keys_sha256": reports[42]["metadata"]["source_keys_sha256"],
        "subject_role_map_sha256": reports[42]["metadata"]["subject_role_map_sha256"],
        "parent_binding": ("local_plan_and_joint_hashes" if parent_root is not None
                           else "source_absolute_paths"),
        "summaries": summaries,
        "event_development_gate": development_gate(summaries),
        "interpretation_limit": "Three independent full-parent seeds on the frozen grouped checkpoint-selection distribution. Do not pool candidate labels as independent observations or treat this as sealed confirmation.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "seeds": [42, 43, 44],
                      "event_gate": result["event_development_gate"]["status"]},
                     sort_keys=True), flush=True)


def parser() -> argparse.Namespace:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--seed42", required=True)
    result.add_argument("--seed43", required=True)
    result.add_argument("--seed44", required=True)
    result.add_argument("--parent-plan-root",
                        help="A30 worktree holding all three verified parent pairs")
    result.add_argument("--output", required=True)
    return result.parse_args()


if __name__ == "__main__":
    run(parser())
