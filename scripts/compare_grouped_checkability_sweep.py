#!/usr/bin/env python3
"""Pair the exploratory grouped checkability-policy sweep by subject."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


RUNTIME = Path(".runtime/factor-consequence-20260928")
PAIRED_HELPER = RUNTIME / "compare_grouped_joint_replay.py"
PAIRED_HELPER_SHA256 = "d83d2165106ae2b8d0d3f14a1df2de7f3fb640d6aa68a68d71925f1f331e3344"
COEFFICIENTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
FIELDS = ("rows", "repairs", "safe_repairs", "lost_factors", "pre_checkable",
          "risk_sum", "regret_sum")
METRICS = ("eppf", "safe_eppf", "unsafe_eppf", "checkability_loss_rate",
           "loss_given_repair", "mean_risk", "mean_regret")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def load_helper(path: Path):
    if sha256(path) != PAIRED_HELPER_SHA256:
        raise ValueError("Paired helper differs from original analysis")
    spec = importlib.util.spec_from_file_location("grouped_checkability_sweep_paired", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load paired helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path, expected_sha256: str) -> dict[str, dict]:
    if sha256(path) != expected_sha256:
        raise ValueError(f"Sweep row receipt differs: {path}")
    rows = {}
    for line in path.open():
        row = json.loads(line)
        key = str(row["identity"]["source_key"])
        if key in rows:
            raise ValueError(f"Repeated sweep source key: {key}")
        rows[key] = row
    return rows


def metrics(totals) -> dict[str, float]:
    rows, repairs, safe, lost, pre, risk, regret = totals
    if min(rows, repairs, pre) <= 0:
        raise ValueError("Paired sample has no rows, repairs or checkable factors")
    return {
        "eppf": repairs / rows,
        "safe_eppf": safe / rows,
        "unsafe_eppf": (repairs - safe) / rows,
        "checkability_loss_rate": lost / pre,
        "loss_given_repair": (repairs - safe) / repairs,
        "mean_risk": risk / rows,
        "mean_regret": regret / rows,
    }


def run(args: argparse.Namespace) -> None:
    import numpy as np

    if args.draws <= 0:
        raise ValueError("Bootstrap draw count must be positive")
    repository = Path(args.repository_root).resolve()
    replay = Path(args.replay_directory).resolve()
    sweep = Path(args.sweep_directory).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or
            any(not path.is_relative_to(repository) for path in (replay, sweep, output))):
        raise ValueError("Inputs and new output must stay within the repository")
    helper_path = repository / PAIRED_HELPER
    helper = load_helper(helper_path)
    original_provenance = helper.replay_receipt(replay)
    original_pairs = helper.pair_rows(replay)
    metadata, metadata_receipt = helper.metadata(repository, original_provenance,
                                                original_pairs)
    status_path = sweep / "status.json"
    provenance_path = sweep / "provenance.json"
    status = read_json(status_path)
    provenance = read_json(provenance_path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (status.get("status") != "complete" or
            sha256(provenance_path) != status["provenance.json_sha256"] or
            provenance.get("stage") != "exploratory_grouped_joint_checkability_policy_sweep" or
            provenance.get("source_commit") != commit or
            provenance.get("source_replay_status_sha256") != sha256(replay / "status.json") or
            provenance.get("source_replay_provenance_sha256") != sha256(replay / "provenance.json") or
            provenance.get("grouped_role_receipt") != original_provenance["grouped_role_receipt"] or
            provenance.get("coefficients") != list(COEFFICIENTS) or
            provenance.get("event_rows") != 7510):
        raise ValueError("Completed sweep provenance differs from frozen replay")
    rows = {}
    summaries = {}
    for arm in ("a1", "b0"):
        name = arm + "_rows.jsonl"
        rows[arm] = read_rows(sweep / name, status[name + "_sha256"])
        summary_name = arm + "_summary.json"
        if sha256(sweep / summary_name) != status[summary_name + "_sha256"]:
            raise ValueError(f"Sweep summary receipt differs: {arm}")
        summaries[arm] = read_json(sweep / summary_name)
    event_keys = sorted(key for key, item in metadata.items()
                        if item["role"] == "selection_event")
    if len(event_keys) != 7510 or any(set(rows[arm]) != set(event_keys)
                                     for arm in ("a1", "b0")):
        raise ValueError("Sweep event source identities differ")
    subjects = sorted({metadata[key]["subject"] for key in event_keys})
    if len(subjects) != metadata_receipt["subjects_by_role"]["selection_event"]:
        raise ValueError("Sweep event subject count differs")
    index = {subject: i for i, subject in enumerate(subjects)}
    # [subject, arm, coefficient, sufficient statistic]. Repeated rows from
    # one canonical subject stay together in every paired bootstrap draw.
    values = np.zeros((len(subjects), 2, len(COEFFICIENTS), len(FIELDS)), dtype=np.float64)
    for key in event_keys:
        group = index[metadata[key]["subject"]]
        for arm_index, arm in enumerate(("a1", "b0")):
            row = rows[arm][key]
            if row["identity"] != original_pairs[key][arm_index]["identity"]:
                raise ValueError(f"Sweep/original replay row identity differs: {key}")
            for coefficient_index, coefficient in enumerate(COEFFICIENTS):
                selected = row["selection"][str(coefficient)]
                if coefficient == 0.0:
                    expected = original_pairs[key][arm_index]["selection"]["0.0"]
                    if (selected["candidate_index"] != expected["candidate_index"] or
                            selected["eppf"] != expected["eppf"] or
                            selected["lost_checkable"] != expected["lost_checkable"]):
                        raise ValueError(f"Sweep coefficient zero differs: {key}/{arm}")
                values[group, arm_index, coefficient_index] += (
                    1, selected["eppf"], selected["safe_eppf"],
                    selected["lost_checkable"], selected["pre_checkable"],
                    selected["risk"], selected["regret"])
    observed = values.sum(axis=0)
    report = {}
    for j, coefficient in enumerate(COEFFICIENTS):
        key = str(coefficient)
        a1, b0 = (metrics(observed[arm, j]) for arm in (0, 1))
        for arm, current in (("a1", a1), ("b0", b0)):
            for metric in ("eppf", "safe_eppf", "checkability_loss_rate", "mean_regret"):
                if abs(current[metric] - summaries[arm][key][metric]) > 1e-6:
                    raise ValueError(f"Sweep summary differs: {arm}/{key}/{metric}")
        report[key] = {name: {"a1": a1[name], "b0": b0[name],
                              "delta_a1_minus_b0": a1[name] - b0[name]}
                       for name in METRICS}
    rng = np.random.default_rng(args.seed)
    samples = {key: {name: [] for name in METRICS} for key in report}
    for _ in range(args.draws):
        picked = rng.integers(0, len(subjects), size=len(subjects))
        weights = np.bincount(picked, minlength=len(subjects))
        draw = np.einsum("s,sacm->acm", weights, values, optimize=True)
        for j, coefficient in enumerate(COEFFICIENTS):
            key = str(coefficient)
            a1, b0 = (metrics(draw[arm, j]) for arm in (0, 1))
            for name in METRICS:
                samples[key][name].append(a1[name] - b0[name])
    for key in report:
        for name in METRICS:
            report[key][name]["paired_subject_bootstrap_ci95"] = [
                float(np.quantile(samples[key][name], quantile))
                for quantile in (0.025, 0.975)]
            report[key][name]["valid_draws"] = args.draws
    result = {
        "status": "complete", "stage": "exploratory_grouped_checkability_policy_paired_comparison",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "paired_helper_sha256": sha256(helper_path),
        "source_replay_status_sha256": sha256(replay / "status.json"),
        "sweep_status_sha256": sha256(status_path),
        "sweep_provenance_sha256": sha256(provenance_path),
        "sweep_rows_sha256": {arm: status[arm + "_rows.jsonl_sha256"]
                              for arm in ("a1", "b0")},
        "metadata": metadata_receipt,
        "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                      "stratum": "selection_event|conflictWith", "draws": args.draws,
                      "seed": args.seed, "rng": "numpy.default_rng"},
        "coefficients": list(COEFFICIENTS),
        "event_rows": len(event_keys), "event_subject_groups": len(subjects),
        "metrics": report,
        "interpretation_limit": "Post-result development policy sensitivity conditional on one trained seed and shared fixed candidate pool; no coefficient is a new predeclared gate or sealed confirmation result.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "event_rows": len(event_keys),
                      "subject_groups": len(subjects)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--replay-directory", required=True)
    parser.add_argument("--sweep-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=91429)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
