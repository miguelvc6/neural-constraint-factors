#!/usr/bin/env python3
"""Audit a completed grouped consequence head by frozen selection role.

This is a read-only development diagnostic. The paired joint replay, rather
than this head audit, decides the predeclared architecture-promise gate. The
selection prior weight multiplies the frozen B0 proposal log score; the
base-disappearance cost is a separate fixed term in the candidate risk.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


ROLES = ("selection_event", "selection_ordinary")
DEFAULT_PRIOR_WEIGHT = "0.05"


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


def summarize(rows: list[dict], prior_weight: str) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty grouped role")
    selected = [row["selection"][prior_weight] for row in rows]
    contrasts = [float(row["known_contrast_accuracy"]) for row in rows
                 if row["known_contrast_accuracy"] is not None]
    lost = sum(int(row["lost_checkable"]) for row in selected)
    pre = sum(int(row["pre_checkable"]) for row in selected)
    regressions = sum(int(row["secondary_regressions"]) for row in selected)
    eligible = sum(int(row["secondary_eligible"]) for row in selected)
    return {
        "rows": len(rows),
        "informative_rows": len(contrasts),
        "known_contrast_row_mean": sum(contrasts) / len(contrasts) if contrasts else None,
        "eppf": sum(float(row["eppf"]) for row in selected) / len(rows),
        "regret": sum(float(row["regret"]) for row in selected) / len(rows),
        "primary_fix": sum(float(row["primary_fix"]) for row in selected) / len(rows),
        "base_preserved": sum(float(row["base_preserved"]) for row in selected) / len(rows),
        "checkability_loss_rate": lost / pre if pre else None,
        "lost_checkable": lost,
        "pre_checkable": pre,
        "secondary_regression_rate": regressions / eligible if eligible else None,
        "secondary_regressions": regressions,
        "secondary_eligible": eligible,
    }


def close(actual: float | None, expected: float | None, name: str) -> None:
    if actual is None or expected is None:
        if actual != expected:
            raise ValueError(f"Grouped head {name} differs: {actual} != {expected}")
    elif abs(actual - expected) > 1e-6:
        raise ValueError(f"Grouped head {name} differs: {actual} != {expected}")


def audit(repository: Path, study: Path, seed: int, model: str,
          prior_weight: str) -> dict:
    import pyarrow.parquet as pq

    head = study / f"seed{seed}" / f"head_{model}"
    cache = study / f"seed{seed}" / "cache_val" / "val" / "manifest.json"
    status = read_json(head / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Grouped {model} head is not complete")
    for name, receipt in (("best.pt", "best_checkpoint_sha256"),
                          ("summary.json", "summary_sha256"),
                          ("validation_rows.jsonl", "validation_rows_sha256")):
        if sha256(head / name) != status.get(receipt):
            raise ValueError(f"Grouped {model} head artifact differs: {name}")
    summary = read_json(head / "summary.json")
    if summary.get("status") != "complete" or summary.get("best_epoch") != status.get("best_epoch"):
        raise ValueError("Grouped head summary differs from the selected checkpoint")
    manifest = read_json(cache)
    samples = manifest["samples"]
    a1, b0 = samples["a1"], samples["b0"]
    for field in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
        if a1[field] != b0[field]:
            raise ValueError(f"Grouped A1/B0 validation cache {field} differs")
    parquet = repository / a1["source_parquet"]
    if sha256(parquet) != a1["parquet_sha256"]:
        raise ValueError("Grouped selection Parquet differs from the validation cache")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "constraint_type", "grouped_partition_role"])
    if table.num_rows != a1["population_rows"] or a1["sample_rows"] != table.num_rows:
        raise ValueError("Grouped selection/cache population differs")
    columns = {name: table[name].to_pylist() for name in table.column_names}
    by_role = defaultdict(list)
    observed = set()
    for line in (head / "validation_rows.jsonl").open():
        row = json.loads(line)
        if row["method"] != "learned":
            continue
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if identity["split"] != "val" or index < 0 or index >= table.num_rows or index in observed:
            raise ValueError("Grouped learned head row index is invalid or repeated")
        for field in ("source_key", "source_index", "constraint_type"):
            if identity[field] != columns[field][index]:
                raise ValueError(f"Grouped learned head identity differs: {field}:{index}")
        role = columns["grouped_partition_role"][index]
        if role not in ROLES or (role == "selection_event" and
                                identity["constraint_type"] != "conflictWith"):
            raise ValueError("Grouped learned head row has an invalid role")
        if prior_weight not in row["selection"]:
            raise ValueError("Grouped learned head row lacks the selected prior weight")
        observed.add(index)
        by_role[role].append(row)
    if len(observed) != table.num_rows or set(by_role) != set(ROLES):
        raise ValueError("Grouped learned head rows do not cover the selection population")
    role_metrics = {role: summarize(by_role[role], prior_weight) for role in ROLES}
    all_metrics = summarize([row for role in ROLES for row in by_role[role]],
                            prior_weight)
    learned = summary["metrics"]["learned"]
    selected = learned["selection"][prior_weight]
    for name in ("eppf", "regret", "primary_fix", "base_preserved"):
        close(all_metrics[name], selected[name], name)
    close(all_metrics["known_contrast_row_mean"], learned["known_contrast_accuracy"],
          "known_contrast_accuracy")
    close(all_metrics["checkability_loss_rate"],
          selected["checkability_loss_rate"]["value"], "checkability_loss_rate")
    close(all_metrics["secondary_regression_rate"],
          selected["secondary_regression_rate"]["value"], "secondary_regression_rate")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                            cwd=repository, text=True).strip()
    return {
        "status": "complete",
        "stage": "grouped_consequence_head_role_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "audit_source_sha256": sha256(Path(__file__).resolve()),
        "seed": seed,
        "model": model,
        "b0_proposal_prior_weight": float(prior_weight),
        "head_status_sha256": sha256(head / "status.json"),
        "best_checkpoint_sha256": status["best_checkpoint_sha256"],
        "summary_sha256": status["summary_sha256"],
        "validation_rows_sha256": status["validation_rows_sha256"],
        "cache_manifest_sha256": sha256(cache),
        "selection_parquet": a1["source_parquet"],
        "selection_parquet_sha256": a1["parquet_sha256"],
        "best_epoch": status["best_epoch"],
        "all": all_metrics,
        "by_role": role_metrics,
        "interpretation_limit": "Development-set head diagnostic; the predeclared architecture gate uses paired full joint replay across three independent seeds.",
    }


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    study = (repository / args.study_root).resolve()
    result = audit(repository, study, args.seed, args.model, args.prior_weight)
    if args.output:
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                        allow_nan=False) + "\n")
        temporary.replace(output)
    print(json.dumps({"status": "complete", "seed": args.seed, "model": args.model,
                      "b0_proposal_prior_weight": result["b0_proposal_prior_weight"],
                      "all": result["all"], "by_role": result["by_role"]},
                     sort_keys=True), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--study-root", default=".runtime/factor-consequence-20260928/grouped_full_consequence_v1")
    result.add_argument("--seed", type=int, required=True)
    result.add_argument("--model", choices=("a1", "b0"), required=True)
    result.add_argument("--prior-weight", choices=("0.0", "0.05"),
                        default=DEFAULT_PRIOR_WEIGHT)
    result.add_argument("--output")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
