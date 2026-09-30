#!/usr/bin/env python3
"""Explain checkability losses in paired grouped development head outputs.

This read-only diagnostic uses the already selected head checkpoints and the
frozen expressible selection split. It does not enter the joint three-seed gate
or inspect sealed confirmation rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess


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


def checked_selection(row: dict) -> dict:
    selection = row["selection"]["0.0"]
    result = {name: int(selection[name]) for name in
              ("candidate_index", "lost_checkable", "eppf")}
    result.update({name: float(selection[name]) for name in
                   ("risk", "oracle_risk", "regret")})
    if result["lost_checkable"] < 0 or result["regret"] < -1e-7:
        raise ValueError("Invalid selected checkability or regret")
    if abs(result["risk"] - result["oracle_risk"] - result["regret"]) > 1e-5:
        raise ValueError("Selected risk and regret disagree")
    return result


def add_selection(counter: Counter, selection: dict) -> None:
    lost = selection["lost_checkable"]
    minimum = selection["regret"] <= 1e-7
    zero_risk = abs(selection["risk"]) <= 1e-8
    counter["rows"] += 1
    counter["eppf_rows"] += selection["eppf"]
    counter["loss_rows"] += lost > 0
    counter["loss_events"] += lost
    counter["eppf_loss_rows"] += selection["eppf"] and lost > 0
    counter["minrisk_loss_rows"] += minimum and lost > 0
    counter["minrisk_loss_events"] += lost if minimum else 0
    counter["regretful_loss_rows"] += not minimum and lost > 0
    counter["regretful_loss_events"] += lost if not minimum else 0
    counter["risk0_loss_rows"] += zero_risk and lost > 0
    counter["risk0_loss_events"] += lost if zero_risk else 0


def audit(repository: Path, study: Path, seed: int) -> dict:
    import pyarrow.parquet as pq

    seed_dir = study / f"seed{seed}"
    manifest_path = seed_dir / "cache_val" / "val" / "manifest.json"
    manifest = read_json(manifest_path)
    samples = manifest["samples"]
    a1_sample, b0_sample = samples["a1"], samples["b0"]
    for name in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
        if a1_sample[name] != b0_sample[name]:
            raise ValueError(f"A1/B0 selection source differs: {name}")
    parquet_path = repository / a1_sample["source_parquet"]
    if sha256(parquet_path) != a1_sample["parquet_sha256"]:
        raise ValueError("Selection Parquet hash differs from cache manifest")
    columns = ("source_key", "source_index", "constraint_type",
               "grouped_partition_role")
    table = pq.read_table(parquet_path, columns=list(columns))
    if table.num_rows != a1_sample["sample_rows"] or table.num_rows != a1_sample["population_rows"]:
        raise ValueError("Selection Parquet size differs from cache manifest")
    source = {name: table[name].to_pylist() for name in columns}
    roles = source["grouped_partition_role"]
    if set(roles) != {"selection_event", "selection_ordinary"}:
        raise ValueError("Unexpected grouped selection roles")

    records: dict[str, dict[str, dict[int, dict]]] = {}
    head_provenance = {}
    for model in ("a1", "b0"):
        head = seed_dir / f"head_{model}"
        status_path = head / "status.json"
        status = read_json(status_path)
        rows_path = head / "validation_rows.jsonl"
        if status.get("status") != "complete" or sha256(rows_path) != status["validation_rows_sha256"]:
            raise ValueError(f"{model} selected head rows are incomplete or changed")
        methods = ("learned", "exact_symbolic_pool") if model == "a1" else ("learned",)
        by_method: dict[str, dict[int, dict]] = {method: {} for method in methods}
        for line in rows_path.open():
            row = json.loads(line)
            method = row["method"]
            if method not in by_method:
                continue
            identity = row["identity"]
            index = int(identity["split_row_index"])
            if identity["split"] != "val" or index < 0 or index >= table.num_rows:
                raise ValueError("Invalid selected row index")
            for field in ("source_key", "source_index", "constraint_type"):
                if identity[field] != source[field][index]:
                    raise ValueError(f"Selected row identity differs: {model}/{method}/{field}")
            if index in by_method[method]:
                raise ValueError(f"Repeated selected row: {model}/{method}/{index}")
            by_method[method][index] = checked_selection(row)
        for method, selected in by_method.items():
            if len(selected) != table.num_rows:
                raise ValueError(f"Incomplete selected population: {model}/{method}")
        records[model] = by_method
        head_provenance[model] = {
            "status_sha256": sha256(status_path),
            "validation_rows_sha256": status["validation_rows_sha256"],
            "best_checkpoint_sha256": status["best_checkpoint_sha256"],
        }

    totals: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    paired: dict[str, Counter] = defaultdict(Counter)
    for index, role in enumerate(roles):
        a1 = records["a1"]["learned"][index]
        b0 = records["b0"]["learned"][index]
        symbolic = records["a1"]["exact_symbolic_pool"][index]
        for name, selection in (("a1", a1), ("b0", b0), ("exact_symbolic_pool", symbolic)):
            add_selection(totals[role][name], selection)
        if symbolic["regret"] > 1e-7:
            raise ValueError("Exact-symbolic pool selector is not minimum-risk")
        counter = paired[role]
        counter["rows"] += 1
        a_lost, b_lost = a1["lost_checkable"], b0["lost_checkable"]
        if a_lost and not b_lost:
            counter["a1_only_loss_rows"] += 1
            counter["a1_only_loss_events"] += a_lost
            counter["a1_only_loss_minrisk_rows"] += a1["regret"] <= 1e-7
            counter["a1_only_loss_risk0_rows"] += abs(a1["risk"]) <= 1e-8
            counter["symbolic_loses_on_a1_only_loss_rows"] += symbolic["lost_checkable"] > 0
            counter["symbolic_safe_eppf_on_a1_only_loss_rows"] += (
                symbolic["lost_checkable"] == 0 and symbolic["eppf"] == 1)
        elif b_lost and not a_lost:
            counter["b0_only_loss_rows"] += 1
            counter["b0_only_loss_events"] += b_lost
        elif a_lost and b_lost:
            counter["both_loss_rows"] += 1
        else:
            counter["neither_loss_rows"] += 1

    for role in paired:
        for name in totals[role]:
            counter = totals[role][name]
            if counter["loss_rows"] != (counter["minrisk_loss_rows"] +
                                        counter["regretful_loss_rows"]):
                raise ValueError("Selected loss-row decomposition differs")
            if counter["loss_events"] != (counter["minrisk_loss_events"] +
                                          counter["regretful_loss_events"]):
                raise ValueError("Selected loss-event decomposition differs")
    return {
        "status": "complete",
        "stage": "grouped_head_checkability_development_diagnostic",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                  cwd=repository, text=True).strip(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "seed": seed,
        "selection_parquet": a1_sample["source_parquet"],
        "selection_parquet_sha256": a1_sample["parquet_sha256"],
        "cache_manifest_sha256": sha256(manifest_path),
        "heads": head_provenance,
        "b0_proposal_prior_weight": 0.0,
        "by_role": {role: {name: dict(counter) for name, counter in methods.items()}
                    for role, methods in totals.items()},
        "paired_by_role": {role: dict(counter) for role, counter in paired.items()},
        "interpretation_limit": "One-seed development head diagnostic. A minimum-risk selected action can have an equal-risk checkability-safe alternative; only a full candidate-pool audit can distinguish this. Joint replay and three-seed gate remain authoritative.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", default=".runtime/factor-consequence-20260928/grouped_full_consequence_v1")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repository = Path(args.repository_root).resolve()
    study = (repository / args.study_root).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    result = audit(repository, study, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "seed": args.seed,
                      "by_role": result["by_role"],
                      "paired_by_role": result["paired_by_role"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
