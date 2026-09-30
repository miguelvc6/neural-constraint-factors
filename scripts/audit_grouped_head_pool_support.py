#!/usr/bin/env python3
"""Audit fixed candidate-pool support behind grouped event head losses.

Reads only the frozen expressible development cache and completed seed heads.
It does not train, select checkpoints, or inspect sealed confirmation rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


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


def load_probe(repository: Path):
    sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
    path = repository / "scripts" / "train_factor_consequence_probe.py"
    spec = importlib.util.spec_from_file_location("grouped_pool_support_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen consequence probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, sha256(path)


def selected_rows(head: Path, source: dict, population: int) -> tuple[dict, dict]:
    status_path = head / "status.json"
    status = read_json(status_path)
    path = head / "validation_rows.jsonl"
    if status.get("status") != "complete" or sha256(path) != status["validation_rows_sha256"]:
        raise ValueError(f"Head row receipt is incomplete or changed: {head}")
    selected = {}
    for line in path.open():
        row = json.loads(line)
        if row["method"] != "learned":
            continue
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if identity["split"] != "val" or not 0 <= index < population or index in selected:
            raise ValueError(f"Invalid or repeated learned head row: {head}/{index}")
        for name in ("source_key", "source_index", "constraint_type"):
            if identity[name] != source[name][index]:
                raise ValueError(f"Head/source identity differs: {head}/{index}/{name}")
        selected[index] = row["selection"]["0.0"]
    if len(selected) != population:
        raise ValueError(f"Head selected population is incomplete: {head}")
    return selected, {
        "status_sha256": sha256(status_path),
        "validation_rows_sha256": status["validation_rows_sha256"],
        "best_checkpoint_sha256": status["best_checkpoint_sha256"],
    }


def row_evidence(row: dict, a1: dict, b0: dict, probe) -> dict:
    import torch
    import torch.nn.functional as F

    outcome = row["candidate_outcome"]
    pre = row["pre_outcome"]
    primary = int(row["primary_factor_index"])
    if outcome.ndim != 2 or primary < 0 or primary >= outcome.shape[1]:
        raise ValueError("Invalid cached candidate outcome dimensions")
    truth = F.one_hot(outcome, 3).float()
    risks = probe.candidate_risks(truth, row)
    lost = ((outcome == 2) & (pre != 2)).sum(dim=1)
    eppf = (outcome[:, primary] == 1) & row["base_preserved"].bool()
    secondary = (pre == 1).clone()
    secondary[primary] = False
    regressions = ((outcome == 0) & secondary).sum(dim=1)
    safe = eppf & (lost == 0)
    fully_safe = safe & (regressions == 0)
    minimum = float(risks.min())
    safe_risk = float(risks[safe].min()) if bool(safe.any()) else None
    minrisk_safe = safe_risk is not None and safe_risk <= minimum + 1e-6

    def check_selection(name: str, selected: dict) -> dict:
        index = int(selected["candidate_index"])
        if not 0 <= index < len(outcome):
            raise ValueError(f"{name} selects outside fixed candidate pool")
        chosen = outcome[index]
        observed = {
            "lost": int(lost[index]),
            "eppf": int(eppf[index]),
            "risk": float(risks[index]),
            "lost_previolated": int(((pre == 0) & (chosen == 2)).sum()),
            "lost_presatisfied": int(((pre == 1) & (chosen == 2)).sum()),
        }
        if (observed["lost"] != int(selected["lost_checkable"])
                or observed["eppf"] != int(selected["eppf"])
                or abs(observed["risk"] - float(selected["risk"])) > 1e-5
                or abs(minimum - float(selected["oracle_risk"])) > 1e-5):
            raise ValueError(f"{name} head selection differs from fixed candidate cache")
        if observed["lost"] != observed["lost_previolated"] + observed["lost_presatisfied"]:
            raise ValueError(f"{name} lost-checkability pre-state decomposition differs")
        return observed

    return {
        "a1": check_selection("a1", a1),
        "b0": check_selection("b0", b0),
        "any_eppf": bool(eppf.any()),
        "safe_eppf": bool(safe.any()),
        "fully_safe_eppf": bool(fully_safe.any()),
        "safe_eppf_at_minrisk": minrisk_safe,
        "fully_safe_eppf_at_minrisk": bool((fully_safe & (risks <= minimum + 1e-6)).any()),
        "minimum_risk": minimum,
        "minimum_safe_risk": safe_risk,
    }


def add(counter: Counter, evidence: dict) -> None:
    counter["rows"] += 1
    for name in ("any_eppf", "safe_eppf", "fully_safe_eppf",
                 "safe_eppf_at_minrisk", "fully_safe_eppf_at_minrisk"):
        counter[name + "_rows"] += evidence[name]
    safe_risk = evidence["minimum_safe_risk"]
    if safe_risk is not None:
        counter["safe_eppf_no_higher_risk_than_a1_rows"] += (
            safe_risk <= evidence["a1"]["risk"] + 1e-6)
        counter["safe_eppf_no_higher_risk_than_b0_rows"] += (
            safe_risk <= evidence["b0"]["risk"] + 1e-6)
    for model in ("a1", "b0"):
        chosen = evidence[model]
        counter[model + "_eppf_rows"] += chosen["eppf"]
        counter[model + "_loss_rows"] += chosen["lost"] > 0
        for name in ("lost", "lost_previolated", "lost_presatisfied"):
            counter[model + "_" + name + "_factors"] += chosen[name]


def audit(repository: Path, study: Path, seed: int) -> dict:
    import pyarrow.parquet as pq

    seed_dir = study / f"seed{seed}"
    val_root = seed_dir / "cache_val"
    manifest_path = val_root / "val" / "manifest.json"
    manifest = read_json(manifest_path)
    samples = manifest["samples"]
    a1_sample, b0_sample = samples["a1"], samples["b0"]
    for name in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
        if a1_sample[name] != b0_sample[name]:
            raise ValueError(f"A1/B0 selection source differs: {name}")
    parquet_path = repository / a1_sample["source_parquet"]
    if sha256(parquet_path) != a1_sample["parquet_sha256"]:
        raise ValueError("Selection Parquet hash differs from cache manifest")
    fields = ("source_key", "source_index", "constraint_type", "grouped_partition_role")
    table = pq.read_table(parquet_path, columns=list(fields))
    if table.num_rows != a1_sample["sample_rows"] or table.num_rows != a1_sample["population_rows"]:
        raise ValueError("Selection Parquet size differs from cache manifest")
    source = {name: table[name].to_pylist() for name in fields}
    heads = {}
    selected = {}
    for model in ("a1", "b0"):
        selected[model], heads[model] = selected_rows(
            seed_dir / f"head_{model}", source, table.num_rows)

    probe, probe_hash = load_probe(repository)
    cache = probe.Cache(val_directory=val_root, validation_only=True)
    cohorts = defaultdict(Counter)
    seen = set()
    event_indices = []
    for row in cache.rows("val"):
        identity = row["identity"]
        index = int(identity["split_row_index"])
        if index < 0 or index >= table.num_rows or index in seen:
            raise ValueError("Cache validation row index is invalid or repeated")
        for name in ("source_key", "source_index", "constraint_type"):
            if identity[name] != source[name][index]:
                raise ValueError(f"Cache/source identity differs: {index}/{name}")
        seen.add(index)
        if source["grouped_partition_role"][index] != "selection_event":
            continue
        if identity["constraint_type"] != "conflictWith":
            raise ValueError("Event selection row has wrong primary family")
        event_indices.append(index)
        evidence = row_evidence(row, selected["a1"][index], selected["b0"][index], probe)
        add(cohorts["event_all"], evidence)
        a1, b0 = evidence["a1"], evidence["b0"]
        if a1["lost"]:
            add(cohorts["event_a1_loss"], evidence)
            if not b0["lost"]:
                add(cohorts["event_a1_only_loss"], evidence)
                if a1["eppf"]:
                    add(cohorts["event_a1_only_eppf_loss"], evidence)
        if b0["lost"]:
            add(cohorts["event_b0_loss"], evidence)
        if len(seen) % 1000 == 0:
            print(json.dumps({"stage": "candidate_pool_audit", "checked_rows": len(seen),
                              "event_rows": cohorts["event_all"]["rows"]}), flush=True)
    if len(seen) != table.num_rows or len(event_indices) != 7510:
        raise ValueError("Cache rows do not cover the frozen grouped selection population")
    provenance = json.dumps(cache.provenance, sort_keys=True, separators=(",", ":"))
    return {
        "status": "complete",
        "stage": "grouped_head_event_fixed_pool_support_diagnostic",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                  cwd=repository, text=True).strip(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "frozen_probe_sha256": probe_hash,
        "seed": seed,
        "selection_parquet": a1_sample["source_parquet"],
        "selection_parquet_sha256": a1_sample["parquet_sha256"],
        "cache_manifest_sha256": sha256(manifest_path),
        "cache_provenance_sha256": hashlib.sha256(provenance.encode()).hexdigest(),
        "heads": heads,
        "b0_proposal_prior_weight": 0.0,
        "cohorts": {name: dict(counts) for name, counts in cohorts.items()},
        "event_row_indices_sha256": hashlib.sha256(
            json.dumps(sorted(event_indices), separators=(",", ":")).encode()).hexdigest(),
        "interpretation_limit": "One-seed development head and finite-pool diagnostic. It cannot establish generalization, factual correctness, or a factor-pathway causal effect; joint replay and the three-seed gate remain authoritative.",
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
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "seed": args.seed,
                      "cohorts": result["cohorts"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
