#!/usr/bin/env python3
"""Compare frozen-head safe-repair score aggregation on grouped development rows.

All score forms are fixed before this replay. The study uses the same heads,
candidate pools, exact base-preservation mask, and symbolic outcomes as prior
seed-42 readouts; it does not fit a score or inspect confirmation data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
ROLES = {"selection_event": 7510, "selection_ordinary": 612}
FORMS = ("max_min", "max_product", "noisy_or_product")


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


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_event_source(path: Path):
    if sha256(path) != EVENT_SOURCE_SHA256:
        raise ValueError("Frozen event score source differs")
    spec = importlib.util.spec_from_file_location("repairability_score_event", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load event probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def score_row(row: dict, probabilities, event_source) -> dict:
    import torch

    original = event_source.evaluate_row(row, probabilities)
    primary = int(row["primary_factor_index"])
    known = row["pre_outcome"] != 2
    required = [probabilities[:, primary, 1]]
    for factor in range(row["candidate_outcome"].shape[1]):
        if factor != primary and bool(known[factor]):
            required.append(1.0 - probabilities[:, factor, 2])
    components = torch.stack(required, dim=1)
    valid = row["base_preserved"].bool()
    minimum = torch.where(valid, components.min(dim=1).values, 0.0)
    product = torch.where(valid, components.prod(dim=1), 0.0)
    minimum_values = [float(value) for value in minimum]
    if any(abs(a - b) > 1e-7 for a, b in zip(
            minimum_values, original["candidate_scores"])):
        raise ValueError("Max-min score differs from prior completed replay")
    product_values = [float(value) for value in product]
    graph_scores = {
        "max_min": max(minimum_values),
        "max_product": max(product_values),
        "noisy_or_product": float(1.0 - torch.prod(1.0 - product)),
    }
    safe = original["candidate_safe_labels"]
    selected_min = int(minimum.argmax())
    selected_product = int(product.argmax())
    pairs = {}
    for name, values in (("max_min", minimum_values),
                         ("max_product", product_values)):
        pairs[name] = event_source.pair_accuracy(
            [score for score, good in zip(values, safe) if good],
            [score for score, good in zip(values, safe) if not good])
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.000001
           for value in graph_scores.values()):
        raise ValueError("Invalid graph repairability score")
    return {
        "source_key": original["source_key"],
        "source_index": original["source_index"],
        "safe_exists": original["safe_exists"],
        "safe_candidates": original["safe_candidates"],
        "graph_scores": graph_scores,
        "safe_vs_other_pair_accuracy": pairs,
        "selected_safe": {"max_min": safe[selected_min],
                          "max_product": safe[selected_product]},
        "selected_checkability_loss": {
            "max_min": original["selected_checkability_loss"],
            "max_product": bool(((row["candidate_outcome"][selected_product] == 2)
                                 & known).any())},
        "candidate_min_scores": minimum_values,
        "candidate_product_scores": product_values,
    }


def summarize(items: list[dict], event_source) -> dict:
    supported = [item for item in items if item["safe_exists"]]
    result = {"rows": len(items), "safe_supported_rows": len(supported)}
    for form in FORMS:
        result[form] = {
            "graph_safe_support_auroc": event_source.rank_auc([
                {"graph_score": item["graph_scores"][form],
                 "safe_exists": item["safe_exists"]} for item in items]),
        }
        if form in ("max_min", "max_product"):
            pairs = [item["safe_vs_other_pair_accuracy"][form] for item in items
                     if item["safe_vs_other_pair_accuracy"][form] is not None]
            result[form].update({
                "mean_safe_vs_other_pair_accuracy": statistics.mean(pairs)
                if pairs else None,
                "selected_safe_on_supported": sum(
                    item["selected_safe"][form] for item in supported),
                "selected_checkability_loss_rows": sum(
                    item["selected_checkability_loss"][form] for item in items),
            })
    return result


def read_completed_rows(directory: Path) -> tuple[dict, dict[str, dict[str, dict]]]:
    status = read_json(directory / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Prior probe incomplete: {directory}")
    rows = {}
    for arm in ("a1", "b0"):
        path = directory / f"{arm}_rows.jsonl"
        if sha256(path) != status[f"{arm}_rows.jsonl_sha256"]:
            raise ValueError("Prior probe row receipt differs")
        items = [json.loads(line) for line in path.open()]
        rows[arm] = {str(item["source_key"]): item for item in items}
        if len(rows[arm]) != len(items):
            raise ValueError("Repeated prior probe source key")
    return status, rows


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import torch

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    event_source_path = Path(args.event_probe_source).resolve()
    prior = {role: Path(getattr(args, role + "_probe_directory")).resolve()
             for role in ROLES}
    output = Path(args.output_directory).resolve()
    if (output.exists() or any(not item.is_relative_to(repository) for item in
            (study, event_source_path, output, *prior.values()))):
        raise ValueError("Inputs and fresh output must remain inside repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        event_source = load_event_source(event_source_path)
        probe = event_source.load_probe(repository)
        seed = study / f"seed{args.seed}"
        cache = probe.Cache(train_directory=seed / "cache_train",
                            val_directory=seed / "cache_val")
        prior_status, prior_rows = {}, {}
        for role, directory in prior.items():
            prior_status[role], prior_rows[role] = read_completed_rows(directory)
            provenance = read_json(directory / "provenance.json")
            if (sha256(directory / "provenance.json") !=
                    prior_status[role]["provenance.json_sha256"] or
                    provenance["cache_provenance"] != cache.provenance):
                raise ValueError(f"Prior {role} provenance differs")
        manifest_path = seed / "cache_val" / "val" / "manifest.json"
        manifest = read_json(manifest_path)
        parquet = repository / manifest["samples"]["a1"]["source_parquet"]
        if sha256(parquet) != manifest["samples"]["a1"]["parquet_sha256"]:
            raise ValueError("Selection Parquet differs")
        table = pq.read_table(parquet, columns=["source_key", "source_index",
                                                "constraint_type", "grouped_partition_role"])
        source = table.to_pydict()
        heads = {arm: event_source.load_head(probe, seed / ("head_" + arm),
                                            arm, cache, torch.device("cpu"))
                 for arm in ("a1", "b0")}
        records = {role: {arm: [] for arm in ("a1", "b0")} for role in ROLES}
        seen = set()
        with torch.no_grad():
            for number, row in enumerate(cache.rows("val"), 1):
                identity = row["identity"]
                index = int(identity["split_row_index"])
                if not 0 <= index < table.num_rows or index in seen:
                    raise ValueError("Invalid or repeated selection row")
                seen.add(index)
                for field in ("source_key", "source_index", "constraint_type"):
                    if identity[field] != source[field][index]:
                        raise ValueError(f"Cache/source identity differs: {index}/{field}")
                role = source["grouped_partition_role"][index]
                if role not in ROLES or identity["constraint_type"] != "conflictWith":
                    continue
                for arm, (head, statistics, _receipt) in heads.items():
                    features, families, _ = probe.prepare_row(
                        row, arm, statistics, torch.device("cpu"))
                    probabilities = probe.probabilities_checked(
                        head(features, families), statistics["weights"],
                        families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                    record = score_row(row, probabilities, event_source)
                    saved = prior_rows[role][arm][record["source_key"]]
                    for field in ("source_index", "safe_exists", "safe_candidates",
                                  "candidate_min_scores"):
                        expected = saved["candidate_scores"] if field == "candidate_min_scores" else saved[field]
                        observed = record[field]
                        if field == "candidate_min_scores":
                            if any(abs(a-b)>1e-7 for a,b in zip(observed,expected)):
                                raise ValueError("Prior candidate score differs")
                        elif observed != expected:
                            raise ValueError(f"Prior probe row differs: {field}")
                    records[role][arm].append(record)
                if number % 4000 == 0:
                    print(json.dumps({"checked_selection_rows": number}), flush=True)
        if len(seen) != table.num_rows:
            raise ValueError("Incomplete selection cache coverage")
        summaries = {}
        for role, expected in ROLES.items():
            summaries[role] = {}
            for arm, items in records[role].items():
                if len(items) != expected or set(item["source_key"] for item in items) != set(prior_rows[role][arm]):
                    raise ValueError(f"Incomplete {role}/{arm} score replay")
                summaries[role][arm] = summarize(items, event_source)
                path = output / f"{role}_{arm}_rows.jsonl"
                with path.open("w") as stream:
                    for item in items:
                        stream.write(json.dumps(item, sort_keys=True,
                                                allow_nan=False) + "\n")
        write_json(output / "summary.json", summaries)
        write_json(output / "provenance.json", {
            "stage": "exploratory_grouped_repairability_score_form_sensitivity",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
            "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "event_source_sha256": EVENT_SOURCE_SHA256,
            "cache_provenance": cache.provenance,
            "selection_manifest_sha256": sha256(manifest_path),
            "selection_parquet_sha256": sha256(parquet),
            "prior_status_sha256": {role: sha256(path / "status.json")
                                    for role, path in prior.items()},
            "head_receipts": {arm: receipt for arm, (_head, _stats, receipt)
                              in heads.items()},
            "forms": list(FORMS),
            "interpretation_limit": "Post-result development score-form sensitivity with fixed heads and candidate pools; any favorable form is selected after inspecting development data and cannot replace the frozen gate or sealed confirmation.",
        })
        names = ["summary.json", "provenance.json"] + [
            f"{role}_{arm}_rows.jsonl" for role in ROLES for arm in ("a1", "b0")]
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in names},
        })
        print(json.dumps({"status": "complete", "summaries": summaries},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__,
                                            "error": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--selection_event-probe-directory", required=True)
    parser.add_argument("--selection_ordinary-probe-directory", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
