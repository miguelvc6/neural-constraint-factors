#!/usr/bin/env python3
"""Apply the frozen event repairability score to ordinary conflictWith rows.

This is a post-result distribution-shift diagnostic on the development
selection split. It does not fit a model or alter the frozen campaign.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


EVENT_PROBE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"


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


def load_event_probe(path: Path):
    if sha256(path) != EVENT_PROBE_SHA256:
        raise ValueError("Frozen event repairability probe source differs")
    spec = importlib.util.spec_from_file_location("ordinary_repairability_event", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load event probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def summarize(items: list[dict], event_probe) -> dict:
    if len(items) != 612:
        raise ValueError("Expected 612 ordinary conflictWith selection rows")
    supported = [item for item in items if item["safe_exists"]]
    mixed = [item["within_safe_vs_harmful_repair_pair_accuracy"] for item in items
             if item["within_safe_vs_harmful_repair_pair_accuracy"] is not None]
    pairs = [item["within_safe_vs_other_pair_accuracy"] for item in items
             if item["within_safe_vs_other_pair_accuracy"] is not None]
    return {
        "rows": len(items),
        "safe_supported_rows": len(supported),
        "mixed_safe_harmful_repair_rows": len(mixed),
        "graph_safe_support_auroc": event_probe.rank_auc(items),
        "mean_safe_vs_other_pair_accuracy": statistics.mean(pairs) if pairs else None,
        "mean_safe_vs_harmful_repair_pair_accuracy": statistics.mean(mixed)
        if mixed else None,
        "selected_safe_all_rows": sum(item["selected_safe"] for item in items),
        "selected_safe_on_supported": sum(item["selected_safe"] for item in supported),
        "selected_checkability_loss_rows": sum(item["selected_checkability_loss"]
                                               for item in items),
        "selected_repair_rows": sum(item["selected_repair"] for item in items),
    }


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import torch

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output_directory).resolve()
    event_source = Path(args.event_probe_source).resolve()
    event_output = Path(args.event_probe_directory).resolve()
    if (output.exists() or any(not item.is_relative_to(repository)
                               for item in (study, output, event_source, event_output))):
        raise ValueError("Inputs and new output must remain inside repository")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.set_num_threads(args.cpu_threads)
        event_probe = load_event_probe(event_source)
        probe = event_probe.load_probe(repository)
        seed = study / f"seed{args.seed}"
        cache = probe.Cache(train_directory=seed / "cache_train",
                            val_directory=seed / "cache_val")
        source_status = read_json(event_output / "status.json")
        source_provenance = read_json(event_output / "provenance.json")
        if (source_status.get("status") != "complete" or
                sha256(event_output / "provenance.json") !=
                source_status["provenance.json_sha256"] or
                source_provenance["cache_provenance"] != cache.provenance):
            raise ValueError("Completed event probe/cache provenance differs")
        manifest_path = seed / "cache_val" / "val" / "manifest.json"
        manifest = read_json(manifest_path)
        samples = manifest["samples"]
        for field in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
            if samples["a1"][field] != samples["b0"][field]:
                raise ValueError(f"A1/B0 selection source differs: {field}")
        parquet = repository / samples["a1"]["source_parquet"]
        if (sha256(parquet) != samples["a1"]["parquet_sha256"] or
                sha256(parquet) != source_provenance["selection_parquet_sha256"]):
            raise ValueError("Grouped selection Parquet differs")
        table = pq.read_table(parquet, columns=["source_key", "source_index",
                                                "constraint_type", "grouped_partition_role"])
        source = table.to_pydict()
        if table.num_rows != samples["a1"]["sample_rows"]:
            raise ValueError("Grouped selection row count differs")
        device = torch.device("cpu")
        heads = {kind: event_probe.load_head(probe, seed / ("head_" + kind),
                                            kind, cache, device)
                 for kind in ("a1", "b0")}
        head_receipts = {kind: receipt for kind, (_model, _statistics, receipt)
                         in heads.items()}
        if head_receipts != source_provenance["heads"]:
            raise ValueError("Ordinary/event frozen head receipts differ")
        records = {kind: [] for kind in heads}
        seen = set()
        with torch.no_grad():
            for number, row in enumerate(cache.rows("val"), 1):
                identity = row["identity"]
                index = int(identity["split_row_index"])
                if not 0 <= index < table.num_rows or index in seen:
                    raise ValueError("Duplicate or invalid selection row")
                seen.add(index)
                for field in ("source_key", "source_index", "constraint_type"):
                    if identity[field] != source[field][index]:
                        raise ValueError(f"Cache/source identity differs: {index}/{field}")
                if (source["grouped_partition_role"][index] != "selection_ordinary" or
                        identity["constraint_type"] != "conflictWith"):
                    continue
                for kind, (model, statistics, _receipt) in heads.items():
                    features, families, _ = probe.prepare_row(
                        row, kind, statistics, device)
                    probabilities = probe.probabilities_checked(
                        model(features, families), statistics["weights"].to(device),
                        families).reshape(*row["candidate_outcome"].shape, 3).cpu()
                    records[kind].append(event_probe.evaluate_row(row, probabilities))
                if number % 4000 == 0:
                    print(json.dumps({"checked_selection_rows": number,
                                      "ordinary_conflictWith_rows": len(records["a1"])}),
                          flush=True)
        if len(seen) != table.num_rows or len(records["a1"]) != 612:
            raise ValueError("Incomplete ordinary conflictWith coverage")
        for left, right in zip(records["a1"], records["b0"]):
            for field in ("source_key", "source_index", "safe_exists",
                          "safe_candidates", "harmful_repair_candidates",
                          "candidate_safe_labels", "candidate_harmful_repair_labels"):
                if left[field] != right[field]:
                    raise ValueError(f"A1/B0 ordinary labels differ: {field}")
        summaries = {kind: summarize(items, event_probe)
                     for kind, items in records.items()}
        for kind, items in records.items():
            with (output / f"{kind}_rows.jsonl").open("w") as stream:
                for item in items:
                    stream.write(json.dumps(item, sort_keys=True,
                                            allow_nan=False) + "\n")
            write_json(output / f"{kind}_summary.json", summaries[kind])
        write_json(output / "provenance.json", {
            "stage": "exploratory_grouped_ordinary_conflictwith_frozen_head_repairability",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
            "analysis_source_sha256": sha256(Path(__file__).resolve()),
            "event_probe_source_sha256": EVENT_PROBE_SHA256,
            "event_probe_status_sha256": sha256(event_output / "status.json"),
            "event_probe_provenance_sha256": sha256(event_output / "provenance.json"),
            "cache_provenance": cache.provenance,
            "selection_manifest_sha256": sha256(manifest_path),
            "selection_parquet_sha256": sha256(parquet),
            "heads": {kind: receipt for kind, (_model, _statistics, receipt)
                      in heads.items()},
            "comparison_scope": "selection_ordinary with primary conflictWith only",
            "interpretation_limit": "Inspected development comparison using validation-selected heads, one seed, fixed pools and exact base-preservation side information. Ordinary/event support rates differ; no threshold was fitted on either cohort.",
        })
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            **{name + "_sha256": sha256(output / name) for name in
               ("provenance.json", "a1_rows.jsonl", "b0_rows.jsonl",
                "a1_summary.json", "b0_summary.json")},
        })
        print(json.dumps({"status": "complete", "summaries": summaries},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--event-probe-directory", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
