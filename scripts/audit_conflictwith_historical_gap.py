#!/usr/bin/env python3
"""Diagnose whether recorded validation repairs exceed the label-blind pool."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


SLOTS = ("add_subject", "add_predicate", "add_object",
         "del_subject", "del_predicate", "del_object")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def historical_shape(slots: tuple[int, ...]) -> str:
    add, delete = all(slots[:3]), all(slots[3:])
    if add and delete:
        return "paired"
    if add:
        return "add_only"
    if delete:
        return "delete_only"
    return "partial_or_noop"


def pool_support(candidates: list[dict]) -> dict:
    safe = [item for item in candidates if item["primary_fix"]
            and item["base_preserved"] and item["lost_checkable"] == 0]
    return {"safe": bool(safe),
            "fully_safe": any(item["secondary_regressions"] == 0 for item in safe)}


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        pool = study / args.pool_dir
        pool_status = json.loads((pool / "status.json").read_text())
        if (pool_status.get("status") != "complete"
                or sha256(pool / "rows.jsonl") != pool_status["rows_sha256"]
                or sha256(pool / "summary.json") != pool_status["summary_sha256"]):
            raise ValueError("Unverified label-blind pool")
        records = [json.loads(line) for line in (pool / "rows.jsonl").open()]
        if len(records) != 96 or any(record["identity"]["constraint_type"] != "conflictWith"
                                  for record in records):
            raise ValueError("Expected complete 96-row conflictWith pool")

        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        evaluation = load_module("conflict_history_gap_evaluation", source / "src/09_eval.py")
        from modules.config import ModelConfig

        cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        symbolic = evaluation._maybe_prepare_global_support(
            cfg.dataset_variant, cfg.min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Symbolic validation support unavailable")
        counts = Counter()
        by_shape = Counter()
        rows = []
        for record in records:
            source_row = symbolic.rows[int(record["identity"]["split_row_index"])]
            if str(source_row.source_key) != str(record["identity"]["source_key"]):
                raise ValueError("Source-row identity mismatch")
            historical = tuple(int(getattr(source_row, f"historical_{slot}")) for slot in SLOTS)
            detail = symbolic.evaluator.evaluate_historical(source_row)
            primary = int(detail["primary_factor_index"])
            fix = bool(detail["post_checkable"][primary] and detail["post_satisfied"][primary])
            base = bool(detail["post_focus_present"])
            lost = sum(before and not after for before, after in zip(
                detail["pre_checkable"], detail["post_checkable"]))
            regressions = int(detail["secondary_regressions"])
            safe = fix and base and lost == 0
            fully_safe = safe and regressions == 0
            existing = pool_support(record["candidates"])
            shape = historical_shape(historical)
            if not fix or not detail["edit_applicable"]:
                raise ValueError("Corrected historical edit failed exact validator")
            counts["rows"] += 1
            counts["historical_base_preserved"] += int(base)
            counts["historical_safe"] += int(safe)
            counts["historical_fully_safe"] += int(fully_safe)
            counts["pool_safe"] += int(existing["safe"])
            counts["pool_fully_safe"] += int(existing["fully_safe"])
            counts["new_safe_from_historical"] += int(safe and not existing["safe"])
            counts["new_fully_safe_from_historical"] += int(fully_safe and not existing["fully_safe"])
            counts["historical_fully_safe_but_pool_unsafe"] += int(fully_safe and not existing["safe"])
            by_shape[shape] += 1
            rows.append({"source_key": str(source_row.source_key), "historical_shape": shape,
                         "historical_base_preserved": base,
                         "historical_lost_checkable": lost,
                         "historical_secondary_regressions": regressions,
                         "historical_safe": safe, "historical_fully_safe": fully_safe,
                         "pool_safe": existing["safe"],
                         "pool_fully_safe": existing["fully_safe"]})
        summary = {"stage": "exploratory_historical_gap_on_inspected_conflictwith_validation",
                   "interpretation_limit": "Historical validation edits are diagnostic labels only; they were never inserted into the label-blind candidate pool. This inspected set is not confirmatory and symbolic safety does not establish factual truth of additions.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "pool_rows_sha256": sha256(pool / "rows.jsonl"),
                   "counts": dict(counts), "historical_shapes": dict(by_shape),
                   "resource_gate": {"minimum_new_fully_safe": 8,
                                     "passed": counts["new_fully_safe_from_historical"] >= 8},
                   "rows": rows}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "counts": summary["counts"],
                          "resource_gate": summary["resource_gate"]}), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--pool-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
