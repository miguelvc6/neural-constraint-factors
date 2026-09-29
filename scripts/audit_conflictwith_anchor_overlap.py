#!/usr/bin/env python3
"""Compare lost secondary anchors with the property deleted by conflict fixes."""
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


def checked_summary(path: Path) -> dict:
    status = json.loads((path / "status.json").read_text())
    if status.get("status") != "complete" or sha256(path / "summary.json") != status["summary_sha256"]:
        raise ValueError(f"Unverified source summary: {path}")
    return json.loads((path / "summary.json").read_text())


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        support_dir = study / args.support_dir
        support_status = json.loads((support_dir / "status.json").read_text())
        if support_status.get("status") != "complete" or sha256(support_dir / "rows.jsonl") != support_status["rows_sha256"]:
            raise ValueError("Unverified candidate support")
        support = {str(row["identity"]["source_key"]): row for row in map(
            json.loads, (support_dir / "rows.jsonl").open())}
        unknown = checked_summary(study / args.unknown_dir)
        if len(support) != 96 or len(unknown["rows"]) != 53:
            raise ValueError("Expected 96 support rows and 53 unknown-reason rows")

        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        evaluation = load_module("anchor_overlap_evaluation", source / "src/09_eval.py")
        from modules.config import ModelConfig

        cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        symbolic = evaluation._maybe_prepare_global_support(
            cfg.dataset_variant, cfg.min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Symbolic validation support unavailable")
        graph_flags = Counter()
        factor_flags = Counter()
        rows = []
        for case in unknown["rows"]:
            key = str(case["source_key"])
            record = support[key]
            action = record["candidates"][int(case["best_candidate_index"])]
            if action["slots"] != case["action_slots"]:
                raise ValueError(f"Candidate drift: {key}")
            source_row = symbolic.rows[int(record["identity"]["split_row_index"])]
            detail = symbolic.evaluator.evaluate_full(source_row, candidate_slots=action["slots"])
            if detail["grounded_candidate_slots"][:3] != [0, 0, 0] and action["slots"][:3] == [0, 0, 0]:
                raise ValueError(f"Unexpected add grounding: {key}")
            deleted = detail["grounded_candidate_slots"][3:]
            primary = symbolic.evaluator.constraint_instance(int(
                detail["local_constraint_ids"][detail["primary_factor_index"]]))
            if primary is None or primary.constraint_type != "conflictWith":
                raise ValueError(f"Primary registry mismatch: {key}")
            conflict_predicate = int(deleted[1]) in primary.conflict_properties
            value_qualified = bool(primary.value_restrictions)
            graph_flags["all"] += 1
            graph_flags["primary_value_qualified"] += int(value_qualified)
            graph_flags["deleted_conflict_property"] += int(conflict_predicate)
            graph_flags["deleted_focus_subject"] += int(int(deleted[0]) == int(source_row.subject))
            lost = []
            direct_no_anchor = False
            for item in case["lost"]:
                index = int(item["factor_index"])
                constraint = symbolic.evaluator.constraint_instance(int(detail["local_constraint_ids"][index]))
                if constraint is None:
                    raise ValueError(f"Missing lost factor: {key}:{index}")
                reasons = detail["post_unknown_reasons"][index]
                if reasons != item["post_unknown_reasons"]:
                    raise ValueError(f"Unknown-reason drift: {key}:{index}")
                no_anchor = "no applicable non-exempt anchor" in reasons
                same_property = constraint.constrained_property == int(deleted[1])
                factor_flags["all_lost"] += 1
                factor_flags["no_anchor"] += int(no_anchor)
                factor_flags["no_anchor_same_deleted_property"] += int(no_anchor and same_property)
                factor_flags["no_anchor_other_property"] += int(no_anchor and not same_property)
                direct_no_anchor |= no_anchor and same_property
                lost.append({"factor_index": index,
                             "constraint_type": constraint.constraint_type,
                             "no_anchor": no_anchor,
                             "constrained_property_is_deleted_property": same_property})
            graph_flags["at_least_one_no_anchor_on_deleted_property"] += int(direct_no_anchor)
            graph_flags["unqualified_primary_and_direct_no_anchor"] += int(
                direct_no_anchor and conflict_predicate and not value_qualified)
            rows.append({"source_key": key, "deleted_conflict_property": conflict_predicate,
                         "deleted_focus_subject": int(deleted[0]) == int(source_row.subject),
                         "primary_value_qualified": value_qualified, "lost": lost})
        summary = {"stage": "exploratory_observed_conflictwith_anchor_overlap",
                   "interpretation_limit": "Only the best observed candidates on inspected validation are characterized. Overlap does not establish impossibility of every alternative action or factual truth of a replacement.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "support_rows_sha256": sha256(support_dir / "rows.jsonl"),
                   "unknown_summary_sha256": sha256(study / args.unknown_dir / "summary.json"),
                   "graphs": dict(graph_flags), "lost_factors": dict(factor_flags),
                   "rows": rows}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "graphs": summary["graphs"],
                          "lost_factors": summary["lost_factors"]}), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--support-dir", required=True)
    p.add_argument("--unknown-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
