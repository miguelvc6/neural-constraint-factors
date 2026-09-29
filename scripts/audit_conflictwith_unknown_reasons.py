#!/usr/bin/env python3
"""Trace validator unknown reasons for the best observed conflictWith fixes."""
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


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite unknown-reason audit: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        support_dir = study / args.support_dir
        support_status = json.loads((support_dir / "status.json").read_text())
        if (support_status.get("status") != "complete"
                or sha256(support_dir / "rows.jsonl") != support_status["rows_sha256"]):
            raise ValueError("Support rows failed completion or hash verification")
        support = {str(row["identity"]["source_key"]): row for row in map(
            json.loads, (support_dir / "rows.jsonl").open())}
        prior_dir = study / args.prior_dir
        prior_status = json.loads((prior_dir / "status.json").read_text())
        if (prior_status.get("status") != "complete"
                or sha256(prior_dir / "summary.json") != prior_status["summary_sha256"]):
            raise ValueError("Factor-loss audit failed completion or hash verification")
        prior = json.loads((prior_dir / "summary.json").read_text())
        cases = [case for case in prior["cases"]
                 if case["category"] == "base_fix_loses_checkability"]
        if len(cases) != 53 or len(support) != 96:
            raise ValueError("Expected 53 lost-checkability cases in 96 support rows")
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        evaluation = load_module("conflict_unknown_evaluation", source / "src/09_eval.py")
        from modules.config import ModelConfig

        cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        symbolic = evaluation._maybe_prepare_global_support(
            cfg.dataset_variant, cfg.min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Symbolic validation support unavailable")
        reasons = Counter()
        graphs_by_reason = Counter()
        applicable = Counter()
        detailed = []
        for case in cases:
            key = case["source_key"]
            record = support.get(key)
            if record is None:
                raise ValueError(f"Missing support identity: {key}")
            action = record["candidates"][int(case["best_candidate_index"])]
            row_index = int(record["identity"]["split_row_index"])
            detail = symbolic.evaluator.evaluate_full(
                symbolic.rows[row_index], candidate_slots=action["slots"])
            observed_lost = [position for position, (before, after) in enumerate(zip(
                detail["pre_checkable"], detail["post_checkable"])) if before and not after]
            expected_lost = [item["factor_index"] for item in case["lost_factors"]]
            if observed_lost != expected_lost:
                raise ValueError(f"Lost factor indices changed: {key}")
            seen = set()
            lost = []
            for position in observed_lost:
                instance = symbolic.evaluator.constraint_instance(
                    int(detail["local_constraint_ids"][position]))
                if instance is None:
                    raise ValueError("Lost factor has no registry instance")
                if str(instance.constraint_type) != next(
                    item["constraint_type"] for item in case["lost_factors"]
                    if item["factor_index"] == position):
                    raise ValueError(f"Lost factor type changed: {key}")
                values = list(detail["post_unknown_reasons"][position])
                for reason in values:
                    reasons[reason] += 1
                    seen.add(reason)
                lost.append({"factor_index": position,
                             "constraint_type": str(instance.constraint_type),
                             "post_unknown_reasons": values})
            for reason in seen:
                graphs_by_reason[reason] += 1
            applicable[str(bool(detail["edit_applicable"]))] += 1
            detailed.append({"source_key": key,
                             "best_candidate_index": int(case["best_candidate_index"]),
                             "action_slots": action["slots"],
                             "edit_applicable": bool(detail["edit_applicable"]),
                             "unresolved_edits": detail["unresolved_edits"],
                             "lost": lost})
        summary = {"stage": "exploratory_conflictwith_unknown_reason_audit",
                   "interpretation_limit": "Reasons describe only observed candidates on inspected validation; a different safe action may exist.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "support_rows_sha256": sha256(support_dir / "rows.jsonl"),
                   "prior_summary_sha256": sha256(prior_dir / "summary.json"),
                   "cases": len(detailed),
                   "edit_applicable": dict(sorted(applicable.items())),
                   "reason_occurrences": dict(sorted(reasons.items())),
                   "graphs_by_reason": dict(sorted(graphs_by_reason.items())),
                   "rows": detailed}
        atomic_json(output / "summary.json", summary)
        atomic_json(output / "status.json", {"status": "complete",
                                             "completed_at": datetime.now(timezone.utc).isoformat(),
                                             "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "cases": len(detailed),
                          "reasons": summary["graphs_by_reason"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--support-dir", required=True)
    p.add_argument("--prior-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
