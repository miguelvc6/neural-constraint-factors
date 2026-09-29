#!/usr/bin/env python3
"""Identify which secondary factor families become unknown after conflict fixes."""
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
        raise FileExistsError(f"Refusing to overwrite conflict loss audit: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        support_dir = study / args.support_dir
        support_status = json.loads((support_dir / "status.json").read_text())
        if (support_status.get("status") != "complete"
                or sha256(support_dir / "rows.jsonl") != support_status["rows_sha256"]
                or sha256(support_dir / "summary.json") != support_status["summary_sha256"]):
            raise ValueError("Support input failed completion or checksum verification")
        records = [json.loads(line) for line in (support_dir / "rows.jsonl").open()]
        if len(records) != 96 or any(record["identity"]["constraint_type"] != "conflictWith"
                                     for record in records):
            raise ValueError("Expected 96 complementary conflictWith support rows")
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        probe = load_module("conflict_loss_probe", source / "scripts/train_factor_consequence_probe.py")
        evaluation = load_module("conflict_loss_evaluation", source / "src/09_eval.py")
        from modules.config import ModelConfig
        from modules.candidates import candidate_action

        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        by_key = {str(row["identity"]["source_key"]): row for row in cache.rows("val")
                  if row["identity"]["constraint_type"] == "conflictWith"}
        if len(by_key) != 128:
            raise ValueError("Registered conflictWith validation population differs")
        cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        symbolic = evaluation._maybe_prepare_global_support(
            cfg.dataset_variant, cfg.min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Symbolic validation support is unavailable")
        cases = []
        family_occurrences = Counter()
        family_graphs = Counter()
        pre_class = Counter()
        action_types = Counter()
        for record in records:
            key = str(record["identity"]["source_key"])
            row = by_key.get(key)
            if row is None or row["identity"] != record["identity"]:
                raise ValueError(f"Registered identity differs: {key}")
            options = [item for item in record["candidates"]
                       if item["primary_fix"] and item["base_preserved"]]
            best = min(options, key=lambda item: (item["lost_checkable"],
                                                  item["secondary_regressions"], item["index"])) if options else None
            if best is None:
                cases.append({"source_key": key, "category": "no_base_preserving_fix"})
                continue
            action_types[candidate_action(best["slots"])] += 1
            if best["lost_checkable"] == 0:
                cases.append({"source_key": key, "category": "checkability_safe",
                              "best_candidate_index": best["index"]})
                continue
            index = int(best["index"])
            if index >= row["candidate_outcome"].shape[0]:
                cases.append({"source_key": key, "category": "new_candidate_without_full_factor_vector",
                              "best_candidate_index": index,
                              "minimum_lost_checkable": best["lost_checkable"]})
                continue
            if best["slots"] != row["candidates"][index].tolist():
                raise ValueError(f"Support/cache action mismatch: {key}")
            pre = row["pre_outcome"].tolist()
            post = row["candidate_outcome"][index].tolist()
            lost = [position for position, (old, new) in enumerate(zip(pre, post))
                    if old != 2 and new == 2]
            if len(lost) != best["lost_checkable"]:
                raise ValueError(f"Support/cache lost-factor count mismatch: {key}")
            factors = []
            for position in lost:
                constraint_id = int(row["factor_ids"][position])
                instance = symbolic.evaluator.constraint_instance(constraint_id)
                if instance is None:
                    raise ValueError(f"Lost constraint has no registry instance: {constraint_id}")
                family = str(instance.constraint_type)
                family_occurrences[family] += 1
                pre_class[str(pre[position])] += 1
                factors.append({"factor_index": position, "constraint_type": family,
                                "pre_outcome": pre[position]})
            for family in {item["constraint_type"] for item in factors}:
                family_graphs[family] += 1
            cases.append({"source_key": key, "category": "base_fix_loses_checkability",
                          "best_candidate_index": index,
                          "best_candidate_origin": best["origin"],
                          "action_type": candidate_action(best["slots"]),
                          "minimum_lost_checkable": len(lost), "lost_factors": factors})
        categories = Counter(item["category"] for item in cases)
        summary = {"stage": "exploratory_conflictwith_checkability_loss_factor_audit",
                   "interpretation_limit": "Inspected validation and one candidate pool; this does not establish that no alternative safe action exists.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "support_status_sha256": sha256(support_dir / "status.json"),
                   "support_rows_sha256": sha256(support_dir / "rows.jsonl"),
                   "cache_provenance": cache.provenance,
                   "rows": len(cases), "categories": dict(sorted(categories.items())),
                   "best_base_fix_action_types": dict(sorted(action_types.items())),
                   "lost_constraint_occurrences_by_type": dict(sorted(family_occurrences.items())),
                   "graphs_with_lost_type": dict(sorted(family_graphs.items())),
                   "lost_pre_outcome_classes": dict(sorted(pre_class.items())),
                   "cases": cases}
        atomic_json(output / "summary.json", summary)
        atomic_json(output / "status.json", {"status": "complete",
                                             "summary_sha256": sha256(output / "summary.json"),
                                             "completed_at": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"status": "complete", "categories": summary["categories"],
                          "lost_types": summary["lost_constraint_occurrences_by_type"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--support-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
