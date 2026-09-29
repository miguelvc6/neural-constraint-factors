#!/usr/bin/env python3
"""Audit label-blind add/delete cross-products for conflictWith repairs."""
from __future__ import annotations

import argparse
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


def paired_candidates(record: dict, add_cap: int, delete_cap: int) -> tuple[list[tuple[int, ...]], dict]:
    """Only the frozen proposal order and six slots determine membership."""
    from modules.candidates import candidate_action

    if add_cap < 1 or delete_cap < 1:
        raise ValueError("Atomic source caps must be positive")
    existing = {tuple(int(value) for value in item["slots"])
                for item in record["candidates"]}
    adds, deletes = [], []
    add_seen, delete_seen = set(), set()
    for item in record["candidates"]:
        slots = tuple(int(value) for value in item["slots"])
        kind = candidate_action(slots)
        if kind == "add_only" and slots[:3] not in add_seen:
            adds.append(slots[:3])
            add_seen.add(slots[:3])
        elif kind == "delete_only" and slots[3:] not in delete_seen:
            deletes.append(slots[3:])
            delete_seen.add(slots[3:])
    adds, deletes = adds[:add_cap], deletes[:delete_cap]
    pairs = []
    for deletion in deletes:
        for addition in adds:
            action = addition + deletion
            if action not in existing:
                pairs.append(action)
    if len(set(pairs)) != len(pairs):
        raise ValueError("Cross-product contains duplicate actions")
    return pairs, {"available_add_atoms": len(add_seen),
                   "available_delete_atoms": len(delete_seen),
                   "selected_add_atoms": len(adds),
                   "selected_delete_atoms": len(deletes),
                   "new_pairs": len(pairs)}


def support(items: list[dict]) -> dict:
    good = [item for item in items if item["primary_fix"] and item["base_preserved"]
            and item["lost_checkable"] == 0]
    full = [item for item in good if item["secondary_regressions"] == 0]
    return {"raw_fix": any(item["primary_fix"] for item in items),
            "base_preserving_fix": any(item["primary_fix"] and item["base_preserved"]
                                       for item in items),
            "checkability_safe_fix": bool(good),
            "fully_safe_fix": bool(full),
            "checkability_safe_indices": [item["index"] for item in good],
            "fully_safe_indices": [item["index"] for item in full]}


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite atomic-pair probe: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "preparing",
                                         "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        pool = study / args.pool_dir
        status = json.loads((pool / "status.json").read_text())
        if (status.get("status") != "complete"
                or sha256(pool / "rows.jsonl") != status["rows_sha256"]
                or sha256(pool / "summary.json") != status["summary_sha256"]):
            raise ValueError("Pool failed completion or checksum verification")
        rows = [json.loads(line) for line in (pool / "rows.jsonl").open()]
        if len(rows) != 96 or any(row["identity"]["constraint_type"] != "conflictWith"
                                  for row in rows):
            raise ValueError("Expected complete 96-row conflictWith pool")
        ranked = sorted(rows, key=lambda row: (
            hashlib.sha256(f"{args.seed}:atomic-pairs:{row['identity']['source_key']}".encode()).hexdigest(),
            str(row["identity"]["source_key"])))
        chosen = ranked[:args.limit] if args.limit else ranked
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        os.chdir(source)
        evaluation = load_module("atomic_pairs_eval", source / "src/09_eval.py")
        from modules.config import ModelConfig
        from modules.repair_eval import evaluate_paper_metric_instance

        cfg = ModelConfig.from_mapping(json.loads(
            (study / "parents/a1/config.json").read_text())["model_config"])
        symbolic = evaluation._maybe_prepare_global_support(
            cfg.dataset_variant, cfg.min_occurrence,
            split="val", none_class=0, strict=True, registry_dataset="full")
        if symbolic is None:
            raise RuntimeError("Symbolic validation support unavailable")
        results = []
        for offset, row in enumerate(chosen, 1):
            new_actions, source_counts = paired_candidates(row, args.add_cap, args.delete_cap)
            row_index = int(row["identity"]["split_row_index"])
            source_row = symbolic.rows[row_index]
            details = symbolic.evaluator.evaluate_candidates(
                source_row, candidates=new_actions, primary_factor_index=None)
            if len(details) != len(new_actions):
                raise ValueError("Validator returned a different candidate count")
            new_items = []
            for index, (action, detail) in enumerate(zip(new_actions, details)):
                primary = int(detail["primary_factor_index"])
                paper = evaluate_paper_metric_instance(
                    row=source_row, evaluator=symbolic.evaluator,
                    candidate_slots=action, constraint_type="conflictWith",
                    row_index=row_index, none_class=0, details=detail)
                old, new = detail["pre_checkable"], detail["post_checkable"]
                item = {"index": len(row["candidates"]) + index, "slots": list(action),
                        "primary_fix": bool(detail["post_checkable"][primary]
                                            and detail["post_satisfied"][primary]),
                        "base_preserved": bool(paper["post_base_present"]),
                        "lost_checkable": sum(before and not after
                                              for before, after in zip(old, new)),
                        "secondary_regressions": int(detail["secondary_regressions"]),
                        "edit_applicable": bool(detail["edit_applicable"])}
                new_items.append(item)
            existing = support(row["candidates"])
            added = support(new_items)
            combined = support([*row["candidates"], *new_items])
            results.append({"identity": row["identity"],
                            "source_counts": source_counts,
                            "existing": existing, "new_pairs": added,
                            "combined": combined,
                            "candidate_labels": new_items})
            print(json.dumps({"processed": offset, "total": len(chosen),
                              "new_pairs": len(new_items),
                              "new_safe": int(added["checkability_safe_fix"]),
                              "combined_safe": int(combined["checkability_safe_fix"])}), flush=True)
            atomic_json(output / "status.json", {"status": "running", "processed": offset,
                                                  "total": len(chosen),
                                                  "updated_at": datetime.now(timezone.utc).isoformat()})
        summary = {"stage": "exploratory_label_blind_atomic_pair_cross_product_support",
                   "interpretation_limit": "Inspected validation; symbolic validity does not establish factual truth of any added statement.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "pool_rows_sha256": sha256(pool / "rows.jsonl"),
                   "selection": {"seed": args.seed, "limit": args.limit,
                                 "method": "SHA256(seed:atomic-pairs:source_key) independent of outcomes",
                                 "source_keys_sha256": hashlib.sha256(
                                     "\n".join(str(row["identity"]["source_key"])
                                               for row in chosen).encode()).hexdigest()},
                   "generator": {"add_cap": args.add_cap, "delete_cap": args.delete_cap,
                                 "membership": "first add-only and delete-only atoms in frozen label-blind 80-action pool; cross-product excluding existing actions"},
                   "rows": len(results),
                   "candidate_count": {"new_total": sum(item["source_counts"]["new_pairs"] for item in results),
                                       "max_per_graph": max(item["source_counts"]["new_pairs"] for item in results)},
                   "support": {name: {metric: sum(item[name][metric] for item in results)
                                      for metric in ("raw_fix", "base_preserving_fix",
                                                     "checkability_safe_fix", "fully_safe_fix")}
                               for name in ("existing", "new_pairs", "combined")}}
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for result in results:
                stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                             "completed_at": datetime.now(timezone.utc).isoformat(),
                                             "summary_sha256": sha256(output / "summary.json"),
                                             "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "rows": len(results),
                          "support": summary["support"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed",
                                             "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", required=True)
    p.add_argument("--pool-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=91427)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--add-cap", type=int, default=12)
    p.add_argument("--delete-cap", type=int, default=12)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
