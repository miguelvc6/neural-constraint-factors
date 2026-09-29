#!/usr/bin/env python3
"""Audit encoded focus replacements in a completed oneOf pool expansion.

This is a support diagnostic. Matching six-slot class IDs establish the same
encoded subject/predicate, not factual correctness of the new object.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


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


def focus_delete_slots(record: dict) -> tuple[int, int, int]:
    candidates = record["candidates"]
    if len(candidates) < 2 or candidates[0]["slots"] != [0] * 6:
        raise ValueError("Registered candidate zero must be no-op")
    # The registered pool guarantees a focus deletion among its first eight,
    # but source interleaving can place it at different indices. A oneOf focus
    # deletion fixes the invalid value and removes the base statement.
    choices = [tuple(map(int, candidate["slots"][3:]))
               for candidate in candidates[:8]
               if candidate["slots"][:3] == [0, 0, 0]
               and all(candidate["slots"][3:])
               and candidate["primary_fix"]
               and not candidate["base_preserved"]]
    if len(choices) != 1:
        raise ValueError("Expected one registered focus deletion in the eight-action prefix")
    return choices[0]


def is_focus_replacement(candidate: dict, focus: tuple[int, int, int]) -> bool:
    slots = tuple(map(int, candidate["slots"]))
    return bool(
        candidate["primary_fix"]
        and not candidate["base_preserved"]
        and all(slots[:3])
        and slots[3:] == focus
        and slots[:2] == focus[:2]
        and slots[2] != focus[2]
    )


def analyze_record(record: dict, budgets: tuple[int, ...]) -> dict:
    if record["identity"]["constraint_type"] != "oneOf":
        raise ValueError("Input record is not oneOf")
    candidates = record["candidates"]
    if len(candidates) != record["generated_count"] or len(candidates) < 8:
        raise ValueError("Candidate count differs from record")
    if [candidate["index"] for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("Candidate indices are not consecutive")
    focus = focus_delete_slots(record)
    prefixes = {}
    for budget in budgets:
        if budget < 8:
            raise ValueError("Budget must include registered prefix")
        subset = candidates[:budget]
        replacements = [c for c in subset if is_focus_replacement(c, focus)]
        safe = [c for c in replacements if c["lost_checkable"] == 0]
        fully_safe = [c for c in safe if c["secondary_regressions"] == 0]
        prefixes[str(budget)] = {
            "candidate_count": len(subset),
            "any_primary_fix": any(c["primary_fix"] for c in subset),
            "any_base_preserving_fix": any(c["primary_fix"] and c["base_preserved"] for c in subset),
            "focus_replacement_indices": [c["index"] for c in replacements],
            "checkability_safe_replacement_indices": [c["index"] for c in safe],
            "fully_safe_replacement_indices": [c["index"] for c in fully_safe],
        }
    return {"identity": record["identity"], "focus_delete_slots": list(focus),
            "generated_count": len(candidates), "prefixes": prefixes}


def run(args: argparse.Namespace) -> None:
    source = Path(args.input_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite replacement audit: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source_status = json.loads((source / "status.json").read_text())
        source_summary = json.loads((source / "summary.json").read_text())
        if source_status.get("status") != "complete":
            raise ValueError("Expanded pool is not complete")
        for name in ("summary.json", "rows.jsonl"):
            if sha256(source / name) != source_status[f"{name.split('.')[0]}_sha256"]:
                raise ValueError(f"Expanded pool hash mismatch: {name}")
        if source_summary["selection"]["mode"] != "oneof-sha":
            raise ValueError("Expanded pool was not SHA-selected oneOf")
        with (source / "rows.jsonl").open() as stream:
            raw = [json.loads(line) for line in stream]
        if len(raw) != source_summary["rows"]:
            raise ValueError("Expanded row count differs from summary")
        cap = int(source_summary["cap"])
        budgets = tuple(sorted(budget for budget in {8, 16, 32, cap}
                               if budget <= cap))
        rows = [analyze_record(record, budgets) for record in raw]
        keys = [r["identity"]["source_key"] for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate source keys")
        counts = {}
        for budget in budgets:
            prefix = [row["prefixes"][str(budget)] for row in rows]
            counts[str(budget)] = {
                "rows_with_any_primary_fix": sum(p["any_primary_fix"] for p in prefix),
                "rows_with_base_preserving_fix": sum(p["any_base_preserving_fix"] for p in prefix),
                "rows_with_focus_replacement": sum(bool(p["focus_replacement_indices"]) for p in prefix),
                "rows_with_checkability_safe_replacement": sum(bool(p["checkability_safe_replacement_indices"]) for p in prefix),
                "rows_with_fully_safe_replacement": sum(bool(p["fully_safe_replacement_indices"]) for p in prefix),
                "replacement_candidates_by_origin": dict(Counter(
                    raw_row["candidates"][index]["origin"]
                    for raw_row, analyzed in zip(raw, rows)
                    for index in analyzed["prefixes"][str(budget)]["focus_replacement_indices"]
                )),
            }
        summary = {
            "stage": "oneof_focus_replacement_support_diagnostic",
            "interpretation_limit": "Inspected validation identities; encoded focus replacement and symbolic outcomes do not establish factual correctness or clean generalization.",
            "replacement_rule": "primary satisfied; delete registered focus triple; add same encoded subject and predicate with a different object; no base-preservation requirement",
            "source_sha256": sha256(Path(__file__).resolve()),
            "expanded_status_sha256": sha256(source / "status.json"),
            "expanded_summary_sha256": sha256(source / "summary.json"),
            "expanded_rows_sha256": sha256(source / "rows.jsonl"),
            "selected_source_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
            "rows": len(rows), "budgets": counts,
        }
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                                 "summary_sha256": sha256(output / "summary.json"),
                                                 "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"rows": len(rows), "budgets": counts}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args())
