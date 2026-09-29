#!/usr/bin/env python3
"""Measure fully safe repairs at fixed graph-attempt budgets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


BUDGETS = (10, 20, 30)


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


def budget_readout(rows: list[dict], budgets: tuple[int, ...] = BUDGETS) -> dict:
    if len({row["source_key"] for row in rows}) != len(rows):
        raise ValueError("Repeated source graph")
    ranked = sorted(rows, key=lambda row: (-row["graph_score"], row["source_key"]))
    if any(budget < 1 or budget > len(rows) for budget in budgets):
        raise ValueError("Attempt budget exceeds available graphs")
    return {str(budget): {"attempted": budget,
                          "safe_selected": sum(row["selected_safe"] for row in ranked[:budget]),
                          "unsafe_selected": budget - sum(row["selected_safe"] for row in ranked[:budget]),
                          "safe_option_available": sum(row["safe_exists"] for row in ranked[:budget]),
                          "safe_precision": sum(row["selected_safe"] for row in ranked[:budget]) / budget,
                          "source_keys": [row["source_key"] for row in ranked[:budget]]}
            for budget in budgets}


def run(args: argparse.Namespace) -> None:
    source = Path(args.input_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        status = json.loads((source / "status.json").read_text())
        if (status.get("status") != "complete"
                or sha256(source / "summary.json") != status["summary_sha256"]
                or sha256(source / "rows.jsonl") != status["rows_sha256"]):
            raise ValueError("Unverified registered six-head repairability readout")
        rows = [json.loads(line) for line in (source / "rows.jsonl").open()]
        heads = {}
        for row in rows:
            heads.setdefault(f"{row['model']}-seed{row['seed']}", []).append(row)
        expected = {f"{kind}-seed{seed}" for kind in ("a1", "b0") for seed in (42, 43, 44)}
        if set(heads) != expected or any(len(items) != 96 for items in heads.values()):
            raise ValueError("Expected 96 paired rows for all six heads")
        reference = {row["source_key"]: row["safe_exists"] for row in heads["a1-seed42"]}
        if any({row["source_key"]: row["safe_exists"] for row in items} != reference
               for items in heads.values()):
            raise ValueError("Candidate support differs across heads")
        readouts = {name: budget_readout(items) for name, items in heads.items()}
        paired = {str(seed): {str(budget): readouts[f"a1-seed{seed}"][str(budget)]["safe_selected"]
                                    - readouts[f"b0-seed{seed}"][str(budget)]["safe_selected"]
                                    for budget in BUDGETS}
                  for seed in (42, 43, 44)}
        summary = {"stage": "exploratory_fixed_budget_conflictwith_selective_repair",
                   "interpretation_limit": "Inspected validation and checkpoint-selected frozen heads; graph scores are rankings, not calibrated safety probabilities.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "input_summary_sha256": sha256(source / "summary.json"),
                   "input_rows_sha256": sha256(source / "rows.jsonl"),
                   "budgets": list(BUDGETS), "graph_count": len(reference),
                   "fully_safe_pool_support": sum(reference.values()),
                   "heads": readouts, "paired_a1_minus_b0_safe_count": paired}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        print(json.dumps({"status": "complete", "paired": paired,
                          "heads": {name: {budget: {key: value for key, value in item.items()
                                                    if key != "source_keys"}
                                           for budget, item in results.items()}
                                    for name, results in readouts.items()}},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
