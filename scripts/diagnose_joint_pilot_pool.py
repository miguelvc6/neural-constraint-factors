#!/usr/bin/env python3
"""Audit whether fixed validation pools permit checkability-safe repair."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_rows(path: Path) -> dict[str, dict]:
    result = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            key = str(item["identity"]["source_key"])
            if key in result:
                raise ValueError(f"Duplicate validation key: {key}")
            result[key] = item
    return result


def candidate_properties(row: dict) -> list[dict]:
    outcome = row["candidate_outcome"]
    pre = row["pre_outcome"]
    primary = int(row["primary_factor_index"])
    known_pre = pre != 2
    secondary = pre == 1
    secondary[primary] = False
    truth = F.one_hot(outcome, 3).float()
    from train_factor_consequence_probe import candidate_risks
    risks = candidate_risks(truth, row)
    return [
        {"candidate_index": index, "primary_fix": bool(labels[primary] == 1),
         "base_preserved": bool(row["base_preserved"][index]),
         "lost_checkable": int(((labels == 2) & known_pre).sum()),
         "secondary_regressions": int(((labels == 0) & secondary).sum()),
         "risk": float(risks[index])}
        for index, labels in enumerate(outcome)
    ]


def diagnose(row: dict, selected_a1: dict, selected_b0: dict) -> dict:
    options = candidate_properties(row)
    a1 = options[int(selected_a1["candidate_index"])]
    b0 = options[int(selected_b0["candidate_index"])]
    for name, selected, observed in (("a1", selected_a1, a1), ("b0", selected_b0, b0)):
        for key in ("primary_fix", "base_preserved", "lost_checkable"):
            if int(selected[key]) != int(observed[key]):
                raise ValueError(f"{name} selected {key} disagrees with the fixed candidate cache")
    repaired = [item for item in options if item["primary_fix"] and item["base_preserved"]]
    safe = [item for item in repaired if item["lost_checkable"] == 0]
    fully_safe = [item for item in safe if item["secondary_regressions"] == 0]
    return {
        "identity": row["identity"], "candidate_count": len(options),
        "a1": a1, "b0": b0,
        "pool": {"repair_count": len(repaired), "checkability_safe_repair_count": len(safe),
                 "fully_safe_repair_count": len(fully_safe),
                 "minimum_lost_checkable_among_repairs": min((x["lost_checkable"] for x in repaired), default=None),
                 "minimum_risk_safe_repair": min((x["risk"] for x in safe), default=None)},
    }


def summarize(records: list[dict]) -> dict:
    a1_bad = [r for r in records if r["a1"]["primary_fix"] and r["a1"]["lost_checkable"] > 0]
    b0_bad = [r for r in records if r["b0"]["primary_fix"] and r["b0"]["lost_checkable"] > 0]
    a1_only = [r for r in a1_bad if r not in b0_bad]
    def counts(rows, reference):
        return {"rows": len(rows),
                "with_any_safe_repair": sum(r["pool"]["checkability_safe_repair_count"] > 0 for r in rows),
                "with_fully_safe_repair": sum(r["pool"]["fully_safe_repair_count"] > 0 for r in rows),
                "with_safe_repair_no_higher_risk_than_selected": sum(
                    r["pool"]["minimum_risk_safe_repair"] is not None
                    and r["pool"]["minimum_risk_safe_repair"] <= r[reference]["risk"] + 1e-7
                    for r in rows),
                "a1_lost_checkable_events": sum(r["a1"]["lost_checkable"] for r in rows),
                "b0_lost_checkable_events": sum(r["b0"]["lost_checkable"] for r in rows)}
    return {"rows": len(records),
            "pool_safe_repair_ceiling": sum(r["pool"]["checkability_safe_repair_count"] > 0 for r in records),
            "pool_fully_safe_repair_ceiling": sum(r["pool"]["fully_safe_repair_count"] > 0 for r in records),
            "a1_bad_repair": counts(a1_bad, "a1"), "b0_bad_repair": counts(b0_bad, "b0"),
            "a1_only_bad_repair": counts(a1_only, "a1")}


def run(args) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pool diagnostic: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        probe = load_module("train_factor_consequence_probe", source / "scripts/train_factor_consequence_probe.py")
        replay = study / "joint_v1" / args.replay_name
        replay_status = json.loads((replay / "status.json").read_text())
        if replay_status.get("status") != "complete":
            raise ValueError("Common-device replay is not complete")
        for name in ("a1_rows.jsonl", "b0_rows.jsonl"):
            if sha256(replay / name) != replay_status[f"{name.split('_')[0]}_rows_sha256"]:
                raise ValueError(f"Replay row hash mismatch: {name}")
        a1 = read_rows(replay / "a1_rows.jsonl")
        b0 = read_rows(replay / "b0_rows.jsonl")
        if set(a1) != set(b0):
            raise ValueError("A1/B0 selected source keys differ")
        for key in a1:
            if a1[key]["identity"] != b0[key]["identity"]:
                raise ValueError(f"A1/B0 identity mismatch: {key}")
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        found = {}
        for row in cache.rows("val"):
            key = str(row["identity"]["source_key"])
            if key in a1:
                if key in found:
                    raise ValueError(f"Duplicate candidate-cache key: {key}")
                if row["identity"] != a1[key]["identity"]:
                    raise ValueError(f"Candidate-cache identity mismatch: {key}")
                found[key] = diagnose(row, a1[key]["selection"]["0.0"],
                                      b0[key]["selection"]["0.0"])
        if set(found) != set(a1):
            raise ValueError("Candidate cache misses a selected replay identity")
        records = [found[key] for key in sorted(found)]
        summary = {"stage": "fixed_pool_checkability_repair_diagnostic",
                   "interpretation_limit": "The available finite validation candidate pool sets a ceiling; it cannot establish generalization or factual correctness.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "replay_status_sha256": sha256(replay / "status.json"),
                   "cache_provenance": cache.provenance,
                   **summarize(records)}
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for item in records:
                stream.write(json.dumps(item, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                              "completed_at": datetime.now(timezone.utc).isoformat(),
                                              "summary_sha256": sha256(output / "summary.json"),
                                              "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"status": "complete", "a1_only_bad_repair": summary["a1_only_bad_repair"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error),
                                              "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replay-name", default="comparison-100x32-seed91427")
    run(parser.parse_args())
