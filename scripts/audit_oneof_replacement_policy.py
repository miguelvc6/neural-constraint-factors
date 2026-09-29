#!/usr/bin/env python3
"""Compare registered oneOf risk policies and symbolic ceilings on cached validation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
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


def verified_rows(directory: Path, names: tuple[str, ...]) -> dict[str, list[dict]]:
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "complete":
        raise ValueError(f"Incomplete input: {directory}")
    result = {}
    for name in names:
        path = directory / name
        key = name.split(".")[0] + "_sha256"
        if sha256(path) != status.get(key):
            raise ValueError(f"Input file hash mismatch: {path}")
        result[name] = [json.loads(line) for line in path.open()]
    return result


def structural_replacement(slots: list[int], base_preserved: bool) -> bool:
    """Action-only eligibility; no post-edit validator label is consulted."""
    return bool(not base_preserved and len(slots) == 6
                and all(slots) and slots[0] == slots[3]
                and slots[1] == slots[4] and slots[2] != slots[5])


def risk(outcomes: list[int], pre: list[int], primary: int,
         base_preserved: bool, waive_base_loss: bool) -> float:
    secondary = [j for j, value in enumerate(pre) if j != primary and value == 1]
    secondary_loss = (sum(outcomes[j] != 1 for j in secondary) / len(secondary)
                      if secondary else 0.0)
    return (float(outcomes[primary] != 1) + 0.5 * secondary_loss
            + float(not base_preserved and not waive_base_loss))


def analyze_row(row: dict, support: dict, baseline: dict[str, dict]) -> dict:
    identity = row["identity"]
    key = str(identity["source_key"])
    if identity["constraint_type"] != "oneOf" or support["identity"] != identity:
        raise ValueError(f"Audit/cache identity differs: {key}")
    slots = row["candidates"].tolist()
    outcomes = row["candidate_outcome"].tolist()
    pre = row["pre_outcome"].tolist()
    bases = row["base_preserved"].tolist()
    primary = int(row["primary_factor_index"])
    eligible = [structural_replacement(action, base)
                for action, base in zip(slots, bases)]
    original = [risk(values, pre, primary, base, False)
                for values, base in zip(outcomes, bases)]
    replacement = [risk(values, pre, primary, base, allowed)
                   for values, base, allowed in zip(outcomes, bases, eligible)]
    if len(slots) != len(outcomes) or len(slots) != len(bases):
        raise ValueError(f"Malformed candidate row: {key}")
    supported = {item["index"] for item in support["focus_replacements"]}
    if any(not eligible[index] or outcomes[index][primary] != 1 for index in supported):
        raise ValueError(f"Focus-replacement audit disagrees with structural rule: {key}")
    known = [value != 2 for value in pre]
    secondary = [j for j, value in enumerate(pre) if j != primary and value == 1]
    structural_fix = [i for i, allowed in enumerate(eligible)
                      if allowed and outcomes[i][primary] == 1]
    safe_fix = [i for i in structural_fix
                if not any(old and new == 2 for old, new in zip(known, outcomes[i]))
                and not any(outcomes[i][j] == 0 for j in secondary)]
    choices = {}
    for label, costs in (("original_oracle", original),
                         ("replacement_oracle", replacement)):
        index = min(range(len(costs)), key=costs.__getitem__)
        choices[label] = {"candidate_index": index, "risk": costs[index],
                          "primary_fix": int(outcomes[index][primary] == 1),
                          "structural_replacement": int(eligible[index]),
                          "safe_structural_fix": int(index in safe_fix)}
    for kind, record in baseline.items():
        if record["identity"] != identity:
            raise ValueError(f"Baseline/cache identity differs: {key}, {kind}")
        selected = record["selection"]["0.0"]
        index = selected["candidate_index"]
        if (selected["primary_fix"] != int(outcomes[index][primary] == 1)
                or selected["base_preserved"] != int(bases[index])):
            raise ValueError(f"Baseline/cache outcome differs: {key}, {kind}")
        choices[f"{kind}_original"] = {
            "candidate_index": index, "primary_fix": selected["primary_fix"],
            "structural_replacement": int(eligible[index]),
            "safe_structural_fix": int(index in safe_fix),
        }
    return {"identity": identity,
            "structural_replacement_indices": [i for i, allowed in enumerate(eligible) if allowed],
            "structural_fix_indices": structural_fix,
            "safe_structural_fix_indices": safe_fix,
            "choices": choices}


def aggregate(records: list[dict]) -> dict:
    if not records:
        return {"rows": 0}
    names = sorted(set.intersection(*(set(r["choices"]) for r in records)))
    return {
        "rows": len(records),
        "rows_with_structural_replacement": sum(bool(r["structural_replacement_indices"]) for r in records),
        "rows_with_structural_fix": sum(bool(r["structural_fix_indices"]) for r in records),
        "rows_with_safe_structural_fix": sum(bool(r["safe_structural_fix_indices"]) for r in records),
        "choices": {name: {
            "primary_fixes": sum(r["choices"][name]["primary_fix"] for r in records),
            "structural_replacements": sum(r["choices"][name]["structural_replacement"] for r in records),
            "safe_structural_fixes": sum(r["choices"][name]["safe_structural_fix"] for r in records),
        } for name in names},
    }


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite replacement policy audit: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        support_dir = Path(args.support_dir).resolve()
        comparison_dir = Path(args.comparison_dir).resolve()
        source = study / "source"
        sys.path[:0] = [str(source / "src"), str(source / "scripts")]
        probe = load_module("replacement_policy_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(val_directory=study / "cache_val_v2", validation_only=True)
        support_rows = verified_rows(support_dir, ("rows.jsonl",))["rows.jsonl"]
        support_by_key = {str(r["identity"]["source_key"]): r for r in support_rows}
        if len(support_by_key) != 128 or len(support_rows) != 128:
            raise ValueError("Expected 128 unique audited oneOf validation identities")
        replay = verified_rows(comparison_dir, ("a1_rows.jsonl", "b0_rows.jsonl"))
        by_model = {}
        for kind in ("a1", "b0"):
            rows = [r for r in replay[f"{kind}_rows.jsonl"]
                    if r["identity"]["constraint_type"] == "oneOf"]
            by_model[kind] = {str(r["identity"]["source_key"]): r for r in rows}
            if len(rows) != 96 or len(by_model[kind]) != 96:
                raise ValueError(f"Expected 96 unique complementary oneOf rows for {kind}")
        if set(by_model["a1"]) != set(by_model["b0"]):
            raise ValueError("A1/B0 complementary oneOf identities differ")
        analyzed = []
        for row in cache.rows("val"):
            if row["identity"]["constraint_type"] != "oneOf":
                continue
            key = str(row["identity"]["source_key"])
            baseline = ({kind: by_model[kind][key] for kind in ("a1", "b0")}
                        if key in by_model["a1"] else {})
            analyzed.append(analyze_row(row, support_by_key[key], baseline))
        analyzed.sort(key=lambda r: int(r["identity"]["split_row_index"]))
        if len(analyzed) != 128:
            raise ValueError("Validation cache oneOf count differs from audit")
        complement = [r for r in analyzed if str(r["identity"]["source_key"]) in by_model["a1"]]
        summary = {
            "stage": "exploratory_oneof_structural_replacement_policy_oracle_audit",
            "interpretation_limit": "Already-inspected validation; oracle uses post-edit labels only for the ceiling. Structural policy membership uses candidate geometry and exact base loss, not validator outcomes. Encoded replacement does not establish factual correctness.",
            "policy": "primary failure weight 1; loss of proven secondary satisfaction weight 0.5; exact base loss weight 1 except zero for paired add/delete with same encoded subject/predicate and different object; beta 0; original EPPF unchanged",
            "source_sha256": sha256(Path(__file__).resolve()),
            "cache_provenance": cache.provenance,
            "support_status_sha256": sha256(support_dir / "status.json"),
            "replay_status_sha256": sha256(comparison_dir / "status.json"),
            "all_oneof": aggregate(analyzed),
            "checkpoint_selection_complement": aggregate(complement),
        }
        atomic_json(output / "summary.json", summary)
        with (output / "rows.jsonl").open("w") as stream:
            for row in analyzed:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        atomic_json(output / "status.json", {"status": "complete",
                                                 "completed_at": datetime.now(timezone.utc).isoformat(),
                                                 "summary_sha256": sha256(output / "summary.json"),
                                                 "rows_sha256": sha256(output / "rows.jsonl")})
        print(json.dumps({"all_oneof": summary["all_oneof"],
                          "checkpoint_selection_complement": summary["checkpoint_selection_complement"]}), flush=True)
    except Exception as error:
        atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__,
                                                 "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--support-dir", required=True)
    parser.add_argument("--comparison-dir", required=True)
    run(parser.parse_args())
