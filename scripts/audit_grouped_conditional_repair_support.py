#!/usr/bin/env python3
"""Count rows with both safe and harmful repair options in grouped caches.

Read-only support check for a possible action-level supervision experiment.
It does not select actions, train a model, or inspect sealed confirmation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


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


def load_probe(repository: Path):
    path = repository / "scripts" / "train_factor_consequence_probe.py"
    spec = importlib.util.spec_from_file_location("grouped_conditional_support_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def classify(row: dict) -> dict[str, int]:
    outcome = row["candidate_outcome"]
    primary = int(row["primary_factor_index"])
    if outcome.ndim != 2 or not 0 <= primary < outcome.shape[1]:
        raise ValueError("Invalid cached candidate outcomes")
    known = row["pre_outcome"] != 2
    lost = ((outcome == 2) & known).sum(dim=1)
    eppf = (outcome[:, primary] == 1) & row["base_preserved"].bool()
    safe = eppf & (lost == 0)
    unsafe = eppf & (lost > 0)
    if bool((safe & unsafe).any()) or bool(((safe | unsafe) != eppf).any()):
        raise ValueError("Safe/unsafe repair partition differs")
    return {
        "rows": 1,
        "any_repair_rows": int(bool(eppf.any())),
        "any_safe_repair_rows": int(bool(safe.any())),
        "any_unsafe_repair_rows": int(bool(unsafe.any())),
        "both_safe_and_unsafe_repair_rows": int(bool(safe.any() and unsafe.any())),
        "repair_candidates": int(eppf.sum()),
        "safe_repair_candidates": int(safe.sum()),
        "unsafe_repair_candidates": int(unsafe.sum()),
    }


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or not study.is_relative_to(repository) or
            not output.is_relative_to(repository)):
        raise ValueError("Study and new output must remain inside repository")
    sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
    probe = load_probe(repository)
    seed = study / f"seed{args.seed}"
    train_root, val_root = seed / "cache_train", seed / "cache_val"
    cache = probe.Cache(train_directory=train_root, val_directory=val_root)
    train_manifest_path = train_root / "train" / "manifest.json"
    val_manifest_path = val_root / "val" / "manifest.json"
    train_manifest = read_json(train_manifest_path)
    val_manifest = read_json(val_manifest_path)
    for split, manifest in (("train", train_manifest), ("val", val_manifest)):
        a1, b0 = (manifest["samples"][arm] for arm in ("a1", "b0"))
        for field in ("source_parquet", "parquet_sha256", "population_rows",
                      "sample_rows"):
            if a1[field] != b0[field]:
                raise ValueError(f"A1/B0 {split} source differs: {field}")
    val_sample = val_manifest["samples"]["a1"]
    parquet = repository / val_sample["source_parquet"]
    if sha256(parquet) != val_sample["parquet_sha256"]:
        raise ValueError("Grouped selection Parquet differs")
    table = pq.read_table(parquet, columns=["source_key", "source_index",
                                            "constraint_type", "grouped_partition_role"])
    source = {name: table[name].to_pylist() for name in table.column_names}
    if table.num_rows != val_sample["sample_rows"]:
        raise ValueError("Grouped selection population differs")
    cohorts = defaultdict(Counter)
    seen_val = set()
    for split in ("train", "val"):
        for number, row in enumerate(cache.rows(split), 1):
            identity = row["identity"]
            if split == "val":
                index = int(identity["split_row_index"])
                if not 0 <= index < table.num_rows or index in seen_val:
                    raise ValueError("Duplicate or invalid selection row")
                seen_val.add(index)
                for field in ("source_key", "source_index", "constraint_type"):
                    if identity[field] != source[field][index]:
                        raise ValueError(f"Cache/source row differs: {index}/{field}")
                role = source["grouped_partition_role"][index]
                if role not in ("selection_event", "selection_ordinary"):
                    raise ValueError("Unexpected selection role")
                if role == "selection_event" and identity["constraint_type"] != "conflictWith":
                    raise ValueError("Event selection row has wrong primary family")
                cohort = role
            else:
                cohort = "training_conflictWith" if identity["constraint_type"] == "conflictWith" else "training_other"
            values = classify(row)
            cohorts[cohort].update(values)
            cohorts[split + "_all"].update(values)
            if number % 2000 == 0:
                print(json.dumps({"split": split, "checked_rows": number}), flush=True)
        expected = (train_manifest if split == "train" else val_manifest)["samples"]["a1"]["sample_rows"]
        if cohorts[split + "_all"]["rows"] != expected:
            raise ValueError(f"Cached {split} row count differs from manifest")
    if len(seen_val) != table.num_rows or cohorts["selection_event"]["rows"] != 7510:
        raise ValueError("Grouped selection event coverage differs")
    result = {
        "status": "complete", "stage": "grouped_conditional_safe_repair_support_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 cwd=repository, text=True).strip(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "frozen_probe_sha256": sha256(repository / "scripts" /
                                      "train_factor_consequence_probe.py"),
        "train_manifest_sha256": sha256(train_manifest_path),
        "val_manifest_sha256": sha256(val_manifest_path),
        "selection_parquet_sha256": sha256(parquet),
        "cache_provenance": cache.provenance,
        "cohorts": {name: dict(values) for name, values in cohorts.items()},
        "interpretation_limit": "Fixed eight-candidate development support only. Training cache labels are available for learning, while selection-cache labels are exploratory evaluation; no unseen edit is ruled out.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "cohorts": result["cohorts"]},
                     sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
