#!/usr/bin/env python3
"""Audit train-only repair outcomes by proposal source and edit shape.

This describes the frozen grouped cache. It never changes candidates, selects
actions, trains a model, or reads selection/confirmation labels.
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
    spec = importlib.util.spec_from_file_location("grouped_shape_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen probe: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(args: argparse.Namespace) -> None:
    repository = Path(args.repository_root).resolve()
    study = Path(args.study_root).resolve()
    output = Path(args.output).resolve()
    if (output.exists() or not study.is_relative_to(repository) or
            not output.is_relative_to(repository)):
        raise ValueError("Study and new output must remain inside repository")
    sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
    from modules.candidates import candidate_action

    probe = load_probe(repository)
    seed = study / f"seed{args.seed}"
    train_root, val_root = seed / "cache_train", seed / "cache_val"
    cache = probe.Cache(train_directory=train_root, val_directory=val_root)
    manifest_path = train_root / "train" / "manifest.json"
    manifest = read_json(manifest_path)
    samples = manifest["samples"]
    for field in ("source_parquet", "parquet_sha256", "population_rows", "sample_rows"):
        if samples["a1"][field] != samples["b0"][field]:
            raise ValueError(f"A1/B0 training source differs: {field}")

    candidate_counts: dict[str, Counter] = defaultdict(Counter)
    row_counts: dict[str, Counter] = defaultdict(Counter)
    source_shape: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for number, row in enumerate(cache.rows("train"), 1):
        identity = row["identity"]
        source_key = str(identity["source_key"])
        if source_key in seen:
            raise ValueError("Duplicate training source key")
        seen.add(source_key)
        if identity["constraint_type"] != "conflictWith":
            continue
        candidates = row["candidates"].tolist()
        sources = row["candidate_sources"]
        outcomes = row["candidate_outcome"]
        if len(candidates) != len(sources) or len(candidates) != outcomes.shape[0]:
            raise ValueError("Candidate/source/outcome count differs")
        primary = int(row["primary_factor_index"])
        known = row["pre_outcome"] != 2
        lost = ((outcomes == 2) & known).sum(dim=1)
        repaired = (outcomes[:, primary] == 1) & row["base_preserved"].bool()
        safe = repaired & (lost == 0)
        harmful = repaired & (lost > 0)
        if bool((safe & harmful).any()) or bool(((safe | harmful) != repaired).any()):
            raise ValueError("Safe/harmful repair partition differs")
        row_counts["all"]["rows"] += 1
        row_counts["all"]["any_safe"] += int(bool(safe.any()))
        row_counts["all"]["any_harmful"] += int(bool(harmful.any()))
        row_counts["all"]["mixed"] += int(bool(safe.any() and harmful.any()))
        for index, slots in enumerate(candidates):
            outcome = "safe_repair" if bool(safe[index]) else (
                "harmful_repair" if bool(harmful[index]) else "other")
            shape = candidate_action(slots)
            origin = str(sources[index])
            candidate_counts[outcome]["total"] += 1
            candidate_counts[outcome]["shape:" + shape] += 1
            candidate_counts[outcome]["source:" + origin] += 1
            source_shape[outcome][origin + "/" + shape] += 1
            if outcome != "other" and len(examples[outcome]) < 5:
                examples[outcome].append(source_key)
        if number % 2000 == 0:
            print(json.dumps({"checked_train_rows": number}), flush=True)
    if (len(seen) != samples["a1"]["sample_rows"] or
            row_counts["all"]["rows"] != 1000):
        raise ValueError("Grouped training cache coverage differs")
    result = {
        "status": "complete",
        "stage": "grouped_train_repair_proposal_shape_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
        "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "frozen_probe_sha256": sha256(repository / "scripts" /
                                      "train_factor_consequence_probe.py"),
        "train_manifest_sha256": sha256(manifest_path),
        "cache_provenance": cache.provenance,
        "rows": {name: dict(counts) for name, counts in row_counts.items()},
        "candidate_outcomes": {name: dict(counts) for name, counts in candidate_counts.items()},
        "source_by_shape": {name: dict(counts) for name, counts in source_shape.items()},
        "example_source_keys": dict(examples),
        "interpretation_limit": "Training cache and fixed eight-candidate pool only. Proposal-source association is descriptive, not a causal factor-pathway test; unobserved edits are outside scope.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({"status": "complete", "rows": result["rows"],
                      "candidate_outcomes": result["candidate_outcomes"],
                      "source_by_shape": result["source_by_shape"]},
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
