#!/usr/bin/env python3
"""Count factor-family combinations in the verified training cache only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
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


def pair_key(pair: tuple[str, str]) -> str:
    return "|".join(pair)


def run(args: argparse.Namespace) -> None:
    study = Path(args.study_root).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        source = study / "source"
        sys.path[:0] = [str(source / "scripts"), str(source / "src")]
        probe = load_module("family_support_probe", source / "scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        cooccurrence = Counter()
        same_property = Counter()
        primary_secondary = Counter()
        primary_counts = Counter()
        factor_counts = Counter()
        distinct_family_counts = Counter()
        source_keys = set()
        for row in cache.rows("train"):
            key = str(row["identity"]["source_key"])
            if key in source_keys:
                raise ValueError(f"Duplicate training source key: {key}")
            source_keys.add(key)
            factors = row["factor_metadata_raw"]
            if len(factors) != len(row["factor_type"]):
                raise ValueError("Factor metadata/family count mismatch")
            names = [str(factor["constraint_type"]) for factor in factors]
            primary_index = int(row["primary_factor_index"])
            primary = names[primary_index]
            if primary != str(row["identity"]["constraint_type"]):
                raise ValueError(f"Primary family/identity mismatch: {key}")
            present = sorted(set(names))
            distinct_family_counts[len(present)] += 1
            primary_counts[primary] += 1
            factor_counts.update(names)
            for pair in itertools.combinations(present, 2):
                cooccurrence[pair_key(pair)] += 1
            for secondary in present:
                if secondary != primary:
                    primary_secondary[f"{primary}|{secondary}"] += 1
            by_property = defaultdict(set)
            for factor, name in zip(factors, names):
                prop = factor.get("constrained_property")
                if prop is not None:
                    by_property[str(prop)].add(name)
            overlapping_proxy_pairs = set()
            for families in by_property.values():
                overlapping_proxy_pairs.update(pair_key(pair)
                                               for pair in itertools.combinations(sorted(families), 2))
            same_property.update(overlapping_proxy_pairs)
        summary = {"stage": "training_sample_factor_family_support_only",
                   "interpretation_limit": "Shared constrained-property ID is a proxy, not verified graph-scope overlap. The cache is a per-family training sample, not the full training population. No test outcomes or test source identities were read.",
                   "source_sha256": sha256(Path(__file__).resolve()),
                   "train_root_manifest_sha256": cache.provenance["train_root_manifest_sha256"],
                   "train_manifest_sha256": cache.provenance["train_manifest_sha256"],
                   "rows": len(source_keys),
                   "source_keys_sha256": hashlib.sha256("\n".join(sorted(source_keys)).encode()).hexdigest(),
                   "primary_graph_counts": dict(primary_counts),
                   "factor_counts": dict(factor_counts),
                   "distinct_family_count_histogram": {str(k): v for k, v in distinct_family_counts.items()},
                   "family_pair_graph_cooccurrence": dict(cooccurrence),
                   "family_pair_same_constrained_property_proxy": dict(same_property),
                   "primary_to_secondary_graph_counts": dict(primary_secondary)}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete",
                                            "completed_at": datetime.now(timezone.utc).isoformat(),
                                            "summary_sha256": sha256(output / "summary.json")})
        top = sorted(cooccurrence.items(), key=lambda pair: (-pair[1], pair[0]))[:10]
        print(json.dumps({"status": "complete", "rows": len(source_keys),
                          "top_pairs": top}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed",
                                            "error_type": type(error).__name__, "error": str(error)})
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--study-root", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
