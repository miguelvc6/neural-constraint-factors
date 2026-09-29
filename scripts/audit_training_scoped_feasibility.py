#!/usr/bin/env python3
"""Count safe-option support inside structural groups on training cache only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

EXPECTED_DEVELOPMENT_SOURCE_KEYS = "525cc4de8719b8e97bbe74b27928c31e4da0a1520ff1d52d91efefa165064ddb"
CASES = (
    ("conflictWith|type", "focus"),
    ("conflictWith|type", "primary_focus"),
    ("conflictWith|itemRequiresStatement", "focus"),
    ("conflictWith|itemRequiresStatement", "primary_focus"),
)
BITMAP_FILES = {
    "any": "any_scope_pair_bits.npy",
    "focus": "focus_scope_pair_bits.npy",
    "primary_focus": "primary_focus_pair_bits.npy",
}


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


def full_safe_labels(row: dict) -> list[bool]:
    """Match the frozen repairability definition on the same candidate pool."""
    primary = int(row["primary_factor_index"])
    before = row["pre_outcome"].tolist()
    outcomes = row["candidate_outcome"].tolist()
    base = row["base_preserved"].tolist()
    result = []
    for candidate, keeps_base in zip(outcomes, base):
        good = bool(keeps_base) and candidate[primary] == 1
        for factor, prior in enumerate(before):
            if factor == primary or prior == 2:
                continue
            if prior == 1 and candidate[factor] != 1:
                good = False
            if prior == 0 and candidate[factor] == 2:
                good = False
        result.append(good)
    return result


def valid_index(index: Path) -> dict | None:
    path = index / "status.json"
    if not path.exists():
        return None
    status = json.loads(path.read_text())
    if status.get("status") == "failed":
        raise RuntimeError(f"Structural index failed: {status}")
    if status.get("status") != "complete":
        return None
    summary_path = index / "summary.json"
    if status.get("summary_sha256") != sha256(summary_path):
        raise ValueError("Structural index completion checksum differs")
    return json.loads(summary_path.read_text())


def run(args: argparse.Namespace) -> None:
    import numpy as np

    study = Path(args.study_root).resolve()
    index = study / "training_scope_index_v1"
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "status.json", {
        "status": "waiting_for_index", "started_at": datetime.now(timezone.utc).isoformat()
    })
    try:
        while True:
            index_summary = valid_index(index)
            if index_summary is not None:
                break
            time.sleep(60)
        sys.path[:0] = [str(study / "source/scripts"), str(study / "source/src")]
        probe = load_module("scoped_feasibility_probe",
                            study / "source/scripts/train_factor_consequence_probe.py")
        cache = probe.Cache(train_directory=study / "cache_train_v2",
                            val_directory=study / "cache_val_v2")
        pair_order = index_summary["pair_order"]
        masks = {}
        for scope in {scope for _pair, scope in CASES}:
            filename = BITMAP_FILES[scope]
            file = index / filename
            if index_summary["bitmaps"][filename]["sha256"] != sha256(file):
                raise ValueError(f"Structural bitmap checksum differs: {file}")
            masks[scope] = np.load(file, mmap_mode="r", allow_pickle=False)
            if masks[scope].dtype != np.uint64 or masks[scope].shape != (index_summary["rows"],):
                raise ValueError(f"Structural bitmap shape/dtype differs: {file}")
        for pair, _scope in CASES:
            if pair not in pair_order:
                raise ValueError(f"Case pair not in index: {pair}")
        pair_bits = {pair: np.uint64(1 << pair_order.index(pair))
                     for pair, _scope in CASES}
        counts = {f"{pair}/{scope}": Counter() for pair, scope in CASES}
        per_primary = {f"{pair}/{scope}": {} for pair, scope in CASES}
        keys = set()
        row_count = 0
        write_json(output / "status.json", {
            "status": "running", "updated_at": datetime.now(timezone.utc).isoformat()
        })
        for row in cache.rows("train"):
            identity = row["identity"]
            source_key = str(identity["source_key"])
            split_index = int(identity["split_row_index"])
            if source_key in keys or not 0 <= split_index < index_summary["rows"]:
                raise ValueError("Duplicate or invalid sampled training identity")
            keys.add(source_key)
            row_count += 1
            labels = full_safe_labels(row)
            if not labels:
                raise ValueError("Sampled graph has no candidate actions")
            safe_count = sum(labels)
            family = str(identity["constraint_type"])
            for pair, scope in CASES:
                if not (masks[scope][split_index] & pair_bits[pair]):
                    continue
                key = f"{pair}/{scope}"
                for counter in (counts[key], per_primary[key].setdefault(family, Counter())):
                    counter["graphs"] += 1
                    counter["safe_supported_graphs"] += int(safe_count > 0)
                    counter["unsupported_graphs"] += int(safe_count == 0)
                    counter["informative_safe_unsafe_graphs"] += int(0 < safe_count < len(labels))
                    counter["safe_actions"] += safe_count
                    counter["candidate_actions"] += len(labels)
            if row_count % 1000 == 0:
                write_json(output / "status.json", {
                    "status": "running", "sampled_rows": row_count,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
        key_digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        if row_count != 10000 or key_digest != EXPECTED_DEVELOPMENT_SOURCE_KEYS:
            raise ValueError("Training sample differs from registered development cache")
        summary = {
            "stage": "training_sample_scoped_safe_option_support",
            "interpretation_limit": (
                "These are original eight-action training-sample labels. Safe means "
                "base-preserving primary satisfaction with no measured secondary "
                "satisfaction/checkability loss under the frozen bounded validator; "
                "it does not establish factual truth or unseen-group performance. "
                "No validation or test outcomes were used."
            ),
            "source_sha256": sha256(Path(__file__).resolve()),
            "index_summary_sha256": sha256(index / "summary.json"),
            "train_root_manifest_sha256": cache.provenance["train_root_manifest_sha256"],
            "train_manifest_sha256": cache.provenance["train_manifest_sha256"],
            "train_source_keys_sha256": key_digest,
            "sample_rows": row_count,
            "case_counts": {key: dict(value) for key, value in counts.items()},
            "case_by_primary_family": {
                key: {family: dict(value) for family, value in values.items()}
                for key, values in per_primary.items()
            },
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {
            "status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256(output / "summary.json"),
        })
        print(json.dumps({"status": "complete", "case_counts": summary["case_counts"]},
                         sort_keys=True), flush=True)
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--study-root", required=True)
    result.add_argument("--output-dir", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
