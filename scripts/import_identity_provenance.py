#!/usr/bin/env python3
"""Verify and copy the pinned audit inputs, never executing the source checkout.

Paths inside historical manifests are provenance only. Imported files have
repository-relative destinations, and raw shards are verified in this checkout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = "8582c5418965690eb8cfdeb454ca43cef00c662a"
FOLLOWUP = "3f256b68efbaad7b905644240e2aa78ffed9983f"
VALIDATOR = "018e2845de43bdb9480a1aa9a7791befb8b317ee"
AUDIT = Path("audits/decoder_verified_fix_2026-09-16")
VOCAB = Path("audits/verified_train_vocab_followup_2026-09-16")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git_bytes(source: Path, revision: str, path: Path) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), "show", f"{revision}:{path.as_posix()}"])


def checked_destination(path: Path) -> Path:
    result = path.resolve()
    if not result.is_relative_to(ROOT) or result.is_relative_to(ROOT / ".git"):
        raise ValueError(f"Output must stay inside the working repository: {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "fidelity-safety-gap")
    parser.add_argument("--output", type=Path, default=ROOT / "data/provenance/identity_v1")
    args = parser.parse_args()
    source = args.source.resolve()
    output = checked_destination(args.output)
    if output.is_relative_to(source) or source == ROOT:
        raise ValueError("The reference checkout must be separate and read-only")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}

    def pinned_json(revision: str, relative: Path) -> dict:
        content = git_bytes(source, revision, relative)
        if (source / relative).read_bytes() != content:
            raise ValueError(f"Manifest differs from pinned Git object: {relative}")
        return json.loads(content)

    run = pinned_json(COVERAGE, AUDIT / "run_manifest.json")
    followup = pinned_json(FOLLOWUP, VOCAB / "manifest.json")

    def copy_verified(relative: Path, expected: str, size: int | None = None) -> dict:
        src = (source / relative).resolve()
        if not src.is_relative_to(source):
            raise ValueError(f"Reference path escapes source checkout: {relative}")
        if size is not None and src.stat().st_size != size:
            raise ValueError(f"Source size mismatch: {relative}")
        if digest(src) != expected:
            raise ValueError(f"Source checksum mismatch: {relative}")
        dst = checked_destination(output / relative)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if digest(dst) != expected:
                raise ValueError(f"Existing import differs: {dst}")
        else:
            temporary = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, temporary)
            if digest(temporary) != expected:
                raise ValueError(f"Copied checksum mismatch: {relative}")
            temporary.replace(dst)
        entry = {"path": str(dst.relative_to(ROOT)), "source_path": str(relative),
                 "sha256": expected, "size_bytes": dst.stat().st_size}
        records[str(relative)] = entry
        return entry

    def copy_identity(identity: dict) -> dict:
        relative = Path(identity["path"]).relative_to(source)
        return copy_verified(relative, identity["sha256"], identity.get("size_bytes"))

    # Root manifests and source code are authenticated against Git objects.
    for rev, relative in [(COVERAGE, AUDIT / "run_manifest.json"),
                          (FOLLOWUP, VOCAB / "manifest.json"),
                          (COVERAGE, Path("src/modules/identity_audit.py")),
                          (COVERAGE, Path("scripts/audit_decoder_verified_fixes.py"))]:
        content = git_bytes(source, rev, relative)
        copy_verified(relative, hashlib.sha256(content).hexdigest(), len(content))

    needed = ["lineage.json", "semantic_manifest.json", "profile_audited_v3_bounded.json",
              "row_level_manifest.json", "semantic_constraint_definitions.parquet"]
    for name in needed:
        copy_identity(run["artifacts"][name])
    manifests = {name: json.loads((output / AUDIT / name).read_text()) for name in needed if name.endswith(".json")}
    for name in ("encoder", "registry", "hierarchy_v2"):
        copy_identity(run["inputs"][name])
    for identity in followup["outputs"].values():
        copy_identity(identity)
    # The row-level manifest itself is pinned via the coverage run manifest.
    row_manifest = manifests["row_level_manifest.json"]
    copy_identity(row_manifest)
    for name in ("semantic_manifest.json", "profile_audited_v3_bounded.json"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(copy_identity, manifests[name]["chunks"]))

    profile = manifests["profile_audited_v3_bounded.json"]
    if profile["revision"] != VALIDATOR or profile["profile"] != "audited_v3_bounded":
        raise ValueError("Incorrect validator reference")
    code_verification = {}
    for name, identity in profile["code"].items():
        relative = Path("src/modules") / name
        pinned = git_bytes(source, VALIDATOR, relative)
        if hashlib.sha256(pinned).hexdigest() != identity["sha256"]:
            raise ValueError(f"Audited code differs from reference: {name}")
        # Preserve the reference independently of subsequent implementation fixes.
        dst = checked_destination(output / "validator_reference" / relative)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(pinned)
        code_verification[name] = {"reference_sha256": identity["sha256"],
                                   "initial_worktree_matches": digest(ROOT / relative) == identity["sha256"]}

    lineage = manifests["lineage.json"]
    def verify_raw(item: dict) -> dict:
        raw = ROOT / "data/raw/full" / Path(item["path"]).name
        if raw.stat().st_size != item["size_bytes"] or digest(raw) != item["sha256"]:
            raise ValueError(f"Working raw shard differs from audited source: {raw}")
        return {"path": str(raw.relative_to(ROOT)), "sha256": item["sha256"],
                "size_bytes": item["size_bytes"], "rows": item["source_rows"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw_records = list(pool.map(verify_raw, lineage["files"]))

    # The NPY files were not independently checksummed by the old manifests.
    # Authenticate every entry against the checksummed semantic records instead.
    arrays = {name: np.load(source / AUDIT / f"source_to_{name}.npy", allow_pickle=False)
              for name in ("parent_row", "split_code", "existing_sample")}
    seen = np.zeros(lineage["source_rows"], dtype=bool)
    split_codes = {"train": 0, "val": 1, "test": 2}
    columns = ["source_index", "source_key", "source_file", "source_line", "split", "parent_row", "existing_sample"]
    split_rows = {name: set() for name in split_codes}
    for chunk in manifests["semantic_manifest.json"]["chunks"]:
        relative = Path(chunk["path"]).relative_to(source)
        for batch in pq.ParquetFile(output / relative).iter_batches(batch_size=16384, columns=columns):
            for row in batch.to_pylist():
                index = row["source_index"]
                if seen[index] or row["source_key"] != f'{row["source_file"]}:{row["source_line"]}':
                    raise ValueError(f"Duplicate or inconsistent source key at {index}")
                seen[index] = True
                values = {"parent_row": row["parent_row"], "split_code": split_codes[row["split"]],
                          "existing_sample": row["existing_sample"]}
                if any(arrays[key][index] != value for key, value in values.items()):
                    raise ValueError(f"Lineage array differs from authenticated semantic row {index}")
                if row["parent_row"] in split_rows[row["split"]]:
                    raise ValueError(f"Duplicate parent split row {index}")
                split_rows[row["split"]].add(row["parent_row"])
    if not seen.all():
        raise ValueError("Source coverage is incomplete")
    for split, values in split_rows.items():
        if values != set(range(lineage["parent_split_counts"][split])):
            raise ValueError(f"Parent split membership is not bijective: {split}")
    for name in arrays:
        relative = AUDIT / f"source_to_{name}.npy"
        copy_verified(relative, digest(source / relative))

    manifest = {"schema_version": 1, "coverage_revision": COVERAGE, "vocabulary_revision": FOLLOWUP,
                "validator_revision": VALIDATOR, "artifacts": records, "raw_shards": raw_records,
                "validator_code": code_verification, "source_rows_verified": int(seen.sum()),
                "parent_split_counts": {k: len(v) for k, v in split_rows.items()},
                "lineage_validation": "All source indices, source keys, split/parent memberships and sample flags reconciled against checksummed semantic records",
                "historical_non_core_mismatches": followup["input_verification"]["non_core_mismatches"],
                "runtime_seconds": time.monotonic() - started}
    (output / "import_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"imported_files": len(records), "source_rows_verified": int(seen.sum()),
                      "runtime_seconds": manifest["runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
