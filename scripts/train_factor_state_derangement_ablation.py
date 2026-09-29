#!/usr/bin/env python3
"""Train A1 heads with factor states reassigned within each graph/family."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def within_family_derangement(row: dict) -> dict:
    """Reassign all multi-factor family states using only pre-edit identity."""
    states = row["a1_factor_states"]
    families = row["factor_type"]
    if states.ndim != 2 or families.ndim != 1 or states.shape[0] != families.shape[0]:
        raise ValueError("Factor-state and family dimensions differ")
    source_key = str(row["identity"]["source_key"])
    replaced = states.clone()
    for family in torch.unique(families):
        indices = torch.nonzero(families == family, as_tuple=True)[0]
        size = int(indices.numel())
        if size < 2:
            continue
        salt = f"factor-state-derangement-v1:{source_key}:{int(family)}".encode()
        shift = 1 + int.from_bytes(hashlib.sha256(salt).digest()[:8], "big") % (size - 1)
        replaced[indices] = states.index_select(0, indices).roll(shifts=shift, dims=0)
    result = dict(row)
    result["a1_factor_states"] = replaced
    return result


def main() -> None:
    source = Path(__file__).resolve().parent / "source" / "scripts" / "train_factor_consequence_probe.py"
    if not source.exists():
        raise FileNotFoundError(f"Expected immutable study source: {source}")
    probe = load_module("derangement_training_probe", source)
    parser = probe.parser()
    args = parser.parse_args()
    if args.model != "a1" or args.evaluate_only:
        raise ValueError("Within-family derangement trains only A1 heads")
    original_rows = probe.Cache.rows

    def transformed_rows(self, split, seed=None):
        for row in original_rows(self, split, seed=seed):
            yield within_family_derangement(row)

    probe.Cache.rows = transformed_rows
    args.factor_state_mode = "within_family_source_key_derangement_on_train_and_val"
    args.factor_state_wrapper_sha256 = sha256(Path(__file__).resolve())
    probe.run(args)


if __name__ == "__main__":
    main()
