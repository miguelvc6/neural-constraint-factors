"""Pressure comparison rejects changed data, parent, or training settings."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compare_a1_pressure_pilot.py"
SPEC = importlib.util.spec_from_file_location("a1_pressure_pilot_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def config(mode: str) -> dict:
    return {
        "source_commit": "shared", "cache_provenance": {},
        "parent_config_sha256": "parent-config", "parent_checkpoint_sha256": "parent-checkpoint",
        "head": {}, "train_selection": {}, "val_selection": {},
        "masked_train_constant_dimensions": {}, "graph_receipts": {},
        "optimizer": "AdamW", "loss": "consequence + imitation", "batchnorm_mode": "frozen",
        "args": {"model": "a1", "seed": 91427, "train_per_family": 100,
                 "output_dir": f"/tmp/{mode}", **({"pressure_mode": "off"} if mode == "off" else {})},
    }


def test_only_pressure_mode_and_output_path_may_differ() -> None:
    on, off = config("on"), config("off")
    comparison.verify_matched(on, off)
    off["args"]["seed"] += 1
    with pytest.raises(ValueError, match="arguments"):
        comparison.verify_matched(on, off)
    off["args"]["seed"] -= 1
    off["parent_checkpoint_sha256"] = "different-parent"
    with pytest.raises(ValueError, match="parent_checkpoint_sha256"):
        comparison.verify_matched(on, off)
