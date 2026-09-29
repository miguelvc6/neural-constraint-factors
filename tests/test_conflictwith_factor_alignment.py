"""Within-family factor-state perturbation preserves types and labels."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "conflictwith_alignment_test_target",
    ROOT / "scripts/probe_conflictwith_factor_alignment.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_rotates_factor_states_only_within_each_family():
    row = {"factor_type": torch.tensor([1, 2, 1, 2, 3]),
           "a1_factor_states": torch.tensor([[10.], [20.], [11.], [21.], [30.]]),
           "candidate_outcome": torch.tensor([[0, 1, 2, 1, 0]])}
    altered, moved = module.rotated_within_family(row)
    assert moved == 4
    assert altered["a1_factor_states"].reshape(-1).tolist() == [11., 21., 10., 20., 30.]
    assert altered["factor_type"] is row["factor_type"]
    assert altered["candidate_outcome"] is row["candidate_outcome"]
    assert row["a1_factor_states"].reshape(-1).tolist() == [10., 20., 11., 21., 30.]
