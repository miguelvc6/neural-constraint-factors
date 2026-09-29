"""Training-time factor-state ablation keeps supervision and metadata intact."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "factor_state_alignment_ablation_test_target",
    ROOT / "scripts/train_factor_state_alignment_ablation.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_within_family_means_touch_only_factor_states():
    row = {"factor_type": torch.tensor([1, 1, 2, 2, 3]),
           "a1_factor_states": torch.tensor([[1., 3.], [3., 5.],
                                               [6., 8.], [10., 12.], [7., 9.]]),
           "candidate_outcome": torch.tensor([[0, 1, 2, 1, 0]]),
           "identity": {"source_key": "synthetic"}}
    changed = module.within_family_means(row)
    assert changed["a1_factor_states"].tolist() == [
        [2., 4.], [2., 4.], [8., 10.], [8., 10.], [7., 9.]]
    assert row["a1_factor_states"][0].tolist() == [1., 3.]
    for key in ("factor_type", "candidate_outcome", "identity"):
        assert changed[key] is row[key]
