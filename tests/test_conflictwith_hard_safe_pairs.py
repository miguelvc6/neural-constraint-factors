"""Hard-pair categories separate base deletion and collateral harm."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "conflictwith_hard_pairs_test_target",
    ROOT / "scripts/analyze_conflictwith_hard_safe_pairs.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_hard_categories_keep_only_base_preserving_negatives():
    row = {"primary_factor_index": 0,
           "base_preserved": torch.tensor([1, 0, 1, 1, 1]),
           "candidate_outcome": torch.tensor([
               [1, 1], [1, 0], [0, 1], [1, 0], [1, 1]])}
    safe = [True, False, False, False, True]
    result = module.graph_contrasts(row, safe)
    assert result["unsafe_base_preserving"] == [False, False, True, True, False]
    assert result["unsafe_primary_fixing"] == [False, False, False, True, False]
