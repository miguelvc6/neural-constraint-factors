"""Focused contracts for the exploratory repairability score."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "conflictwith_repairability_test_target",
    ROOT / "scripts/probe_conflictwith_repairability.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_safe_labels_require_primary_base_known_and_no_regression():
    row = {"primary_factor_index": 0,
           "pre_outcome": torch.tensor([0, 1, 0, 2]),
           "candidate_outcome": torch.tensor([
               [1, 1, 0, 2], [1, 2, 0, 2], [1, 1, 2, 2],
               [1, 0, 0, 2], [1, 1, 0, 2], [0, 1, 0, 2]]),
           "base_preserved": torch.tensor([1, 1, 1, 1, 0, 1])}
    assert module.full_safe_labels(row) == [True, False, False, False, False, False]


def test_bottleneck_score_uses_only_predictions_and_prestate():
    row = {"primary_factor_index": 0,
           "pre_outcome": torch.tensor([0, 1, 0, 2]),
           "base_preserved": torch.tensor([1, 0]),
           "candidate_outcome": torch.tensor([[1, 1, 0, 2], [0, 0, 2, 2]])}
    probabilities = torch.tensor([
        [[.1, .7, .2], [.2, .6, .2], [.4, .5, .1], [.1, .1, .8]],
        [[.1, .8, .1], [.1, .8, .1], [.5, .4, .1], [.1, .1, .8]],
    ])
    expected = module.bottleneck_scores(probabilities, row)
    assert abs(expected[0] - .6) < 1e-6
    assert expected[1] == 0.0
    row["candidate_outcome"] = 2 - row["candidate_outcome"]
    assert module.bottleneck_scores(probabilities, row) == expected
    assert module.pair_accuracy([.4, .6], [.5, .6]) == .375
