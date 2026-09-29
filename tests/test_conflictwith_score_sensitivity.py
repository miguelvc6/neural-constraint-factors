"""Alternative safe-repair scores remain label-blind and base-gated."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "conflictwith_sensitivity_test_target",
    ROOT / "scripts/probe_conflictwith_score_sensitivity.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class Probe:
    @staticmethod
    def candidate_risks(probabilities, row):
        return torch.tensor([.4, 1.4])


class Repair:
    @staticmethod
    def bottleneck_scores(probabilities, row):
        return [.5, 0.]


def test_fixed_score_forms_ignore_outcome_labels():
    row = {"primary_factor_index": 0,
           "pre_outcome": torch.tensor([0, 1, 0, 2]),
           "base_preserved": torch.tensor([1, 0]),
           "candidate_outcome": torch.tensor([[1, 1, 0, 2], [0, 0, 0, 2]])}
    probabilities = torch.tensor([
        [[.1, .8, .1], [.2, .5, .3], [.2, .6, .2], [.2, .3, .5]],
        [[.1, .9, .0], [.1, .9, .0], [.4, .5, .1], [.2, .3, .5]],
    ])
    first = module.score_candidates(probabilities, row, Probe, Repair)
    assert first["bottleneck"] == [.5, 0.]
    assert first["primary_only"] == [float(probabilities[0, 0, 1]), 0.]
    assert abs(first["geometric_mean"][0] - (.8 * .5 * .8) ** (1 / 3)) < 1e-6
    assert first["geometric_mean"][1] == 0.
    assert first["original_risk"] == [-float(torch.tensor(.4)), -1e9]
    row["candidate_outcome"] = 2 - row["candidate_outcome"]
    assert module.score_candidates(probabilities, row, Probe, Repair) == first
