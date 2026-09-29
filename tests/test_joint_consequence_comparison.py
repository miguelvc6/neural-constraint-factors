"""Paired analysis preserves row alignment and event denominators."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compare_joint_consequence_pilot.py"
SPEC = importlib.util.spec_from_file_location("joint_consequence_comparison_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def row(source: str, *, lost: int, checkable: int, fix: int) -> dict:
    return {
        "identity": {"source_key": source, "constraint_type": "min_count", "source_index": 1},
        "known_contrast_accuracy": 0.75,
        "selection": {"0.0": {
            "primary_fix": fix, "eppf": fix, "base_preserved": 1,
            "risk": 0.1, "regret": 0.0, "combined_utility_regret": 0.0,
            "normalized_combined_utility_regret": 0.0,
            "lost_checkable": lost, "pre_checkable": checkable,
            "secondary_regressions": 0, "secondary_eligible": 4,
            "fidelity": {"exact_semantic_action": True},
        }},
    }


def test_event_rate_uses_total_denominator_and_bootstrap_is_reproducible() -> None:
    a1 = {"one": row("one", lost=1, checkable=100, fix=1),
          "two": row("two", lost=0, checkable=1, fix=1)}
    b0 = {"one": row("one", lost=2, checkable=100, fix=0),
          "two": row("two", lost=0, checkable=1, fix=0)}
    paired = comparison.pair_rows(a1, b0)
    result = comparison.paired_bootstrap(paired, draws=40, seed=18)
    assert result["checkability_loss_rate"]["a1"] == pytest.approx(1 / 101)
    assert result["checkability_loss_rate"]["b0"] == pytest.approx(2 / 101)
    assert result["primary_fix"]["delta_a1_minus_b0"] == 1
    assert result == comparison.paired_bootstrap(paired, draws=40, seed=18)


def test_pairing_refuses_changed_identity() -> None:
    a1 = {"same": row("same", lost=0, checkable=1, fix=1)}
    b0 = {"same": row("same", lost=0, checkable=1, fix=1)}
    b0["same"]["identity"]["source_index"] = 2
    with pytest.raises(ValueError, match="identity"):
        comparison.pair_rows(a1, b0)
