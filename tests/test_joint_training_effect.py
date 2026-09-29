"""Warm-start effect analysis uses four matched rows, not separate means."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load("joint_comparison_for_effect_test", SCRIPTS / "compare_joint_consequence_pilot.py")
effect = load("joint_training_effect_tested", SCRIPTS / "compare_joint_training_effect.py")


def row(fix: int) -> dict:
    return {
        "identity": {"source_key": "example", "constraint_type": "type"},
        "known_contrast_accuracy": float(fix),
        "selection": {"0.0": {
            "primary_fix": fix, "eppf": fix, "base_preserved": 1,
            "risk": 1 - fix, "regret": 1 - fix,
            "combined_utility_regret": 1 - fix,
            "normalized_combined_utility_regret": 1 - fix,
            "lost_checkable": 0, "pre_checkable": 1,
            "secondary_regressions": 0, "secondary_eligible": 1,
            "fidelity": {"exact_semantic_action": bool(fix)},
        }},
    }


def test_difference_in_differences_counts_new_a1_fix() -> None:
    paired = {"example": {"parent_a1": row(0), "best_a1": row(1),
                          "parent_b0": row(0), "best_b0": row(0)}}
    observed = effect.effect_for_sample(compare, paired, ["example"])
    assert observed["primary_fix"] == {
        "a1_change": 1.0, "b0_change": 0.0, "a1_minus_b0_change": 1.0,
    }
    assert observed["risk"]["a1_minus_b0_change"] == -1.0
