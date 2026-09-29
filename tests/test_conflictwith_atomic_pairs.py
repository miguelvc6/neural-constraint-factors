"""Atomic pair membership is action-only; safety labels are read afterward."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/probe_conflictwith_atomic_pairs.py"
SPEC = importlib.util.spec_from_file_location("conflict_atomic_pairs_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_cross_product_excludes_existing_and_ignores_labels() -> None:
    slots = [
        [1, 2, 3, 0, 0, 0],
        [0, 0, 0, 4, 5, 6],
        [7, 8, 9, 0, 0, 0],
        [0, 0, 0, 10, 11, 12],
        [1, 2, 3, 4, 5, 6],
    ]
    row = {"candidates": [{"slots": action, "primary_fix": False} for action in slots]}
    first, counts = probe.paired_candidates(row, 2, 2)
    assert first == [(7, 8, 9, 4, 5, 6),
                     (1, 2, 3, 10, 11, 12),
                     (7, 8, 9, 10, 11, 12)]
    assert counts["new_pairs"] == 3
    for item in row["candidates"]:
        item["primary_fix"] = True
        item["lost_checkable"] = 10
    assert probe.paired_candidates(row, 2, 2) == (first, counts)


def test_support_requires_checkability_and_secondary_preservation() -> None:
    options = [
        {"index": 0, "primary_fix": True, "base_preserved": True,
         "lost_checkable": 1, "secondary_regressions": 0},
        {"index": 1, "primary_fix": True, "base_preserved": True,
         "lost_checkable": 0, "secondary_regressions": 1},
        {"index": 2, "primary_fix": False, "base_preserved": True,
         "lost_checkable": 0, "secondary_regressions": 0},
    ]
    result = probe.support(options)
    assert result["checkability_safe_fix"]
    assert not result["fully_safe_fix"]
    assert result["checkability_safe_indices"] == [1]
