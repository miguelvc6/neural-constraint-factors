"""The cache audit handles several fixing deletions on one oneOf graph."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_oneof_cache_support.py"
SPEC = importlib.util.spec_from_file_location("oneof_cache_support_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def test_multiple_fixing_deletions_match_replacement_to_its_focus() -> None:
    row = {
        "identity": {"constraint_type": "oneOf", "source_key": "train:1"},
        "candidates": Array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 11, 12, 13],
            [0, 0, 0, 11, 12, 14],
            [11, 12, 15, 11, 12, 14],
            [11, 12, 15, 11, 99, 13],
        ]),
        "candidate_sources": ["deterministic", "a1", "b0", "a1", "b0"],
        "candidate_outcome": Array([[0, 1], [1, 1], [1, 1], [1, 1], [1, 1]]),
        "pre_outcome": Array([0, 1]),
        "base_preserved": Array([True, False, False, False, False]),
        "primary_factor_index": 0,
    }
    result = audit.row_support(row)
    assert result["focus_delete_indices"] == [1, 2]
    assert result["focus_replacements"] == [{
        "index": 3,
        "source": "a1",
        "matching_focus_delete_indices": [2],
        "lost_checkable": 0,
        "secondary_regressions": 0,
    }]
    assert result["fully_safe_replacement_indices"] == [3]
