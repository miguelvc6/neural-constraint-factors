"""The diagnostic waives base loss only for action-defined paired replacements."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_oneof_replacement_policy.py"
SPEC = importlib.util.spec_from_file_location("oneof_replacement_policy_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def test_structural_replacement_uses_only_action_geometry_and_base_loss() -> None:
    pair = [11, 12, 14, 11, 12, 13]
    assert audit.structural_replacement(pair, False)
    assert not audit.structural_replacement(pair, True)
    assert not audit.structural_replacement([0, 0, 0, 11, 12, 13], False)
    assert not audit.structural_replacement([11, 99, 14, 11, 12, 13], False)
    assert not audit.structural_replacement([11, 12, 13, 11, 12, 13], False)


def test_replacement_policy_changes_symbolic_oracle_without_changing_labels() -> None:
    identity = {"constraint_type": "oneOf", "source_key": "val:1"}
    row = {
        "identity": identity,
        "candidates": Array([
            [0, 0, 0, 0, 0, 0],
            [11, 12, 14, 11, 12, 13],
            [0, 0, 0, 11, 12, 13],
        ]),
        "candidate_outcome": Array([[0, 1], [1, 1], [1, 1]]),
        "pre_outcome": Array([0, 1]),
        "base_preserved": Array([True, False, False]),
        "primary_factor_index": 0,
    }
    support = {"identity": identity, "focus_replacements": [{"index": 1}]}
    baseline = {kind: {"identity": identity, "selection": {"0.0": {
        "candidate_index": 0, "primary_fix": 0, "base_preserved": 1,
    }}} for kind in ("a1", "b0")}
    result = audit.analyze_row(row, support, baseline)
    assert result["structural_fix_indices"] == [1]
    assert result["safe_structural_fix_indices"] == [1]
    assert result["choices"]["original_oracle"]["candidate_index"] == 0
    assert result["choices"]["replacement_oracle"]["candidate_index"] == 1
    assert result["choices"]["replacement_oracle"]["primary_fix"] == 1
    assert result["choices"]["a1_original"]["primary_fix"] == 0
