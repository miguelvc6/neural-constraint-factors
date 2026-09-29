"""Fixed-pool repair audit distinguishes missing candidates from misranking."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_joint_pilot_pool.py"
SPEC = importlib.util.spec_from_file_location("joint_pilot_pool_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
pool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pool)


def test_safe_repair_exists_in_pool_but_a1_selected_unknown() -> None:
    row = {
        "identity": {"source_key": "example", "constraint_type": "min_count"},
        "primary_factor_index": 0,
        "pre_outcome": torch.tensor([0, 1]),
        "candidate_outcome": torch.tensor([[1, 2], [1, 1], [0, 1]]),
        "base_preserved": torch.tensor([True, True, True]),
    }
    selected_a1 = {"candidate_index": 0, "primary_fix": 1,
                   "base_preserved": 1, "lost_checkable": 1}
    selected_b0 = {"candidate_index": 1, "primary_fix": 1,
                   "base_preserved": 1, "lost_checkable": 0}
    result = pool.diagnose(row, selected_a1, selected_b0)
    summary = pool.summarize([result])
    assert summary["a1_only_bad_repair"]["rows"] == 1
    assert summary["a1_only_bad_repair"]["with_any_safe_repair"] == 1
    assert summary["a1_only_bad_repair"]["with_safe_repair_no_higher_risk_than_selected"] == 1
    assert summary["pool_safe_repair_ceiling"] == 1
