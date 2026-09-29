"""Fixed-budget selective readout ranks only registered graph scores."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "selective_repair_test_target",
    ROOT / "scripts/analyze_conflictwith_selective_repair.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_fixed_budget_orders_by_score_with_stable_ties():
    rows = [
        {"source_key": "b", "graph_score": .8, "safe_exists": True, "selected_safe": True},
        {"source_key": "a", "graph_score": .8, "safe_exists": True, "selected_safe": False},
        {"source_key": "c", "graph_score": .7, "safe_exists": False, "selected_safe": False},
        {"source_key": "d", "graph_score": .1, "safe_exists": True, "selected_safe": True},
    ]
    readout = module.budget_readout(rows, (2, 3))
    assert readout["2"]["source_keys"] == ["a", "b"]
    assert readout["2"]["safe_selected"] == 1
    assert readout["2"]["safe_option_available"] == 2
    assert readout["2"]["safe_precision"] == .5
    assert readout["3"]["unsafe_selected"] == 2
