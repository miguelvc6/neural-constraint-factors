"""Expanded candidate pools preserve the registered eight-action prefix."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/probe_expanded_candidate_support.py"
SPEC = importlib.util.spec_from_file_location("expanded_candidate_support_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
expanded = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(expanded)


def test_expansion_keeps_original_order_and_deduplicates() -> None:
    original = [tuple([index] * 6) for index in range(8)]
    deterministic = [original[0], tuple([8] * 6), tuple([11] * 6)]
    a1 = [original[2], tuple([9] * 6)]
    b0 = [original[3], tuple([10] * 6)]
    pool, origins = expanded.expand_preserving_first_eight(
        original, deterministic, a1, b0, cap=12, reverse=False
    )
    assert pool[:8] == original
    assert pool[8:] == [tuple([8] * 6), tuple([9] * 6),
                        tuple([10] * 6), tuple([11] * 6)]
    assert origins == ["registered_v2"] * 8 + ["deterministic", "a1", "b0", "deterministic"]
    reversed_pool, _ = expanded.expand_preserving_first_eight(
        original, deterministic, a1, b0, cap=11, reverse=True
    )
    assert reversed_pool[8:] == [tuple([8] * 6), tuple([10] * 6), tuple([9] * 6)]
