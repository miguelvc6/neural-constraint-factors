"""Expanded candidate pools preserve the registered eight-action prefix."""
from __future__ import annotations

import importlib.util
import json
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


def test_oneof_selection_is_independent_of_row_order_and_model_results(tmp_path: Path) -> None:
    rows = [
        {"identity": {"constraint_type": family, "source_key": key}, "a1": {"primary_fix": value}}
        for family, key, value in (
            ("oneOf", "case-c", False), ("type", "case-x", True),
            ("oneOf", "case-a", True), ("oneOf", "case-b", False),
        )
    ]
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    for row in rows:
        row["a1"]["primary_fix"] = not row["a1"]["primary_fix"]
    second.write_text("\n".join(json.dumps(row) for row in reversed(rows)) + "\n")
    a = expanded.selected_keys(first, selection="oneof-sha", limit=2, seed=91427)
    b = expanded.selected_keys(second, selection="oneof-sha", limit=2, seed=91427)
    assert a == b
    assert len(a) == 2 and set(a) <= {"case-a", "case-b", "case-c"}


def test_family_selection_uses_only_identity(tmp_path: Path) -> None:
    rows = [
        {"identity": {"constraint_type": family, "source_key": key}, "a1": {"primary_fix": fix}}
        for family, key, fix in (("conflictWith", "c-2", False),
                                 ("oneOf", "o-1", True),
                                 ("conflictWith", "c-1", True))
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    selected = expanded.selected_keys(path, selection="family-sha", family="conflictWith",
                                      limit=0, seed=91427)
    rows.reverse()
    for row in rows:
        row["a1"]["primary_fix"] = not row["a1"]["primary_fix"]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert expanded.selected_keys(path, selection="family-sha", family="conflictWith",
                                  limit=0, seed=91427) == selected
    assert set(selected) == {"c-1", "c-2"}
