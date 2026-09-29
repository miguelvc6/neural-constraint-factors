"""The oneOf audit distinguishes corrected replacements from focus deletion."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_oneof_replacement_support.py"
SPEC = importlib.util.spec_from_file_location("oneof_replacement_support_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_focus_replacement_requires_same_subject_predicate_and_new_object() -> None:
    focus = (11, 12, 13)
    def candidate(slots, *, fixed=True, preserved=False):
        return {"slots": slots, "primary_fix": fixed, "base_preserved": preserved}
    assert audit.is_focus_replacement(candidate([11, 12, 14, 11, 12, 13]), focus)
    assert not audit.is_focus_replacement(candidate([0, 0, 0, 11, 12, 13]), focus)
    assert not audit.is_focus_replacement(candidate([11, 99, 14, 11, 12, 13]), focus)
    assert not audit.is_focus_replacement(candidate([11, 12, 14, 11, 12, 99]), focus)
    assert not audit.is_focus_replacement(candidate([11, 12, 13, 11, 12, 13]), focus)
    assert not audit.is_focus_replacement(candidate([11, 12, 14, 11, 12, 13], fixed=False), focus)


def test_focus_delete_is_found_after_interleaved_model_proposals() -> None:
    record = {"candidates": [
        {"slots": [0] * 6, "primary_fix": False, "base_preserved": True},
        {"slots": [11, 12, 13, 11, 12, 13], "primary_fix": False, "base_preserved": True},
        {"slots": [11, 12, 14, 11, 12, 13], "primary_fix": True, "base_preserved": False},
        {"slots": [0, 0, 0, 11, 12, 13], "primary_fix": True, "base_preserved": False},
    ]}
    assert audit.focus_delete_slots(record) == (11, 12, 13)
