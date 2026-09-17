"""Small controls for the impact study; never reads generated datasets."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


SPEC = importlib.util.spec_from_file_location("secondary_impact_audit", Path(__file__).with_name("compare_secondary_labels.py"))
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def row(index, *, primary=10, secondary=20, eligible=True, before="satisfied", after="satisfied"):
    return {"source_index": index, "source_key": f"fixture:{index}", "constraint_id": primary,
            "constraint_type": "single", "core_eligible": eligible,
            "factor_constraint_ids": [primary, secondary],
            "factor_outcome_pre": ["violated", before], "factor_outcome_post_gold": ["satisfied", after]}


def test_merges_strata_before_joining_and_decodes_each_generations_ids(tmp_path):
    old = [row(1), row(3), row(5), row(2, eligible=False)]
    new = [row(2, primary=100, secondary=200), row(4, primary=100, secondary=200),
           row(5, primary=100, secondary=200),
           row(1, primary=100, secondary=200, eligible=False, before="violated", after="unknown")]
    paths = [tmp_path / name for name in ("old.parquet", "new.parquet")]
    for path, rows in zip(paths, (old, new)):
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    streams = [AUDIT.selected_rows(path, split="val_verified", expected_rows=4) for path in paths]
    result = AUDIT.compare_rows(*streams, old_terms={10: "primary", 20: "secondary"},
        new_terms={100: "primary", 200: "secondary"}, families={"primary": "single", "secondary": "valueType"})
    assert result["rows"]["common"] == 3
    assert result["rows"]["added"] == result["rows"]["removed"] == 1
    assert result["rows"]["common_with_changed_expressibility"] == 2
    assert result["rows"]["common_with_changed_secondary_label"] == 1
    assert result["secondary_outcomes"]["pre"]["matched_checks"] == 3
    assert result["secondary_outcomes"]["pre"]["transitions"]["satisfied->violated"] == 1
    assert result["secondary_outcomes"]["post"]["transitions"]["satisfied->unknown"] == 1
    assert result["secondary_outcomes"]["post"]["by_constraint_family"]["valueType"]["changed_checks"] == 1
    assert result["rows"]["common_with_changed_primary_label"] == 0


def test_definitions_added_or_removed_are_not_counted_as_label_changes():
    result = AUDIT.compare_rows([row(1)], [row(1, secondary=30)],
        old_terms={10: "primary", 20: "old"}, new_terms={10: "primary", 30: "new"},
        families={"primary": "single", "old": "inverse", "new": "valueType"})
    assert result["rows"]["common"] == 1
    assert result["rows"]["common_with_changed_secondary_selection"] == 1
    assert result["rows"]["common_with_changed_secondary_label"] == 0
    assert result["secondary_outcomes"]["pre"]["matched_checks"] == 0
    assert result["secondary_vectors"]["secondary_definitions_added_on_common_rows"] == 1
    assert result["secondary_vectors"]["secondary_definitions_removed_on_common_rows"] == 1


def test_stratum_sort_violation_is_detected(tmp_path):
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([row(2), row(1)]), path)
    with pytest.raises(ValueError, match="not strictly ordered"):
        list(AUDIT.selected_rows(path, split="train", expected_rows=2))
