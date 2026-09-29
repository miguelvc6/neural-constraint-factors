"""The broader replay excludes rows used for joint checkpoint selection."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_joint_consequence_pilot.py"
SPEC = importlib.util.spec_from_file_location("joint_consequence_replay_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class FakeCache:
    def rows(self, split: str):
        assert split == "val"
        return iter(self.values)

    def __init__(self):
        self.values = [
            {"identity": {"source_key": f"{family}:{index}", "constraint_type": family,
                          "split_row_index": position}}
            for position, (family, index) in enumerate(
                (family, index) for family in ("a", "b") for index in range(4)
            )
        ]


class FakeTrainer:
    @staticmethod
    def select_rows(cache, split, per_family, seed):
        assert (split, per_family, seed) == ("val", 2, 9)
        selected = [row for row in cache.values if row["identity"]["source_key"].endswith((":0", ":1"))]
        digest = hashlib.sha256("\n".join(row["identity"]["source_key"] for row in selected).encode()).hexdigest()
        return selected, {"source_keys_sha256": digest, "rows": 4}


def test_remainder_is_disjoint_and_family_balanced() -> None:
    cache = FakeCache()
    trained = FakeTrainer.select_rows(cache, "val", 2, 9)[1]
    remainder, receipt = replay.validation_rows_for_scope(
        cache, FakeTrainer, per_family=2, seed=9, scope="remainder", trained_selection=trained
    )
    assert [row["identity"]["source_key"] for row in remainder] == ["a:2", "a:3", "b:2", "b:3"]
    assert receipt["per_family"] == {"a": 2, "b": 2}
    assert receipt["excluded_checkpoint_selection_sha256"] == trained["source_keys_sha256"]
    with pytest.raises(ValueError, match="identities differ"):
        replay.validation_rows_for_scope(
            cache, FakeTrainer, per_family=2, seed=9, scope="remainder",
            trained_selection={"source_keys_sha256": "wrong", "rows": 4},
        )
