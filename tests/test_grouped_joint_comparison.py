"""Paired subject-group bootstrap and pooled-rate checks for grouped replay."""
import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/compare_grouped_joint_replay.py"
spec = importlib.util.spec_from_file_location("compare_grouped_joint_replay", SOURCE)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def record(key, primary, lost, pre, family="conflictWith"):
    return {"identity": {"source_key": key, "constraint_type": family},
            "known_contrast_accuracy": float(primary),
            "selection": {"0.0": {
                "risk": float(1 - primary), "regret": float(1 - primary),
                "normalized_regret": float(1 - primary),
                "primary_fix": primary, "eppf": primary, "base_preserved": 1,
                "lost_checkable": lost, "pre_checkable": pre,
                "secondary_regressions": 0, "secondary_eligible": 1,
                "fidelity": {"actions": {"add": {"tp": primary, "fp": 0,
                                                  "fn": 1 - primary}},
                             "exact_semantic_action": bool(primary)}}}}


class GroupedJointComparisonTest(unittest.TestCase):
    def test_rates_pool_denominators_not_row_percentages(self):
        rows = [record("a", 1, 1, 1), record("b", 0, 0, 9)]
        values = comparison.metric_values(rows)
        self.assertAlmostEqual(values["checkability_loss_rate"], 0.1)
        self.assertAlmostEqual(values["primary_fix"], 0.5)

    def test_bootstrap_keeps_mixed_family_subject_intact(self):
        data = [
            ("e1", "selection_event", "subject-1", "conflictWith", 0),
            ("e2", "selection_event", "subject-2", "conflictWith", 1),
            ("o1", "selection_ordinary", "subject-3", "type", 2),
            ("o2", "selection_ordinary", "subject-3", "single", 3),
        ]
        pairs = {key: (record(key, 1, 0, 1, family),
                       record(key, int(index % 2 == 0), 1, 1, family))
                 for key, role, subject, family, index in data}
        meta = {key: {"role": role, "subject": subject, "family": family,
                      "index": index}
                for key, role, subject, family, index in data}
        first = comparison.analyze_scope(pairs, meta, role=None, draws=30, seed=11)
        second = comparison.analyze_scope(pairs, meta, role=None, draws=30, seed=11)
        self.assertEqual(first, second)
        self.assertEqual(first["rows"], 4)
        self.assertEqual(first["subject_groups"], 3)
        self.assertEqual(first["mixed_primary_family_subject_groups"], 1)
        self.assertEqual(first["metrics"]["primary_fix"]["delta_a1_minus_b0"], 0.5)
        self.assertEqual(first["metrics"]["primary_fix"]["valid_draws"], 30)


if __name__ == "__main__":
    unittest.main()
