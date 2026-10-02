"""Keep unfavorable and uninformative replication results visible."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/summarize_grouped_action_model_three_seeds.py"
spec = importlib.util.spec_from_file_location("action_model_summary_test", SOURCE)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class ModelSummaryTest(unittest.TestCase):
    def paired(self, delta=-0.5):
        means = {"a1_graph_only": 0.1, "a1_graph_plus_action": 0.2,
                 "b0_graph_only": 0.2, "b0_graph_plus_action": 0.7}
        return {"rows": 24, "canonical_subject_groups": 24, "forms": {
            form: {"mean_pair_accuracy": means.copy(),
                   "a1_minus_b0_graph_plus_action": delta,
                   "paired_subject_bootstrap_ci95": [-0.6, -0.4]}
            for form in ("max_product", "max_min")}}

    def test_unfavorable_replication_is_retained_in_report(self):
        record = summary.normalize_pair(43, self.paired())
        self.assertAlmostEqual(record["primary_product"]["a1_minus_b0_action"], -0.5)
        self.assertAlmostEqual(record["primary_product"]["descriptive_difference_in_action_gain"], -0.4)
        self.assertIn("-50.00", summary.report([record]))

    def test_inconsistent_reported_contrast_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "contrast"):
            summary.normalize_pair(43, self.paired(delta=0.5))

    def test_empty_informative_population_remains_unavailable(self):
        paired = self.paired()
        paired.update(rows=0, canonical_subject_groups=0)
        for item in paired["forms"].values():
            item["mean_pair_accuracy"] = {name: None for name in item["mean_pair_accuracy"]}
            item["a1_minus_b0_graph_plus_action"] = None
            item["paired_subject_bootstrap_ci95"] = None
        record = summary.normalize_pair(44, paired)
        self.assertIsNone(record["primary_product"]["a1_minus_b0_action"])
        self.assertIn("n/a", summary.report([record]))

    def test_hash_mismatch_prevents_reading_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "summary.json").write_text("{}\n")
            summary.write_json(root / "status.json", {"status": "complete", "summary.json_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "artifact differs"):
                summary.checked_evaluation(root)


if __name__ == "__main__":
    unittest.main()
