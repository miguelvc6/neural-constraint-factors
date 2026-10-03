"""The paired pathway metric uses every informative row in each seed pool."""
import importlib.util
import os
from pathlib import Path
import unittest


SOURCE = Path(os.environ.get("PRESSURE_ACTION_EVALUATOR_SOURCE",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_grouped_pressure_off_action_auxiliary.py"))
spec = importlib.util.spec_from_file_location("pathway_informative_population_test", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class InformativePopulationTest(unittest.TestCase):
    def records(self, count):
        records = {}
        for mode in ("on", "off"):
            for variant in module.VARIANTS:
                value = 0.9 if mode == "on" and variant == "graph_plus_action" else 0.5
                records["selection_event", mode, variant] = [
                    {"source_key": str(i), "safe_candidates": [0], "harmful_repair_candidates": [1],
                     "safe_vs_harmful_repair_pair_accuracy": {form: value for form in module.FORMS}}
                    for i in range(count)]
        return records, {str(i): "subject" + str(i) for i in range(count)}

    def test_twenty_four_and_104_subject_pools_use_identical_metric(self):
        for count in (24, 104):
            records, subjects = self.records(count)
            paired = module.paired_contrast(records, subjects, None, seed=44, draws=100)
            self.assertEqual(paired["mixed_event_rows"], count)
            self.assertEqual(paired["canonical_subject_groups"], count)
            self.assertAlmostEqual(paired["forms"]["max_product"]["difference_in_differences"], 0.4)

    def test_mismatched_arm_population_is_still_rejected(self):
        records, subjects = self.records(104)
        records["selection_event", "off", "graph_plus_action"].pop()
        with self.assertRaisesRegex(ValueError, "differs across pathway arms"):
            module.paired_contrast(records, subjects, None, seed=44, draws=100)

    def test_empty_population_cannot_produce_a_spurious_gain(self):
        records, subjects = self.records(0)
        with self.assertRaisesRegex(ValueError, "No informative"):
            module.paired_contrast(records, subjects, None, seed=44, draws=100)


if __name__ == "__main__":
    unittest.main()
