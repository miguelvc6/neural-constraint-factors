"""Three-seed pressure summary retains seed variation and unavailable metrics."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/summarize_grouped_pressure_control.py"
spec = importlib.util.spec_from_file_location("pressure_summary_tested", SOURCE)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class ThreeSeedSummaryTest(unittest.TestCase):
    def test_reports_mean_direction_and_missing_metric(self):
        comparisons = {}
        for seed, delta in zip(summary.SEEDS, (0.1, 0.2, -0.1)):
            comparison = {"analyses": {}}
            for scope in summary.SCOPES:
                comparison["analyses"][scope] = {"subject_groups": 8,
                    "metrics": {
                        "primary_fix": {"pressure_on": 0.5 + delta,
                            "pressure_off": 0.5,
                            "delta_on_minus_off": delta,
                            "favorable_direction": "positive"},
                        "known_contrast_accuracy": {"pressure_on": None,
                            "pressure_off": None, "delta_on_minus_off": None,
                            "favorable_direction": "positive"},
                    }}
            comparisons[str(seed)] = comparison
        result = summary.summarize(comparisons)
        metric = result["selection_event"]["metrics"]["primary_fix"]
        self.assertAlmostEqual(metric["mean_seed_delta_on_minus_off"], 0.2 / 3)
        self.assertEqual(metric["favorable_seed_count"], 2)
        self.assertEqual(metric["min_seed_delta"], -0.1)
        self.assertIsNone(result["all"]["metrics"]["known_contrast_accuracy"]
                          ["mean_seed_delta_on_minus_off"])


if __name__ == "__main__":
    unittest.main()
