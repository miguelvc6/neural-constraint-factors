"""Three-seed development gates retain per-seed direction and denominators."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/summarize_grouped_joint_seeds.py"
spec = importlib.util.spec_from_file_location("summarize_grouped_joint_seeds", SOURCE)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def report(contrast_delta=0.03, regret_delta=-0.02, checkability_delta=-0.01):
    metrics = {
        "known_contrast_accuracy": {"a1": 0.63 + contrast_delta,
                                    "b0": 0.63, "delta_a1_minus_b0": contrast_delta},
        "regret": {"a1": 0.20 + regret_delta, "b0": 0.20,
                   "delta_a1_minus_b0": regret_delta},
        "checkability_loss_rate": {"a1": 0.05 + checkability_delta,
                                   "b0": 0.05, "delta_a1_minus_b0": checkability_delta},
    }
    member = {"rows": 500, "subject_groups": 450, "informative_rows": 250,
              "metrics": metrics}
    return {"analyses": {scope: member for scope in summary.SCOPES}}


class GroupedSeedSummaryTest(unittest.TestCase):
    def test_gate_needs_mean_margins_and_all_three_directions(self):
        reports = {seed: report() for seed in (42, 43, 44)}
        result = {scope: summary.summarize(reports, scope) for scope in summary.SCOPES}
        gate = summary.development_gate(result)
        self.assertEqual(gate["status"], "exploratory_resource_gate_pass")
        self.assertEqual(result["selection_event"]["metrics"]["regret"]["favorable_seed_count"], 3)
        reports[44] = report(regret_delta=0.001)
        result = {scope: summary.summarize(reports, scope) for scope in summary.SCOPES}
        gate = summary.development_gate(result)
        self.assertEqual(gate["status"], "exploratory_resource_gate_fail")
        self.assertFalse(gate["criteria"]["regret_direction_all_three"])

    def test_missing_contrast_is_inconclusive(self):
        reports = {seed: report() for seed in (42, 43, 44)}
        reports[44]["analyses"]["selection_event"]["metrics"]["known_contrast_accuracy"]["a1"] = None
        result = {scope: summary.summarize(reports, scope) for scope in summary.SCOPES}
        self.assertEqual(summary.development_gate(result)["status"], "inconclusive")

    def test_complete_three_seed_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for seed in (42, 43, 44):
                replay = root / f"seed{seed}"
                replay.mkdir()
                parents = {}
                for model in ("a1", "b0"):
                    parent = replay / f"{model}_parent"
                    parent.mkdir()
                    (parent / "config.json").write_text(json.dumps({
                        "comparison_protocol": {"system": model.upper(),
                                                "seed": seed,
                                                "confirmation_rows_used": 0}}))
                    parents[model + "_parent"] = str(parent)
                (replay / "status.json").write_text(json.dumps({"status": "complete"}))
                (replay / "provenance.json").write_text(json.dumps({
                    "stage": "grouped_common_device_joint_replay",
                    "validation_scope": "all", "source_commit": "frozen-commit",
                    "artifact_roots": parents}))
                analysis = {**report(), "status": "complete",
                            "stage": "paired_grouped_joint_development_comparison",
                            "source_sha256": "same-method",
                            "replay_status_sha256": summary.sha256(replay / "status.json"),
                            "replay_provenance_sha256": summary.sha256(replay / "provenance.json"),
                            "metadata": {"source_keys_sha256": "same-rows",
                                         "subject_role_map_sha256": "same-groups",
                                         "parquet_sha256": "same-parquet",
                                         "rows_by_role": {"selection_event": 250,
                                                          "selection_ordinary": 250},
                                         "subjects_by_role": {"selection_event": 225,
                                                              "selection_ordinary": 225}},
                            "bootstrap": {"unit": "canonical grouped subject", "paired": True,
                                          "strata": "fixed", "draws": 2000, "seed": 91427}}
                path = replay / "paired_subject_analysis.json"
                path.write_text(json.dumps(analysis))
                paths[seed] = path
            output = root / "three_seed_summary.json"
            summary.run(SimpleNamespace(seed42=str(paths[42]), seed43=str(paths[43]),
                                        seed44=str(paths[44]), output=str(output)))
            result = json.loads(output.read_text())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["event_development_gate"]["status"],
                             "exploratory_resource_gate_pass")
            self.assertEqual(result["source_keys_sha256"], "same-rows")


if __name__ == "__main__":
    unittest.main()
