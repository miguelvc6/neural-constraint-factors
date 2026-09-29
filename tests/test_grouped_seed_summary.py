"""Three-seed development gates retain per-seed direction and denominators."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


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

    def test_portable_h100_replay_rebinds_to_verified_a30_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_root = root / "incoming_h100" / "seed44"
            replay = seed_root / "replay_all"
            replay.mkdir(parents=True)
            parent_plan = root / summary.PARENT_PLAN
            parent_plan.parent.mkdir(parents=True)
            plan = {"seeds": [42, 43, 44], "confirmation_rows_used": 0,
                    "runs": {}}
            bindings = {}
            for model in ("a1", "b0"):
                parent = root / "models" / f"{model}_seed44"
                parent.mkdir(parents=True)
                config = parent / "config.json"
                checkpoint = parent / "checkpoint.pth"
                config.write_text(json.dumps({"comparison_protocol": {
                    "system": model.upper(), "seed": 44,
                    "confirmation_rows_used": 0}}))
                checkpoint.write_bytes((model + "-parent").encode())
                plan["runs"][f"{model.upper()}:44"] = {
                    "config": str(config.relative_to(root))}
                joint = seed_root / f"joint_{model}"
                joint.mkdir()
                joint_config = joint / "config.json"
                joint_checkpoint = joint / "best.pt"
                joint_config.write_text(json.dumps({
                    "parent_config_sha256": summary.sha256(config),
                    "parent_checkpoint_sha256": summary.sha256(checkpoint),
                    "source_commit": "frozen-commit",
                    "args": {"model": model}}))
                joint_checkpoint.write_bytes((model + "-joint").encode())
                bindings[model] = {
                    "config_sha256": summary.sha256(joint_config),
                    "best_sha256": summary.sha256(joint_checkpoint)}
            parent_plan.write_text(json.dumps(plan))
            (replay / "status.json").write_text(json.dumps({"status": "complete"}))
            provenance = {
                "stage": "grouped_common_device_joint_replay",
                "validation_scope": "all", "source_commit": "frozen-commit",
                "artifact_roots": {"a1_parent": "/inaccessible/h100/a1",
                                   "b0_parent": "/inaccessible/h100/b0"},
                "joint_runs": bindings}
            (replay / "provenance.json").write_text(json.dumps(provenance))
            comparison = replay / "paired_subject_analysis.json"
            comparison.write_text(json.dumps({
                **report(), "status": "complete",
                "stage": "paired_grouped_joint_development_comparison",
                "replay_status_sha256": summary.sha256(replay / "status.json"),
                "replay_provenance_sha256": summary.sha256(replay / "provenance.json")}))
            with patch.object(summary, "PARENT_PLAN_SHA256", summary.sha256(parent_plan)):
                loaded, _ = summary.load_seed(comparison, 44, root)
                self.assertEqual(loaded["status"], "complete")
                (seed_root / "joint_a1/best.pt").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "joint artifacts differ"):
                    summary.load_seed(comparison, 44, root)


if __name__ == "__main__":
    unittest.main()
