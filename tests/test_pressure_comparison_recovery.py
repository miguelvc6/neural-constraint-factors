"""Recovery changes the comparison command while preserving scientific jobs."""
import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/recover_grouped_pressure_comparison.py"
spec = importlib.util.spec_from_file_location("pressure_comparison_recovery_test", SOURCE)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


class RecoveryPlanTest(unittest.TestCase):
    def test_training_replay_and_original_binding_are_preserved(self):
        jobs = [{"id": name, "argv": ["python", name], "expected_artifacts": [name]}
                for name in ("recode_train", "recode_val", "head_a1", "joint_a1", "replay_a1")]
        jobs.append({"id": "compare", "argv": ["python", str(recovery.OLD_COMPARISON),
                                                 "--draws", "2000"],
                     "expected_artifacts": ["paired.json"]})
        plan = {"jobs": jobs, "source_files": {str(recovery.OLD_COMPARISON): "old"},
                "parent_checkpoint_sha256": {"on": "on", "off": "off"}}
        repaired = recovery.repaired_plan(plan)
        self.assertEqual(repaired["jobs"][:-1], plan["jobs"][:-1])
        self.assertEqual(repaired["jobs"][-1]["argv"][2:], plan["jobs"][-1]["argv"][2:])
        self.assertEqual(repaired["jobs"][-1]["expected_artifacts"], ["paired.json"])
        self.assertEqual(repaired["parent_checkpoint_sha256"], plan["parent_checkpoint_sha256"])
        self.assertEqual(repaired["source_files"][str(recovery.OLD_COMPARISON)], "old")
        self.assertEqual(repaired["source_files"][str(recovery.NEW_COMPARISON)], recovery.NEW_SHA256)
        self.assertEqual(plan["jobs"][-1]["argv"][1], str(recovery.OLD_COMPARISON))

    def test_unexpected_comparison_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "original comparison"):
            recovery.repaired_plan({"jobs": [{"id": "compare", "argv": ["python", "other.py"]}],
                                    "source_files": {}})


if __name__ == "__main__":
    unittest.main()
