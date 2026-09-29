"""Keep the off-pressure release paired to the frozen primary recipe."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "scripts/queue_grouped_pressure_off_consequence.py"
spec = importlib.util.spec_from_file_location("pressure_queue_tested", SOURCE)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class PressureOffPlanTest(unittest.TestCase):
    def test_seed43_uses_fixed_on_pool_and_matched_schedule(self):
        recipe = {"cache_batch_size": 8, "head_epochs": 12, "head_patience": 4,
                  "head_batch_rows": 16, "joint_epochs": 8,
                  "consequence_only_epochs": 2, "min_free_gib": 40}
        parents = {"runs": {"A1:43": {"config": "models/on_a1/config.json"},
                            "B0:43": {"config": "models/b0/config.json"}}}
        off = {"runs": {"43": {"config": "models/off_a1/config.json"}}}
        with patch.object(queue, "preconditions", return_value=(recipe, parents, off)), \
             patch.object(queue, "sha256", return_value="a" * 64):
            plan = queue.build_plan(Path("/tmp/pressure-test"), "h100", 43)
        self.assertEqual([job["id"] for job in plan["jobs"]], list(queue.JOB_NAMES))
        train, val, head, joint, replay, compare = [job["argv"] for job in plan["jobs"]]
        self.assertIn("seed43/cache_train", " ".join(train))
        self.assertIn("seed43/cache_val", " ".join(val))
        self.assertNotIn("validator", " ".join(train + val))
        self.assertIn("--off-a1-parent", train)
        self.assertEqual(head[head.index("--seed") + 1], "43")
        self.assertEqual(joint[joint.index("--seed") + 1], "91428")
        self.assertEqual(joint[joint.index("--epochs") + 1], "8")
        self.assertEqual(joint[joint.index("--consequence-only-epochs") + 1], "2")
        self.assertEqual(joint[joint.index("--pressure-mode") + 1], "off")
        self.assertEqual(replay[replay.index("--validation-scope") + 1], "all")
        self.assertIn("seed43/replay_all", " ".join(compare))
        self.assertEqual(plan["min_free_gib"], 40)


if __name__ == "__main__":
    unittest.main()
