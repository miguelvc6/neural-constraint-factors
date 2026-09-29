"""Receipt gates for the autonomous grouped candidate-cache profile."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "scripts/queue_grouped_consequence_profile.py"
spec = importlib.util.spec_from_file_location("grouped_consequence_profile_queue", SOURCE)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class GroupedConsequenceProfileQueueTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.study = self.repo / queue.STUDY
        self.study.mkdir(parents=True)
        self.plan = {"variant": "grouped-v1", "identity_contract_sha256": "",
                     "runs": {"B0:42": {"config": "models/b0/config.json"},
                              "A1:42": {"config": "models/a1/config.json"}}}

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + "\n")

    def test_waits_for_free_gpu_and_verified_a1_parent(self):
        self.write(self.study / "queue_b0_status.json",
                   {"status": "seed_complete", "receipts": {"B0:42": {}}})
        self.assertEqual(queue.check_ready(self.repo, self.plan)[:2],
                         (False, "waiting_for_b0_gpu"))
        self.write(self.study / "queue_b0_status.json", {"status": "complete"})
        self.assertEqual(queue.check_ready(self.repo, self.plan)[:2],
                         (False, "waiting_for_a1_seed42"))
        self.write(self.study / "a1_collection_status.json",
                   {"status": "failed", "error": "bad transfer"})
        with self.assertRaisesRegex(RuntimeError, "bad transfer"):
            queue.check_ready(self.repo, self.plan)

    def test_ready_requires_matching_independent_receipts(self):
        identity_path = self.repo / "data/interim/grouped-v1/identity_contract.json"
        self.write(identity_path, {"generation": "grouped-v1"})
        self.plan["identity_contract_sha256"] = queue.sha256(identity_path)
        self.write(self.study / "queue_b0_status.json",
                   {"status": "complete", "receipts": {
                       "B0:42": {"checkpoint_sha256": "b0hash"}}})
        self.write(self.study / "collection_a1_seed42.json",
                   {"status": "verified", "plan_sha256": queue.PLAN_SHA256,
                    "seed": 42, "checkpoint_sha256": "a1hash"})
        b0_module = types.ModuleType("queue_grouped_parent_runs")
        b0_module.verify_completion = lambda *_: {
            "artifacts": {"checkpoint.pth": {"sha256": "b0hash"}}}
        a1_module = types.ModuleType("verify_grouped_parent_collection")
        a1_module.verify_seed = lambda *_: {
            "seed": 42, "checkpoint_sha256": "a1hash"}
        with patch.object(queue, "load_module", side_effect=lambda name, _path:
                          b0_module if name == "grouped_profile_parent_queue_v1"
                          else a1_module):
            ready, reason, parents = queue.check_ready(self.repo, self.plan)
            self.assertTrue(ready)
            self.assertEqual(reason, "ready")
            self.assertEqual(parents["a1_checkpoint_sha256"], "a1hash")
            self.assertEqual(parents["b0_checkpoint_sha256"], "b0hash")
            self.write(self.study / "queue_b0_status.json",
                       {"status": "complete", "receipts": {
                           "B0:42": {"checkpoint_sha256": "wrong"}}})
            with self.assertRaisesRegex(ValueError, "B0 queue"):
                queue.check_ready(self.repo, self.plan)


if __name__ == "__main__":
    unittest.main()
