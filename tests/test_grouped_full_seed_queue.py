"""The two GPU queues wait for verified parents and preserve seed plans."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from queue_grouped_full_seeds import (  # noqa: E402
    FULL, STUDY, ensure_plan, local_gpu_ready, parent_files_ready,
    verify_runner,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GroupedFullSeedQueueTest(unittest.TestCase):
    def test_parent_queue_wait_requires_live_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            status = repo / STUDY / "queue_b0_status.json"
            write_json(status, {"status": "running"})
            with patch("queue_grouped_full_seeds.has_session", return_value=True):
                self.assertFalse(local_gpu_ready(repo, "a30"))
            with patch("queue_grouped_full_seeds.has_session", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "no live tmux"):
                    local_gpu_ready(repo, "a30")
            write_json(status, {"status": "complete"})
            self.assertTrue(local_gpu_ready(repo, "a30"))

    def test_transfer_wait_and_plan_reuse_are_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = {"runs": {arm + ":42": {"config": f"models/{arm}/config.json"}
                             for arm in ("A1", "B0")}}
            write_json(repo / STUDY / "queue_b0_status.json",
                       {"status": "running"})
            write_json(repo / STUDY / "a1_collection_status.json",
                       {"status": "waiting_for_a1"})
            with patch("queue_grouped_full_seeds.has_session", return_value=True):
                self.assertFalse(parent_files_ready(repo, 42, "a30", plan))
            for arm in ("A1", "B0"):
                write_json(repo / "models" / arm / "training_complete.json",
                           {"status": "complete"})
            write_json(repo / STUDY / "collection_a1_seed42.json",
                       {"status": "verified"})
            self.assertTrue(parent_files_ready(repo, 42, "a30", plan))
            recipe = repo / "recipe.json"
            recipe.write_text("{}")
            with patch("queue_grouped_full_seeds.prepare",
                       return_value={"host": "a30-seed42", "jobs": []}):
                first = ensure_plan(repo, "a30", 42, recipe)
                self.assertEqual(first, ensure_plan(repo, "a30", 42, recipe))
            with patch("queue_grouped_full_seeds.prepare",
                       return_value={"host": "a30-seed42", "jobs": [1]}):
                with self.assertRaisesRegex(ValueError, "plan differs"):
                    ensure_plan(repo, "a30", 42, recipe)

    def test_completed_transfer_does_not_require_its_old_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = {"runs": {arm + ":43": {"config": f"models/{arm}/config.json"}
                             for arm in ("A1", "B0")}}
            write_json(repo / STUDY / "queue_a1_status.json",
                       {"status": "running"})
            write_json(repo / STUDY / "b0_import_status_v3.json",
                       {"status": "complete"})
            write_json(repo / STUDY / "b0_import_seed43.json",
                       {"status": "verified"})
            write_json(repo / "models/B0/training_complete.json",
                       {"status": "complete"})
            with patch("queue_grouped_full_seeds.has_session", return_value=False):
                self.assertFalse(parent_files_ready(repo, 43, "h100", plan))
            write_json(repo / "models/A1/training_complete.json",
                       {"status": "complete"})
            self.assertTrue(parent_files_ready(repo, 43, "h100", plan))

    def test_runner_roster_and_plan_hash_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = repo / "plan.json"
            plan.write_text("{}")
            ledger = repo / FULL / "runner/a30-seed42.json"
            names = ("cache_train", "cache_val", "head_a1", "head_b0",
                     "joint_a1", "joint_b0", "replay_all", "compare")
            from queue_grouped_full_seeds import sha256
            write_json(ledger, {"status": "complete", "plan_sha256": sha256(plan),
                                "jobs": {name: {"status": "complete"}
                                         for name in names}})
            receipt = verify_runner(repo, 42, "a30", plan)
            self.assertEqual(receipt["plan_sha256"], sha256(plan))
            value = json.loads(ledger.read_text())
            value["jobs"]["compare"]["status"] = "failed"
            write_json(ledger, value)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify_runner(repo, 42, "a30", plan)


if __name__ == "__main__":
    unittest.main()
