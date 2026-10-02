"""A verified parent dependency remains valid throughout waiter cleanup."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace


SOURCE = (Path(__file__).resolve().parents[1] /
          "scripts/transfer_grouped_pressure_off_parent_early.py")
spec = importlib.util.spec_from_file_location("early_handoff_tested", SOURCE)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


class EarlyHandoffTest(unittest.TestCase):
    def test_retirement_uses_exact_session_target(self):
        results = [SimpleNamespace(returncode=0), SimpleNamespace(returncode=0),
                   SimpleNamespace(returncode=1)]
        with patch.object(handoff.subprocess, "run", side_effect=results) as run:
            handoff.retire_waiter(Path("/unused"), "grouped-pressure-off-import")
        for call in run.call_args_list:
            self.assertEqual(call.args[0][-2:], ["-t", "=grouped-pressure-off-import"])

    def test_consumer_has_verified_dependency_when_old_session_disappears(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dependency = root / "import_status.json"
            own_status = root / "early_import_status.json"
            handoff.write_json(dependency, {"status": "waiting_for_manifest"})
            receipt = {"status": "verified", "seed42_checkpoint_sha256": "a" * 64}
            observed = []

            def consumer_at_retirement(repo, session):
                observed.append(handoff.read_json(dependency))
                self.assertEqual(session, "grouped-pressure-off-import")

            with patch.object(handoff, "retire_waiter", consumer_at_retirement):
                handoff.publish_import_receipt(root, dependency, own_status, receipt)
            self.assertEqual(observed, [receipt])
            self.assertEqual(handoff.read_json(dependency), receipt)
            self.assertTrue(handoff.read_json(own_status)["original_waiter_retired"])

    def test_cleanup_failure_does_not_revoke_or_mutate_verified_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dependency = root / "import_status.json"
            own_status = root / "early_import_status.json"
            receipt = {"status": "verified", "seed42_checkpoint_sha256": "b" * 64}
            published_hashes = []

            def failed_cleanup(repo, session):
                published_hashes.append(handoff.sha256(dependency))
                raise RuntimeError("cleanup unavailable")

            with patch.object(handoff, "retire_waiter", failed_cleanup), \
                    self.assertRaisesRegex(RuntimeError, "cleanup unavailable"):
                handoff.publish_import_receipt(root, dependency, own_status, receipt)
            self.assertEqual(handoff.read_json(dependency), receipt)
            self.assertEqual(handoff.sha256(dependency), published_hashes[0])
            self.assertEqual(handoff.read_json(own_status)["status"],
                             "verified_cleanup_pending")


if __name__ == "__main__":
    unittest.main()
