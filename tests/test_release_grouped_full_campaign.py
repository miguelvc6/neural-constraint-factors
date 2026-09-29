"""Guard the automatic grouped campaign release before expensive GPU jobs."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import release_grouped_full_campaign as release  # noqa: E402


class GroupedFullReleaseTests(unittest.TestCase):
    def test_a30_waits_only_while_readiness_watcher_is_live(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            release.write_json(repo / release.READINESS_QUEUE,
                               {"status": "waiting_for_pilot"})
            with patch.object(release, "has_session", return_value=True):
                self.assertEqual(release.gate_state(repo, "a30"),
                                 (False, "waiting_for_pilot"))
            with patch.object(release, "has_session", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "no longer live"):
                    release.gate_state(repo, "a30")

    def test_a30_requires_checksum_bound_pilot_and_one_seed_capacity(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            audit = repo / release.READINESS
            release.write_json(audit, {"status": "ready_for_recipe",
                                       "storage_projection": {
                                           "one_seed_fits_estimate": True}})
            release.write_json(repo / release.READINESS_QUEUE,
                               {"status": "ready_for_recipe",
                                "audit_sha256": release.sha256(audit)})
            self.assertEqual(release.gate_state(repo, "a30"),
                             (True, "ready_for_recipe"))
            release.write_json(audit, {"status": "ready_for_recipe",
                                       "storage_projection": {
                                           "one_seed_fits_estimate": False}})
            with self.assertRaisesRegex(ValueError, "capacity differs"):
                release.gate_state(repo, "a30")

    def test_h100_requires_verified_import_of_exact_recipe(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            release.write_json(repo / release.RECIPE, {"recipe": "frozen"})
            release.write_json(repo / release.GATE_IMPORT_QUEUE,
                               {"status": "complete"})
            receipt = repo / release.GATE_IMPORT
            release.write_json(receipt, {"status": "verified",
                                         "recipe_sha256":
                                             release.sha256(repo / release.RECIPE)})
            self.assertEqual(release.gate_state(repo, "h100"), (True, "complete"))
            release.write_json(receipt, {"status": "verified",
                                         "recipe_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                release.gate_state(repo, "h100")

    def test_recipe_freezer_gets_fixed_schedule_and_measured_note(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            audit = repo / release.READINESS
            release.write_json(audit, {"storage_projection": {
                "projected_one_seed_cache_gib": 3.5, "free_gib": 100.0}})
            commands = []

            def fake_run(root, argv, log):
                commands.append((root, argv, log))
                release.write_json(repo / release.RECIPE, {
                    "source_commit": release.SOURCE_COMMIT,
                    "readiness_audit_sha256": release.sha256(audit),
                    **release.SCHEDULE})

            with patch.object(release, "run_command", side_effect=fake_run):
                self.assertEqual(release.freeze_recipe(repo), repo / release.RECIPE)
            argv = commands[0][1]
            for key, value in release.SCHEDULE.items():
                option = "--" + key.replace("_", "-")
                self.assertEqual(argv[argv.index(option) + 1], str(value))
            note = argv[argv.index("--resource-decision-note") + 1]
            self.assertIn("3.500", note)
            self.assertIn("100.000", note)


if __name__ == "__main__":
    unittest.main()
