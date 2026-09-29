"""The H100 gate watcher distinguishes a missing recipe from a transfer error."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from queue_grouped_full_gate_import import (  # noqa: E402
    STAGING, a30_preflight, remote_recipe_present,
)


class GateImportQueueTest(unittest.TestCase):
    def test_preflight_requires_explicit_success_response(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("queue_grouped_full_gate_import.subprocess.run") as command:
                command.return_value.returncode = 0
                command.return_value.stdout = '{"status":"preflight_ok","a30_readiness":"waiting_for_pilot"}\n'
                self.assertEqual(a30_preflight(root)["a30_readiness"],
                                 "waiting_for_pilot")
                command.return_value.stdout = '{"status":"failed"}\n'
                with self.assertRaisesRegex(ValueError, "response differs"):
                    a30_preflight(root)
                command.return_value.returncode = 1
                command.return_value.stderr = "connection lost"
                with self.assertRaisesRegex(RuntimeError, "connection lost"):
                    a30_preflight(root)

    def test_optional_pull_clears_stale_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            repo = base / ".runtime/grouped-training-worktree"
            repo.mkdir(parents=True)
            for relative in (".runtime/tools/rsync", ".runtime/ssh/config"):
                path = base / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("tool")
            probe = repo / STAGING / "recipe_presence_probe.json"
            probe.parent.mkdir(parents=True)
            probe.write_text("stale")
            with patch("queue_grouped_full_gate_import.subprocess.run") as command:
                self.assertFalse(remote_recipe_present(repo))
                self.assertFalse(probe.exists())
                def received(*_args, **_kwargs):
                    probe.write_text("frozen")
                command.side_effect = received
                self.assertTrue(remote_recipe_present(repo))


if __name__ == "__main__":
    unittest.main()
