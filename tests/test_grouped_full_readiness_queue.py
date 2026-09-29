"""The readiness handoff waits only while the actual pilot is alive."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from queue_grouped_full_readiness import PILOT, pilot_ready  # noqa: E402


class GroupedFullReadinessQueueTest(unittest.TestCase):
    def test_completion_needs_no_session_and_failure_is_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / PILOT
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"status": "complete"}))
            self.assertTrue(pilot_ready(root))
            path.write_text(json.dumps({"status": "failed", "error": "GPU"}))
            with self.assertRaisesRegex(RuntimeError, "pilot failed"):
                pilot_ready(root)

    def test_wait_requires_live_tmux_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / PILOT
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"status": "waiting_for_profile"}))
            with patch("queue_grouped_full_readiness.subprocess.run") as command:
                command.return_value.returncode = 0
                self.assertFalse(pilot_ready(root))
                command.return_value.returncode = 1
                with self.assertRaisesRegex(RuntimeError, "no live tmux"):
                    pilot_ready(root)


if __name__ == "__main__":
    unittest.main()
