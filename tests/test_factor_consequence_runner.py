"""Receipt and failure-boundary tests for the detached pilot runner."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_factor_consequence_pilot.py"
SPEC = importlib.util.spec_from_file_location("factor_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class PilotRunnerTests(unittest.TestCase):
    def test_bundle_detects_mutation_and_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").write_text("original")
            runner.make_bundle(root, "bundle.json", ["data"], {"test": True})
            runner.verify_bundle(root, "bundle.json")
            (root / "data").write_text("changed")
            with self.assertRaises(ValueError):
                runner.verify_bundle(root, "bundle.json")
            with self.assertRaises(ValueError):
                runner.safe_path(root, "../outside")

    def prepare(self, root, jobs):
        (root / "source.py").write_text("frozen source\n")
        plan = {"campaign_id": "test", "host": "test", "runtime_dir": "state",
                "source_files": {"source.py": runner.sha256(root / "source.py")},
                "jobs": jobs}
        (root / "plan.json").write_text(json.dumps(plan))

    def test_complete_bundle_rejects_extra_files_and_wrong_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").write_text("original")
            provenance = {"campaign_id": "test", "source_files": {"code": "abc"}}
            runner.make_bundle(root, "bundle.json", None, provenance)
            runner.verify_bundle(root, "bundle.json", expected_source_files={"code": "abc"}, campaign_id="test")
            with self.assertRaises(ValueError):
                runner.verify_bundle(root, "bundle.json", expected_source_files={"code": "different"})
            (root / "extra").write_text("unexpected")
            with self.assertRaises(ValueError):
                runner.verify_bundle(root, "bundle.json")

    def test_complete_bundle_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").write_text("original")
            (root / "link").symlink_to(root / "data")
            with self.assertRaises(ValueError):
                runner.make_bundle(root, "bundle.json", None, {})

    def launch(self, root):
        # A new subprocess releases flock exactly as it will on a remote host.
        return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                               "--plan", str(root / "plan.json")], capture_output=True, text=True)

    def test_failure_stops_following_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.prepare(root, [
                {"id": "fail", "kind": "command", "argv": [sys.executable, "-c", "raise SystemExit(7)"]},
                {"id": "never", "kind": "command", "argv": [sys.executable, "-c",
                 "from pathlib import Path; Path('unexpected').write_text('bad')"]}])
            result = self.launch(root)
            self.assertEqual(result.returncode, 1, result.stderr)
            state = json.loads((root / "state/test.json").read_text())
            self.assertEqual(state["status"], "failed")
            self.assertNotIn("never", state["jobs"])
            self.assertFalse((root / "unexpected").exists())

    def test_verified_resume_skips_and_tampered_artifact_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.prepare(root, [{"id": "once", "kind": "command",
                "argv": [sys.executable, "-c", "from pathlib import Path; p=Path('artifact'); "
                         "p.write_text(p.read_text()+'X' if p.exists() else 'X')"],
                "expected_artifacts": ["artifact"]}])
            first = self.launch(root)
            self.assertEqual(first.returncode, 0, first.stderr)
            second = self.launch(root)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual((root / "artifact").read_text(), "X")
            (root / "artifact").write_text("tampered")
            third = self.launch(root)
            self.assertEqual(third.returncode, 1)
            self.assertIn("Artifact hash mismatch", third.stderr)
            self.assertEqual((root / "artifact").read_text(), "tampered")

    def test_source_changed_by_command_blocks_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.prepare(root, [{"id": "mutation", "kind": "command",
                "argv": [sys.executable, "-c", "from pathlib import Path; Path('source.py').write_text('changed')"]}])
            result = self.launch(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Source hash changed", result.stderr)
            state = json.loads((root / "state/test.json").read_text())
            self.assertEqual(state["jobs"]["mutation"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
