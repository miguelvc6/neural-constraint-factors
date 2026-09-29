"""The pressure-off export manifest must cover regular completed files only."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/transfer_grouped_pressure_off_results.py"
spec = importlib.util.spec_from_file_location("off_result_transfer_tested", SOURCE)
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


class ResultInventoryTest(unittest.TestCase):
    def test_hashes_nested_files_and_rejects_incomplete_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            run = repo / "seed43/joint_a1"
            run.mkdir(parents=True)
            checkpoint = run / "best.pt"
            checkpoint.write_bytes(b"checkpoint")
            files = transfer.inventory(repo, [run])
            self.assertEqual(set(files), {"seed43/joint_a1/best.pt"})
            self.assertEqual(files["seed43/joint_a1/best.pt"]["sha256"],
                             transfer.sha256(checkpoint))
            (run / "unfinished.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                transfer.inventory(repo, [run])


if __name__ == "__main__":
    unittest.main()
