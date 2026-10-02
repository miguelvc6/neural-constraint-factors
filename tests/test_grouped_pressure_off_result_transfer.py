"""The pressure-off export manifest must cover regular completed files only."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace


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

    def test_new_recovery_seed_uses_real_coordinator_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            transfer.write_json(repo / transfer.PARENTS / "plan.json", {"runs": {
                str(seed): {"config": f"models/seed{seed}/config.json"}
                for seed in transfer.SEEDS}})
            for seed in transfer.SEEDS:
                transfer.write_json(repo / transfer.OFF / "comparison_recovery_v2" /
                    f"seed{seed}/manifest.json", {"seed": seed,
                    "scientific_training_and_replay_jobs_changed": False,
                    "original_ledger_sha256": "failed" if seed == 43 else None})
            original = repo / transfer.OFF / "queue_h100_seed43.log"
            original.write_text("original failed coordinator\n")
            roots = transfer.source_roots(repo)
            self.assertIn(original, roots)
            self.assertNotIn(repo / transfer.OFF / "queue_h100_seed44.log", roots)
            for seed in transfer.SEEDS:
                self.assertIn(repo / transfer.OFF / f"queue_h100_seed{seed}_recovery_v2.log", roots)
                self.assertIn(repo / transfer.OFF / "comparison_recovery_v2" / f"seed{seed}", roots)
            original.unlink()
            with self.assertRaisesRegex(ValueError, "Missing original coordinator"):
                transfer.source_roots(repo)

    def test_resumes_only_untouched_waiter_and_archives_previous_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            path = repo / transfer.TRANSFER / "import_status.json"
            previous = {"status": "waiting_for_manifest", "source_sha256": transfer.ORIGINAL_TRANSFER_SHA256}
            transfer.write_json(path, previous)
            transfer.begin_waiter(repo, Namespace(resume_waiter=True), "a30", path,
                                  {"status": "waiting_for_manifest", "source_sha256": "new"})
            archive = repo / transfer.TRANSFER / "waiting_transfer_recovery_v2/a30_status_v1.json"
            self.assertEqual(transfer.read_json(archive), previous)
            self.assertEqual(transfer.read_json(path)["superseded_waiter_status_sha256"], transfer.sha256(archive))
            with self.assertRaises(FileExistsError):
                transfer.begin_waiter(repo, Namespace(resume_waiter=True), "a30", path, {})

    def test_completed_or_failed_transfer_cannot_be_replaced(self):
        for status in ("verified", "sent_unverified", "failed"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temporary:
                repo = Path(temporary)
                path = repo / transfer.TRANSFER / "import_status.json"
                transfer.write_json(path, {"status": status, "source_sha256": transfer.ORIGINAL_TRANSFER_SHA256})
                with self.assertRaises(FileExistsError):
                    transfer.begin_waiter(repo, Namespace(resume_waiter=True), "a30", path, {})


if __name__ == "__main__":
    unittest.main()
