"""Recovery collection preserves provenance and rejects altered scientific plans."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


records = load("recovery_record_transfer_test", REPO / "scripts/transfer_grouped_pressure_recovery_records.py")
transfer = load("recovery_record_frozen_transfer_test", REPO / "scripts/transfer_grouped_pressure_off_results.py")


class RecoveryRecordTransferTest(unittest.TestCase):
    def fixture(self, payload):
        for name in records.source_roots():
            if name.name == "comparison_recovery_v2":
                (payload / name).mkdir(parents=True)
            else:
                path = payload / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("log\n")
        shutil.copyfile(REPO / "scripts/recover_grouped_pressure_comparison.py", payload / records.RECOVERY_SOURCE)
        shutil.copyfile(REPO / "scripts/compare_grouped_pressure_control.py", payload / records.COMPARISON_SOURCE)
        archive_root = payload / records.OFF / "comparison_recovery_v2"
        transfer.write_json(archive_root / "failed_queue_status.json", {"host": "h100", "status": "failed"})
        completed = {}
        for seed in records.SEEDS:
            archive = archive_root / f"seed{seed}"
            original = {"jobs": [{"id": "head_a1", "argv": ["python", "train.py", "--seed", str(seed)]},
                                  {"id": "compare", "argv": ["python", str(records.RUNTIME / "compare_grouped_pressure_control_v1.py"), "--draws", "2000"]}],
                        "source_files": {"train.py": "fixed"}}
            transfer.write_json(archive / "original_plan.json", original)
            receipt = {"seed": seed, "scientific_training_and_replay_jobs_changed": False,
                       "original_plan_sha256": transfer.sha256(archive / "original_plan.json"),
                       "comparison_source_sha256": records.COMPARISON_SHA256,
                       "controller_source_sha256": records.RECOVERY_SHA256,
                       "original_ledger_sha256": None}
            if seed == 43:
                transfer.write_json(archive / "failed_ledger.json", {"status": "failed"})
                (archive / "failed_comparison.log").write_text("Pressure parents differ beyond the residual pathway\n")
                receipt["original_ledger_sha256"] = transfer.sha256(archive / "failed_ledger.json")
            transfer.write_json(archive / "manifest.json", receipt)
            revised = json.loads(json.dumps(original))
            revised["jobs"][-1]["argv"][1] = str(records.COMPARISON_SOURCE)
            revised["source_files"][str(records.COMPARISON_SOURCE)] = records.COMPARISON_SHA256
            plan_path = payload / records.OFF / "plans" / f"h100_seed{seed}.json"
            ledger_path = payload / records.OFF / "runner" / f"h100-seed{seed}.json"
            transfer.write_json(plan_path, revised)
            transfer.write_json(ledger_path, {"status": "complete"})
            completed[str(seed)] = {"plan_sha256": transfer.sha256(plan_path),
                                    "ledger_sha256": transfer.sha256(ledger_path)}
        transfer.write_json(payload / records.OFF / "queue_h100_status_v1.json",
                            {"host": "h100", "status": "complete", "completed_seeds": completed})
        return transfer.inventory(payload, [payload])

    def test_complete_archives_validate_without_writing_live_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary) / "payload"
            files = self.fixture(payload)
            records.validate_payload(payload, files, transfer)
            self.assertEqual(files, transfer.inventory(payload, [payload]))

    def test_corrupted_log_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary) / "payload"
            files = self.fixture(payload)
            (payload / records.OFF / "queue_h100_seed43_recovery_v2.log").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                records.validate_payload(payload, files, transfer)

    def test_extra_payload_outside_declared_roots_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary) / "payload"
            self.fixture(payload)
            (payload / "unexpected.txt").write_text("extra\n")
            files = transfer.inventory(payload, [payload])
            with self.assertRaisesRegex(ValueError, "inventory"):
                records.validate_payload(payload, files, transfer)

    def test_scientific_change_is_rejected_even_with_consistent_new_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary) / "payload"
            self.fixture(payload)
            plan_path = payload / records.OFF / "plans/h100_seed43.json"
            plan = transfer.read_json(plan_path)
            plan["jobs"][0]["argv"].extend(["--epochs", "100"])
            transfer.write_json(plan_path, plan)
            queue_path = payload / records.OFF / "queue_h100_status_v1.json"
            queue = transfer.read_json(queue_path)
            queue["completed_seeds"]["43"]["plan_sha256"] = transfer.sha256(plan_path)
            transfer.write_json(queue_path, queue)
            files = transfer.inventory(payload, [payload])
            with self.assertRaisesRegex(ValueError, "scientific jobs"):
                records.validate_payload(payload, files, transfer)


if __name__ == "__main__":
    unittest.main()
