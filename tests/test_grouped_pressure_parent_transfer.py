"""Verify the direct H100-to-A30 pressure-off parent transfer contract."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/transfer_grouped_pressure_off_parent.py"
spec = importlib.util.spec_from_file_location("grouped_pressure_transfer_tested", SOURCE)
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


class ParentTransferTest(unittest.TestCase):
    def test_verified_inventory_rejects_checkpoint_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "models/pressure_off_seed42"
            run.mkdir(parents=True)
            model = {"pressure_enabled": False, "num_role_types": 8}
            config = {"model_config": model}
            (run / "config.json").write_text(json.dumps(config))
            (run / "checkpoint.pth").write_bytes(b"checkpoint")
            (run / "training_history.json").write_text("[]")
            artifacts = {name: {"sha256": transfer.sha256(run / name),
                                "size_bytes": (run / name).stat().st_size}
                         for name in transfer.FILES[:3]}
            (run / "training_complete.json").write_text(json.dumps({
                "status": "complete", "artifacts": artifacts}))
            plan = {"runs": {"42": {
                "config": "models/pressure_off_seed42/config.json",
                "trainer_effective_off_model_config_sha256": transfer.digest_json(model)}}}
            for relative in (transfer.PLAN, transfer.AUDIT, transfer.QUEUE,
                             transfer.RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.log",
                             transfer.RUNTIME / "grouped_pressure_off_parent_plan_v2/seed42.exit"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("receipt")
            queue = {"status": "complete", "plan_sha256": transfer.PLAN_SHA256,
                     "completed_seeds": {"42": {"completion_sha256":
                         transfer.sha256(run / "training_complete.json")}}}
            paths = transfer.parent_files(root, plan, queue)
            self.assertEqual(len(paths), len(transfer.FILES) + 5)
            (run / "checkpoint.pth").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact differs"):
                transfer.parent_files(root, plan, queue)


if __name__ == "__main__":
    unittest.main()
