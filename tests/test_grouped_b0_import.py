"""H100 B0 imports must match A30 completion and the frozen grouped plan."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import import_grouped_b0_parents as importer


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class GroupedB0ImportTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        self.study = self.repo / importer.STUDY
        self.study.mkdir(parents=True)
        self.variant = "grouped_conflictwith_type_20260929_minocc100"
        identity = {"input_features": 12338}
        identity_path = self.repo / "data/interim" / self.variant / "identity_contract.json"
        write_json(identity_path, identity)
        self.run = self.repo / "models/grouped_parent_b0_seed42"
        self.run.mkdir(parents=True)
        initial = {
            "identity_contract": identity,
            "comparison_protocol": {"system": "B0", "seed": 42,
                                    "confirmation_rows_used": 0},
            "model_config": {"hidden_channels": 400, "num_factor_types": 2},
            "training_config": {"seed": 42, "num_epochs": 30},
        }
        snapshot = self.study / "prepared_configs/b0_42.json"
        write_json(snapshot, initial)
        effective = json.loads(snapshot.read_text())
        effective["model_config"]["num_factor_types"] = 0
        write_json(self.run / "config.json", effective)
        (self.run / "checkpoint.pth").write_bytes(b"best model")
        write_json(self.run / "training_history.json", {"train_loss": [0.4]})
        artifacts = {
            name: {"sha256": importer.sha256(self.run / name),
                   "size_bytes": (self.run / name).stat().st_size}
            for name in ("checkpoint.pth", "config.json", "training_history.json")
        }
        write_json(self.run / "training_complete.json", {
            "status": "complete", "schema_version": 1,
            "completed_epochs": 1, "best_epoch": 1,
            "artifacts": artifacts,
        })
        self.plan = {
            "variant": self.variant,
            "identity_contract_sha256": importer.sha256(identity_path),
            "runs": {"B0:42": {
                "config": "models/grouped_parent_b0_seed42/config.json",
                "sha256": importer.sha256(snapshot),
                "host_initial_assignment": "a30",
            }},
        }
        write_json(self.study / "plan.json", self.plan)
        write_json(self.study / "prepared_manifest.json", {
            "plan_sha256": importer.sha256(self.study / "plan.json"),
            "configs": {"B0:42": {"snapshot": str(snapshot.relative_to(self.repo)),
                                   "sha256": importer.sha256(snapshot)}},
        })
        (self.study / "b0_seed42.log").write_text("completed\n")
        (self.study / "b0_seed42.exit").write_text("0\n")
        self.queue_receipt = {
            "checkpoint_sha256": artifacts["checkpoint.pth"]["sha256"],
            "completed_epochs": 1, "best_epoch": 1,
        }

    def test_accepts_completed_parent(self) -> None:
        result = importer.verify_import(self.repo, self.study, self.plan,
                                        self.queue_receipt, 42)
        self.assertEqual(result["checkpoint_sha256"],
                         importer.sha256(self.run / "checkpoint.pth"))
        self.assertEqual(result["completed_epochs"], 1)

    def test_rejects_same_size_corruption(self) -> None:
        checkpoint = self.run / "checkpoint.pth"
        checkpoint.write_bytes(b"x" * checkpoint.stat().st_size)
        with self.assertRaisesRegex(ValueError, "imported artifact differs"):
            importer.verify_import(self.repo, self.study, self.plan,
                                   self.queue_receipt, 42)

    def test_rejects_other_queue_checkpoint(self) -> None:
        self.queue_receipt["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "queue/completion receipts differ"):
            importer.verify_import(self.repo, self.study, self.plan,
                                   self.queue_receipt, 42)


if __name__ == "__main__":
    unittest.main()
