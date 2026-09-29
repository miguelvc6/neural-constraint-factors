"""A30 must independently reject changed H100 parent artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_grouped_parent_collection as collection


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class GroupedParentCollectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.study = self.repo / collection.STUDY
        self.study.mkdir(parents=True)
        role_source = self.repo / "src/modules/data_encoders.py"
        role_source.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).resolve().parents[1] /
                     "src/modules/data_encoders.py", role_source)
        self.variant = "grouped_conflictwith_type_20260929_minocc100"
        identity = {"input_features": 12338}
        identity_path = self.repo / "data/interim" / self.variant / "identity_contract.json"
        write_json(identity_path, identity)
        self.run_dir = self.repo / "models/grouped_parent_a1_seed42"
        self.run_dir.mkdir(parents=True)
        initial = {
            "identity_contract": identity,
            "comparison_protocol": {"system": "A1", "seed": 42,
                                    "confirmation_rows_used": 0},
            "model_config": {"hidden_channels": 400, "num_factor_types": 29,
                             "constraint_representation": "factorized",
                             "use_role_embeddings": True, "num_role_types": 4},
            "training_config": {"seed": 42, "num_epochs": 30},
        }
        snapshot = self.study / "prepared_configs/a1_42.json"
        write_json(snapshot, initial)
        effective = json.loads(snapshot.read_text())
        effective["model_config"]["num_factor_types"] = 29
        effective["model_config"]["num_role_types"] = 8
        write_json(self.run_dir / "config.json", effective)
        (self.run_dir / "checkpoint.pth").write_bytes(b"best checkpoint")
        write_json(self.run_dir / "training_history.json", {"loss": [0.4]})
        artifacts = {
            name: {"sha256": collection.sha256(self.run_dir / name),
                   "size_bytes": (self.run_dir / name).stat().st_size}
            for name in ("checkpoint.pth", "config.json", "training_history.json")
        }
        write_json(self.run_dir / "training_complete.json", {
            "status": "complete", "schema_version": 1, "completed_epochs": 1,
            "artifacts": artifacts,
        })
        plan = {
            "stage": "fresh_grouped_historical_parent_training_roster",
            "variant": self.variant, "seeds": [42], "confirmation_rows_used": 0,
            "identity_contract_sha256": collection.sha256(identity_path),
            "runs": {"A1:42": {
                "config": "models/grouped_parent_a1_seed42/config.json",
                "sha256": collection.sha256(snapshot),
                "host_initial_assignment": "h100",
            }},
        }
        write_json(self.study / "plan.json", plan)
        write_json(self.study / "prepared_manifest.json", {
            "plan_sha256": collection.sha256(self.study / "plan.json"),
            "configs": {"A1:42": {
                "snapshot": str(snapshot.relative_to(self.repo)),
                "sha256": collection.sha256(snapshot),
            }},
        })
        log = self.study / "a1_seed42.log"
        exit_path = self.study / "a1_seed42.exit"
        log.write_text("training complete\n")
        exit_path.write_text("0\n")
        files = {
            path.name: {"sha256": collection.sha256(path), "bytes": path.stat().st_size}
            for path in self.run_dir.iterdir()
        }
        write_json(self.study / "a1_seed42_export_manifest.json", {
            "stage": "verified_grouped_a1_parent_h100_to_a30",
            "seed": 42, "run_directory": str(self.run_dir.relative_to(self.repo)),
            "plan_sha256": collection.sha256(self.study / "plan.json"),
            "destination_verified": False, "files": files,
            "total_model_bytes": sum(item["bytes"] for item in files.values()),
            "log_sha256": collection.sha256(log),
            "exit_sha256": collection.sha256(exit_path),
        })

    def test_accepts_verified_transfer_and_rechecks_receipt(self) -> None:
        args = argparse.Namespace(repository_root=str(self.repo), seeds="42")
        collection.run(args)
        collection.run(args)
        receipt = json.loads((self.study / "collection_a1_seed42.json").read_text())
        self.assertEqual(receipt["status"], "verified")
        self.assertEqual(receipt["checkpoint_sha256"],
                         collection.sha256(self.run_dir / "checkpoint.pth"))

    def test_rejects_corrupted_checkpoint(self) -> None:
        checkpoint = self.run_dir / "checkpoint.pth"
        checkpoint.write_bytes(b"x" * checkpoint.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            collection.run(argparse.Namespace(repository_root=str(self.repo), seeds="42"))

    def test_rejects_path_traversal(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsafe artifact"):
            collection.safe_relative("../checkpoint.pth")


if __name__ == "__main__":
    unittest.main()
