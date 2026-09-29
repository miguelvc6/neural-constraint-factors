"""Require actual trainer-resolved A1 configs before pressure-off GPU work."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import queue_grouped_pressure_off_parents as queue  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    queue.write_json(path, value)


class PressureOffQueueTests(unittest.TestCase):
    def fixture(self, repo: Path) -> dict:
        plan = {"runs": {}}
        parent = {"confirmation_rows_used": 0, "runs": {}}
        audit = {"status": "verified", "source_commit": queue.SOURCE_COMMIT,
                 "seeds": {}}
        for seed in queue.SEEDS:
            prepared_on = {
                "model_config": {"num_role_types": 4, "pressure_enabled": True},
                "training_config": {"seed": seed},
                "identity_contract": {"kind": "grouped"},
                "comparison_protocol": {"seed": seed, "confirmation_rows_used": 0},
            }
            actual_on = {**prepared_on,
                         "model_config": {"num_role_types": 8,
                                          "pressure_enabled": True}}
            off = {**prepared_on,
                   "model_config": {"num_role_types": 4,
                                    "pressure_enabled": False}}
            on_prepared_path = Path(f"prepared/on_seed{seed}.json")
            on_actual_path = Path(f"models/on_seed{seed}/config.json")
            off_path = Path(f"models/off_seed{seed}/config.json")
            write_json(repo / on_prepared_path, prepared_on)
            write_json(repo / on_actual_path, actual_on)
            write_json(repo / off_path, off)
            checkpoint = repo / on_actual_path.parent / "checkpoint.pth"
            checkpoint.write_bytes(f"seed={seed}".encode())
            write_json(repo / on_actual_path.parent / "training_complete.json", {
                "status": "complete", "artifacts": {
                    "config.json": {"sha256": queue.sha256(repo / on_actual_path)},
                    "checkpoint.pth": {"sha256": queue.sha256(checkpoint)}}})
            parent["runs"][f"A1:{seed}"] = {"config": str(on_actual_path)}
            state_hash = f"state-{seed}"
            audit["seeds"][str(seed)] = {"initial_state_sha256": state_hash}
            plan["runs"][str(seed)] = {
                "config": str(off_path), "paired_on_config": str(on_prepared_path),
                "trainer_effective_on_model_config_sha256":
                    queue.digest_json(actual_on["model_config"]),
                "trainer_effective_off_model_config_sha256":
                    queue.digest_json({"num_role_types": 8,
                                       "pressure_enabled": False}),
                "trainer_effective_initial_state_sha256": state_hash,
            }
        write_json(repo / queue.PARENT_PLAN, parent)
        write_json(repo / queue.AUDIT, audit)
        return plan

    def test_actual_eight_role_parents_pass(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = self.fixture(repo)
            queue.check_actual_on_models(repo, plan)

    def test_seed_43_without_role_expansion_fails(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = self.fixture(repo)
            path = repo / "models/on_seed43/config.json"
            actual = queue.read_json(path)
            actual["model_config"]["num_role_types"] = 4
            write_json(path, actual)
            receipt = repo / "models/on_seed43/training_complete.json"
            value = queue.read_json(receipt)
            value["artifacts"]["config.json"]["sha256"] = queue.sha256(path)
            write_json(receipt, value)
            with self.assertRaisesRegex(ValueError, "Actual seed 43"):
                queue.check_actual_on_models(repo, plan)


if __name__ == "__main__":
    unittest.main()
