"""The full-run gate rejects corrupt profile bytes and dead factor gradients."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_grouped_full_readiness import (  # noqa: E402
    CACHE, PILOT, completed_cache, completed_training, sha256,
)


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GroupedFullReadinessTest(unittest.TestCase):
    def test_cache_capacity_uses_verified_chunk_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_dir = root / CACHE / "train"
            split_dir.mkdir(parents=True)
            chunk = split_dir / "chunk-00000.pt"
            chunk.write_bytes(b"four-rows")
            write_json(chunk.with_suffix(".json"), {
                "sha256": sha256(chunk), "bytes": chunk.stat().st_size,
                "begin": 0, "end": 4})
            summary_path = split_dir / "summary.json"
            write_json(summary_path, {
                "status": "complete", "split": "train", "rows": 4,
                "chunks": [{"path": chunk.name, "sha256": sha256(chunk),
                            "rows": 4}]})
            profile = {"completed": {"train": {
                "summary_sha256": sha256(summary_path), "rows": 4}}}
            result = completed_cache(root, "train", profile)
            self.assertEqual(result["bytes_per_row"], len(b"four-rows") / 4)
            chunk.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "profile chunk differs"):
                completed_cache(root, "train", profile)

    def test_a1_factor_gradient_must_reach_executor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = {"completed": {}}
            for stage in ("head_a1", "joint_a1"):
                stage_root = root / PILOT / stage
                stage_root.mkdir(parents=True)
                checkpoint = stage_root / "best.pt"
                checkpoint.write_bytes(stage.encode())
                status_path = stage_root / "status.json"
                write_json(status_path, {
                    "status": "complete",
                    "best_checkpoint_sha256": sha256(checkpoint),
                    "elapsed_seconds": 10})
                pilot["completed"][stage] = {
                    "status_sha256": sha256(status_path)}
            joint = root / PILOT / "joint_a1"
            validation = {"classification": {"macro_family": {"nll": 0.15}}}
            write_json(joint / "baseline_validation.json", {
                "classification": {"macro_family": {"nll": 0.2}}})
            write_json(joint / "learning_curve.json", [
                {"validation": validation}, {"validation": validation}])
            gradients = joint / "first_graph_gradients.json"
            write_json(gradients, {"head": 1.0, "proposal_all": 2.0,
                                   "factor_executors": 0.0})
            with self.assertRaisesRegex(ValueError, "lost an expected gradient"):
                completed_training(root, pilot, "a1")
            write_json(gradients, {"head": 1.0, "proposal_all": 2.0,
                                   "factor_executors": 3.0})
            result = completed_training(root, pilot, "a1")
            self.assertAlmostEqual(result["best_vs_baseline_ratio"], 0.75)


if __name__ == "__main__":
    unittest.main()
