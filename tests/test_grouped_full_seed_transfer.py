"""Portable full-seed bundles exclude caches while preserving result integrity."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transfer_grouped_full_seed import (  # noqa: E402
    FULL, JOB_IDS, PARENT_PLAN_SHA256, PILOT, READINESS, SOURCE_COMMIT,
    regular_files, sha256, verify_imported_gate_receipts,
    verify_imported_runner_artifacts, verify_manifest,
)


class GroupedFullSeedTransferTest(unittest.TestCase):
    def test_imported_gate_receipts_match_a30(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            incoming = root / "incoming"
            incoming.mkdir()
            for relative, name in ((PILOT, "pilot_status.json"),
                                   (READINESS, "readiness_audit.json")):
                local = repo / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_text(name)
                (incoming / name).write_text(name)
            (incoming / "recipe.json").write_text(json.dumps({
                "pilot_status_sha256": sha256(repo / PILOT),
                "readiness_audit_sha256": sha256(repo / READINESS)}))
            (incoming / "plan.json").write_text(json.dumps({
                "source_files": {str(READINESS): sha256(repo / READINESS)}}))
            verify_imported_gate_receipts(repo, incoming)
            (incoming / "readiness_audit.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "gate receipts differ"):
                verify_imported_gate_receipts(repo, incoming)

    def test_bundle_omits_bulk_cache_and_rejects_mutated_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / "seed44"
            cache = seed / "cache_val/val"
            cache.mkdir(parents=True)
            (cache / "chunk-00000.pt").write_bytes(b"large-cache")
            result = seed / "joint_a1/best.pt"
            result.parent.mkdir()
            result.write_bytes(b"checkpoint")
            included = regular_files(seed, omit_cache=True)
            self.assertEqual(set(included), {"joint_a1/best.pt"})
            bundle = root / "bundle"
            target = bundle / "seed44/joint_a1/best.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(result.read_bytes())
            manifest = {
                "stage": "grouped_full_seed_h100_results_v1",
                "source_commit": SOURCE_COMMIT,
                "parent_plan_sha256": PARENT_PLAN_SHA256,
                "files": {"seed44/joint_a1/best.pt": {
                    "sha256": sha256(target), "bytes": target.stat().st_size}},
            }
            verify_manifest(bundle, manifest)
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact differs"):
                verify_manifest(bundle, manifest)

    def test_imported_runner_receipts_bind_cache_hashes_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            incoming = Path(directory)
            checkpoint = incoming / "seed44/joint_a1/best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            checkpoint_item = {"sha256": sha256(checkpoint),
                               "size": checkpoint.stat().st_size}
            prefix = FULL / "seed44"
            jobs = {name: {"artifacts": {
                str(prefix / "joint_a1/best.pt"): checkpoint_item}}
                for name in JOB_IDS}
            jobs["cache_train"]["artifacts"] = {
                str(prefix / "cache_train/train/summary.json"):
                    {"sha256": "a" * 64, "size": 10},
                str(prefix / "cache_train/manifest.json"):
                    {"sha256": "b" * 64, "size": 10}}
            jobs["cache_val"]["artifacts"] = {
                str(prefix / "cache_val/val/summary.json"):
                    {"sha256": "c" * 64, "size": 10},
                str(prefix / "cache_val/manifest.json"):
                    {"sha256": "d" * 64, "size": 10}}
            ledger = {"jobs": jobs}
            manifest = {"cache_receipts_not_transferred": {
                "train": {"summary_sha256": "a" * 64,
                          "root_manifest_sha256": "b" * 64},
                "val": {"summary_sha256": "c" * 64,
                        "root_manifest_sha256": "d" * 64}}}
            verify_imported_runner_artifacts(incoming, 44, ledger, manifest)
            manifest["cache_receipts_not_transferred"]["val"]["summary_sha256"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "cache receipt differs"):
                verify_imported_runner_artifacts(incoming, 44, ledger, manifest)
            manifest["cache_receipts_not_transferred"]["val"]["summary_sha256"] = "c" * 64
            checkpoint.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "runner artifact differs"):
                verify_imported_runner_artifacts(incoming, 44, ledger, manifest)


if __name__ == "__main__":
    unittest.main()
