"""H100 accepts only the A30 pilot, audit and recipe bound to local code."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_grouped_full_gate import publish, verify_staged  # noqa: E402
from prepare_grouped_full_seed_plan import (  # noqa: E402
    SOURCE_COMMIT, SOURCES, STUDY, sha256,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GroupedFullGateImportTest(unittest.TestCase):
    def test_staged_gate_matches_receipts_and_h100_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            staging = root / "stage"
            staging.mkdir()
            parent = repo / STUDY / "plan.json"
            parent.parent.mkdir(parents=True)
            parent.write_text("frozen-parent")
            (staging / "parent_plan.json").write_bytes(parent.read_bytes())
            pilot = staging / "pilot_status.json"
            write_json(pilot, {"status": "complete", "profile_audit_sha256": "c" * 64})
            audit = staging / "readiness_audit.json"
            write_json(audit, {"status": "ready_for_recipe",
                               "pilot_status_sha256": sha256(pilot),
                               "parent_plan_sha256": sha256(parent),
                               "profile_audit_sha256": "c" * 64})
            sources = {}
            for name, relative in SOURCES.items():
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
                sources[name] = sha256(path)
            recipe = staging / "recipe.json"
            write_json(recipe, {
                "schema_version": 1,
                "stage": "grouped_full_equal_supervision_development",
                "source_commit": SOURCE_COMMIT,
                "parent_plan_sha256": sha256(parent),
                "confirmation_rows_used": 0,
                "source_sha256": sources,
                "pilot_status_sha256": sha256(pilot),
                "profile_audit_sha256": "c" * 64,
                "readiness_audit_sha256": sha256(audit),
                "cache_batch_size": 8, "validator_workers": 4,
                "head_epochs": 8, "head_patience": 3,
                "head_batch_rows": 16, "joint_epochs": 6,
                "consequence_only_epochs": 1,
                "joint_imitation_weight": 0.1,
                "min_free_gib": 40,
            })
            queue = {"status": "ready_for_recipe", "audit_sha256": sha256(audit)}
            with patch("import_grouped_full_gate.PARENT_PLAN_SHA256", sha256(parent)), patch(
                    "prepare_grouped_full_seed_plan.PARENT_PLAN_SHA256", sha256(parent)):
                result = verify_staged(repo, staging, queue)
                self.assertEqual(result["recipe_sha256"], sha256(recipe))
                (repo / list(SOURCES.values())[0]).write_text("changed")
                with self.assertRaisesRegex(ValueError, "H100 grouped full source differs"):
                    verify_staged(repo, staging, queue)

    def test_existing_published_file_cannot_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            destination = root / "destination"
            source.write_text("frozen")
            publish(source, destination)
            publish(source, destination)
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "already differs"):
                publish(source, destination)


if __name__ == "__main__":
    unittest.main()
