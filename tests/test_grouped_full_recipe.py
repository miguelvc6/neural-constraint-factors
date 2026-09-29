"""A full recipe is anchored to the completed engineering evidence."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from freeze_grouped_full_recipe import build_recipe  # noqa: E402
from prepare_grouped_full_seed_plan import (  # noqa: E402
    PILOT, READINESS, SOURCE_COMMIT, SOURCES, STUDY,
    check_gate, sha256,
)


SETTINGS = {
    "cache_batch_size": 8, "validator_workers": 4,
    "head_epochs": 8, "head_patience": 3, "head_batch_rows": 16,
    "joint_epochs": 6, "consequence_only_epochs": 1,
    "min_free_gib": 40,
}


class GroupedFullRecipeTest(unittest.TestCase):
    def test_freeze_requires_complete_matching_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            plan = repo / STUDY / "plan.json"
            plan.parent.mkdir(parents=True)
            plan.write_text("frozen-plan\n")
            pilot_path = repo / PILOT
            pilot_path.parent.mkdir(parents=True)
            profile_hash = "a" * 64
            pilot_path.write_text(json.dumps({
                "status": "complete", "profile_audit_sha256": profile_hash,
                "completed": {name: {} for name in (
                    "head_a1", "head_b0", "joint_a1", "joint_b0", "replay_all", "compare")},
            }))
            audit_path = repo / READINESS
            audit_path.write_text(json.dumps({
                "status": "ready_for_recipe",
                "parent_plan_sha256": sha256(plan),
                "pilot_status_sha256": sha256(pilot_path),
                "profile_audit_sha256": profile_hash,
                "stability_flags": {"a1": True, "b0": True},
                "storage_projection": {
                    "one_seed_fits_estimate": True,
                    "projected_one_seed_cache_gib": 2.5},
            }))
            for relative in SOURCES.values():
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(relative))
            with patch("freeze_grouped_full_recipe.subprocess.check_output",
                       return_value=SOURCE_COMMIT), patch(
                       "freeze_grouped_full_recipe.PARENT_PLAN_SHA256", sha256(plan)), patch(
                       "prepare_grouped_full_seed_plan.PARENT_PLAN_SHA256", sha256(plan)):
                recipe = build_recipe(repo, SETTINGS, "Pilot throughput and disk reserve")
                self.assertEqual(recipe["readiness_audit_sha256"], sha256(audit_path))
                self.assertEqual(recipe["measured_profile_cache_gib_per_full_seed"], 2.5)
                check_gate(repo, recipe)
                changed = json.loads(audit_path.read_text())
                changed["storage_projection"]["one_seed_fits_estimate"] = False
                audit_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "differs"):
                    check_gate(repo, recipe)


if __name__ == "__main__":
    unittest.main()
