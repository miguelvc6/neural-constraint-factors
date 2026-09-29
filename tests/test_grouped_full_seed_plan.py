"""The full grouped plan must preserve the paired development protocol."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_grouped_full_seed_plan import (  # noqa: E402
    READINESS, SOURCES, PARENT_PLAN_SHA256, SOURCE_COMMIT, build_jobs, check_gate,
    check_recipe,
)


def recipe() -> dict:
    return {
        "schema_version": 1,
        "stage": "grouped_full_equal_supervision_development",
        "source_commit": SOURCE_COMMIT,
        "parent_plan_sha256": PARENT_PLAN_SHA256,
        "confirmation_rows_used": 0,
        "source_sha256": {name: "a" * 64 for name in SOURCES},
        "pilot_status_sha256": "b" * 64,
        "profile_audit_sha256": "c" * 64,
        "readiness_audit_sha256": "d" * 64,
        "cache_batch_size": 8,
        "validator_workers": 4,
        "head_epochs": 8,
        "head_patience": 3,
        "head_batch_rows": 16,
        "joint_epochs": 6,
        "consequence_only_epochs": 1,
        "joint_imitation_weight": 0.1,
        "min_free_gib": 40,
    }


class GroupedFullSeedPlanTest(unittest.TestCase):
    def test_confirmation_scope_and_pilot_gate_are_mandatory(self) -> None:
        value = recipe()
        check_recipe(value)
        value["confirmation_rows_used"] = 1
        with self.assertRaisesRegex(ValueError, "contract"):
            check_recipe(value)
        value["confirmation_rows_used"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = (Path(directory) / ".runtime/factor-consequence-20260928"
                    / "grouped_profile_pilot_seed42_v1/status.json")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"status": "waiting_for_profile"}))
            from prepare_grouped_full_seed_plan import sha256
            value["pilot_status_sha256"] = sha256(path)
            with self.assertRaisesRegex(ValueError, "not complete"):
                check_gate(Path(directory), value)

    def test_recipe_requires_matching_completed_readiness_audit(self) -> None:
        value = recipe()
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            pilot_path = repo / ".runtime/factor-consequence-20260928/grouped_profile_pilot_seed42_v1/status.json"
            pilot_path.parent.mkdir(parents=True)
            pilot_path.write_text(json.dumps({
                "status": "complete", "profile_audit_sha256": value["profile_audit_sha256"],
                "completed": {name: {} for name in (
                    "head_a1", "head_b0", "joint_a1", "joint_b0", "replay_all", "compare")},
            }))
            from prepare_grouped_full_seed_plan import sha256
            value["pilot_status_sha256"] = sha256(pilot_path)
            readiness_path = repo / READINESS
            readiness_path.write_text(json.dumps({
                "status": "needs_training_stability_review",
                "parent_plan_sha256": PARENT_PLAN_SHA256,
                "pilot_status_sha256": value["pilot_status_sha256"],
                "profile_audit_sha256": value["profile_audit_sha256"],
                "stability_flags": {"a1": False, "b0": True},
                "storage_projection": {"one_seed_fits_estimate": True},
            }))
            value["readiness_audit_sha256"] = sha256(readiness_path)
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                check_gate(repo, value)
            readiness = json.loads(readiness_path.read_text())
            readiness["status"] = "ready_for_recipe"
            readiness["stability_flags"]["a1"] = True
            readiness_path.write_text(json.dumps(readiness))
            with self.assertRaisesRegex(ValueError, "differs"):
                check_gate(repo, value)
            value["readiness_audit_sha256"] = sha256(readiness_path)
            check_gate(repo, value)

    def test_paired_full_selection_and_equal_supervision_commands(self) -> None:
        value = recipe()
        jobs = build_jobs(Path("/tmp/grouped-plan-fixture"), 43,
                          {"a1": Path("models/a1"), "b0": Path("models/b0")},
                          value)
        self.assertEqual([job["id"] for job in jobs], [
            "cache_train", "cache_val", "head_a1", "head_b0",
            "joint_a1", "joint_b0", "replay_all", "compare",
        ])
        cache_train, cache_val = jobs[:2]
        self.assertEqual(cache_train["argv"][cache_train["argv"].index("--per-family") + 1], "1000")
        self.assertEqual(cache_val["argv"][cache_val["argv"].index("--per-family") + 1], "1000000")
        self.assertEqual(cache_val["argv"][cache_val["argv"].index("--seed") + 1], "91427")
        for job in jobs[4:6]:
            argv = job["argv"]
            for key, expected in (("--train-per-family", "1000"),
                                  ("--val-per-family", "128"),
                                  ("--seed", "91428"),
                                  ("--imitation-weight", "0.1")):
                self.assertEqual(argv[argv.index(key) + 1], expected)
            self.assertIn("--allow-capped-val", argv)
            self.assertEqual(argv[argv.index("--mask-std-at-or-below") + 1], "0.0001")
        self.assertEqual(jobs[6]["argv"][-4:], ["--validation-scope", "all", "--device", "cuda"])
        self.assertEqual(jobs[7]["argv"][-4:], ["--draws", "2000", "--seed", "91427"])
        self.assertEqual(
            jobs[4]["argv"][jobs[4]["argv"].index("--seed") + 1],
            jobs[5]["argv"][jobs[5]["argv"].index("--seed") + 1],
        )


if __name__ == "__main__":
    unittest.main()
