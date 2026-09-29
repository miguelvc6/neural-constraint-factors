"""Only the trainer's pinned role-count inference may alter a parent config."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_grouped_parent_config import effective_model_matches_plan


class GroupedParentConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        source = self.repo / "src/modules/data_encoders.py"
        source.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).resolve().parents[1] /
                     "src/modules/data_encoders.py", source)
        self.planned = {"constraint_representation": "eswc_passive",
                        "use_role_embeddings": True, "num_role_types": 4,
                        "num_factor_types": 29, "hidden_channels": 400}
        self.effective = {**self.planned, "num_role_types": 8,
                          "num_factor_types": 0}

    def test_accepts_pinned_role_expansion(self) -> None:
        self.assertTrue(effective_model_matches_plan(
            self.repo, self.planned, self.effective, "B0"))

    def test_rejects_other_role_or_model_change(self) -> None:
        self.assertFalse(effective_model_matches_plan(
            self.repo, self.planned, {**self.effective, "num_role_types": 9}, "B0"))
        self.assertFalse(effective_model_matches_plan(
            self.repo, self.planned, {**self.effective, "hidden_channels": 401}, "B0"))

    def test_rejects_changed_role_inference_source(self) -> None:
        (self.repo / "src/modules/data_encoders.py").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "role-inference source changed"):
            effective_model_matches_plan(self.repo, self.planned,
                                         self.effective, "B0")


if __name__ == "__main__":
    unittest.main()
