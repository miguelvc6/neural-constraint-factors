"""Grouped full collection checks host assignment, recipe and live waits."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_grouped_full_seeds import (  # noqa: E402
    FULL, STUDY, check_local_recipe_match, check_recipe_match,
    imported_seed_ready, local_seed_ready, seed_comparison,
)
from prepare_grouped_full_seed_plan import sha256  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GroupedFullCollectionTest(unittest.TestCase):
    def test_seed_paths_and_recipe_binding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            recipe = repo / FULL / "recipe_v1.json"
            recipe.parent.mkdir(parents=True)
            recipe.write_text("recipe")
            incoming = repo / FULL / "incoming_h100_seed43_v1"
            incoming.mkdir(parents=True)
            (incoming / "recipe.json").write_text("recipe")
            write_json(repo / FULL / "plans/a30_seed42.json", {
                "source_files": {str(recipe.relative_to(repo)): sha256(recipe)}})
            check_local_recipe_match(repo, 42, recipe)
            check_recipe_match(repo, 43, sha256(recipe))
            self.assertEqual(seed_comparison(repo, 42, {42}).parent.name, "replay_all")
            self.assertIn("incoming_h100_seed43_v1", str(seed_comparison(repo, 43, {42})))
            (incoming / "recipe.json").write_text("other")
            with self.assertRaisesRegex(ValueError, "another full recipe"):
                check_recipe_match(repo, 43, sha256(recipe))
            write_json(repo / FULL / "plans/a30_seed42.json", {"source_files": {}})
            with self.assertRaisesRegex(ValueError, "another full recipe"):
                check_local_recipe_match(repo, 42, recipe)

    def test_waits_require_a30_queue_or_parent_collector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            with patch("collect_grouped_full_seeds.has_session", return_value=True):
                self.assertFalse(local_seed_ready(repo, 42, "grouped-full-a30"))
            with patch("collect_grouped_full_seeds.has_session", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "no live queue"):
                    local_seed_ready(repo, 42, "grouped-full-a30")
            incoming = repo / FULL / "incoming_h100_seed43_v1/manifest.json"
            incoming.parent.mkdir(parents=True)
            incoming.write_text("{}")
            write_json(repo / STUDY / "a1_collection_status.json",
                       {"status": "waiting_for_a1"})
            with patch("collect_grouped_full_seeds.has_session", return_value=True):
                self.assertFalse(imported_seed_ready(repo, 43))
            with patch("collect_grouped_full_seeds.has_session", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "lacks the verified A1"):
                    imported_seed_ready(repo, 43)
            write_json(repo / STUDY / "collection_a1_seed43.json",
                       {"status": "verified"})
            self.assertTrue(imported_seed_ready(repo, 43))


if __name__ == "__main__":
    unittest.main()
