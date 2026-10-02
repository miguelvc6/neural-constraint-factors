"""Matched-pressure comparison must reject non-pressure treatment changes."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/compare_grouped_pressure_control.py"
spec = importlib.util.spec_from_file_location("grouped_pressure_comparison_tested", SOURCE)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class PressurePairContractTest(unittest.TestCase):
    def test_matching_arms_and_changed_width(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            on_parent = root / "on_parent"
            off_parent = root / "off_parent"
            on_run = root / "on_run"
            off_run = root / "off_run"
            for path in (on_parent, off_parent, on_run, off_run):
                path.mkdir()
            base = {"model_config": {"pressure_enabled": True, "hidden_width": 400},
                    "training_config": {"seed": 43},
                    "comparison_protocol": {"confirmation_rows_used": 0}}
            (on_parent / "config.json").write_text(json.dumps(base))
            off_config = json.loads(json.dumps(base))
            off_config["model_config"]["pressure_enabled"] = False
            (off_parent / "config.json").write_text(json.dumps(off_config))
            selections = {"rows": 10, "source_keys_sha256": "same"}
            arguments = {"model": "a1", "seed": 91428, "epochs": 8,
                         "pressure_mode": "on", "train_cache_directory": "/on"}
            (on_run / "config.json").write_text(json.dumps({"args": arguments,
                "train_selection": selections, "val_selection": selections}))
            off_arguments = {**arguments, "pressure_mode": "off",
                             "train_cache_directory": "/off"}
            (off_run / "config.json").write_text(json.dumps({"args": off_arguments,
                "parent_pressure_enabled": False,
                "train_selection": selections, "val_selection": selections}))
            receipt = {"parquet_sha256": "roles", "role_counts": {"selection_event": 4}}
            on = {"source_commit": "frozen", "validation_scope": "all",
                  "rows_per_model": 10, "grouped_role_receipt": receipt,
                  "cache_provenance": {"val_root_manifest_sha256": "pool"},
                  "artifact_roots": {"a1_parent": str(on_parent),
                                     "a1_run": str(on_run)}}
            off = {"source_commit": "frozen", "rows": 10,
                   "grouped_role_receipt": receipt,
                   "source_cache_root_manifest_sha256": "pool",
                   "artifact_roots": {"a1_parent": str(off_parent),
                                      "a1_run": str(off_run)}}
            control.verify_pressure_pair(on, off)
            off_config["comparison_protocol"].update(
                name="pressure_off_parent", role="pressure_off_factorized_parent",
                interpretation_limit="Disables explicit pressure messages.")
            (off_parent / "config.json").write_text(json.dumps(off_config))
            control.verify_pressure_pair(on, off)
            off_config["comparison_protocol"]["confirmation_rows_used"] = 1
            (off_parent / "config.json").write_text(json.dumps(off_config))
            with self.assertRaisesRegex(ValueError, "beyond the residual pathway"):
                control.verify_pressure_pair(on, off)
            off_config["comparison_protocol"]["confirmation_rows_used"] = 0
            off_config["identity_contract"] = {"validator_version": 99}
            (off_parent / "config.json").write_text(json.dumps(off_config))
            with self.assertRaisesRegex(ValueError, "beyond the residual pathway"):
                control.verify_pressure_pair(on, off)
            del off_config["identity_contract"]
            off_config["model_config"]["hidden_width"] = 384
            (off_parent / "config.json").write_text(json.dumps(off_config))
            with self.assertRaisesRegex(ValueError, "beyond the residual pathway"):
                control.verify_pressure_pair(on, off)


if __name__ == "__main__":
    unittest.main()
