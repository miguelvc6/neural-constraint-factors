"""Coordinator only accepts complete checksum-bound head artifacts."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "factor_state_coordinator_test_target",
    ROOT / "scripts/coordinate_factor_state_ablation.py",
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_completion_waits_for_every_bound_artifact(tmp_path):
    for name in (*module.RECEIPT_FILES.values(), "config.json",
                 "training_statistics.pt", "learning_curve.json"):
        (tmp_path / name).write_text(name)
    status = {"status": "complete", **{key: module.sha256(tmp_path / value)
                                          for key, value in module.RECEIPT_FILES.items()}}
    (tmp_path / "status.json").write_text(json.dumps(status))
    assert module.completion(tmp_path) == status
    (tmp_path / "best.pt").write_text("changed")
    assert module.completion(tmp_path) is None
