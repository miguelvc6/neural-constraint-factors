"""An A1 seed can be exported from durable receipts during the next seed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/export_grouped_parent_results.py"
sys.path.insert(0, str(SOURCE.parent))
SPEC = importlib.util.spec_from_file_location("grouped_parent_export_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def completed_seed(root: Path, monkeypatch) -> tuple[Path, dict]:
    study = root / ".runtime/factor-consequence-20260928/grouped_parent_plan_v1"
    role_source = root / "src/modules/data_encoders.py"
    role_source.parent.mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parents[1] /
                 "src/modules/data_encoders.py", role_source)
    model = root / "models/a1_seed42"
    model.mkdir(parents=True)
    identity = {"name": "grouped-fixture"}
    identity_path = root / "data/interim/grouped_variant/identity_contract.json"
    write_json(identity_path, identity)
    initial = {"comparison_protocol": {"system": "A1", "seed": 42},
               "training_config": {"seed": 42},
               "model_config": {"hidden_channels": 400,
                                "constraint_representation": "factorized",
                                "use_role_embeddings": True,
                                "num_role_types": 4,
                                "num_factor_types": 29}}
    snapshot = study / "prepared_configs/a1.json"
    write_json(snapshot, initial)
    effective = {**initial, "identity_contract": identity,
                 "model_config": {**initial["model_config"],
                                  "num_role_types": 8}}
    write_json(model / "config.json", effective)
    (model / "checkpoint.pth").write_bytes(b"checkpoint")
    write_json(model / "training_history.json", {"epochs": 3})
    artifacts = {name: {"sha256": exporter.sha256(model / name),
                        "size_bytes": (model / name).stat().st_size}
                 for name in ("checkpoint.pth", "config.json", "training_history.json")}
    write_json(model / "training_complete.json", {
        "status": "complete", "schema_version": 1, "completed_epochs": 3,
        "best_epoch": 2, "artifacts": artifacts,
    })
    (study / "a1_seed42.exit").write_text("0\n")
    plan = {"variant": "grouped_variant",
            "identity_contract_sha256": exporter.sha256(identity_path),
            "runs": {"A1:42": {"host_initial_assignment": "h100",
                                "config": "models/a1_seed42/config.json",
                                "sha256": exporter.sha256(snapshot)}}}
    write_json(study / "plan.json", plan)
    monkeypatch.setattr(exporter, "PLAN_SHA256", exporter.sha256(study / "plan.json"))
    write_json(study / "prepared_manifest.json", {
        "plan_sha256": exporter.PLAN_SHA256,
        "configs": {"A1:42": {"snapshot": str(snapshot.relative_to(root)),
                               "sha256": exporter.sha256(snapshot)}}})
    return study, plan


def test_export_verifies_completed_seed_even_when_queue_receipt_was_overwritten(
        tmp_path: Path, monkeypatch) -> None:
    study, plan = completed_seed(tmp_path, monkeypatch)
    running_next = {"status": "running", "seed": 43, "receipts": {}}
    receipt = exporter.verified_local_seed(tmp_path, study, plan, 42, running_next)
    assert receipt["artifacts"]["checkpoint.pth"]["sha256"] == exporter.sha256(
        tmp_path / "models/a1_seed42/checkpoint.pth")
    wrong_queue = {"receipts": {"A1:42": {"checkpoint_sha256": "wrong"}}}
    with pytest.raises(ValueError, match="queue and training receipts disagree"):
        exporter.verified_local_seed(tmp_path, study, plan, 42, wrong_queue)
    (tmp_path / "models/a1_seed42/checkpoint.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="training artifact differs"):
        exporter.verified_local_seed(tmp_path, study, plan, 42, running_next)
