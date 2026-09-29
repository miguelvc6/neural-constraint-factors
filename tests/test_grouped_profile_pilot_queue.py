"""The grouped profile pilot starts only from verified profile artifacts."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/queue_grouped_profile_pilot.py"
SPEC = importlib.util.spec_from_file_location("grouped_profile_pilot_queue_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def fixture_root(root: Path) -> tuple[Path, Path]:
    study = root / queue.STUDY
    cache = root / queue.CACHE
    parents = {}
    manifest_parents = {}
    for model in ("a1", "b0"):
        directory = root / "models" / model
        directory.mkdir(parents=True)
        (directory / "checkpoint.pth").write_bytes(model.encode())
        write(directory / "config.json", {"model": model})
        parents[f"{model}_run_directory"] = str(directory)
        parents[f"{model}_checkpoint_sha256"] = queue.sha256(directory / "checkpoint.pth")
        manifest_parents[model] = {
            "checkpoint_sha256": parents[f"{model}_checkpoint_sha256"],
            "config_sha256": queue.sha256(directory / "config.json"),
        }
    write(cache / "manifest.json", {"parents": manifest_parents})
    summaries = {}
    for split in ("train", "val"):
        path = cache / split / "summary.json"
        write(path, {"status": "complete", "split": split})
        summaries[split] = {"summary_sha256": queue.sha256(path)}
    write(study / "grouped_profile_status.json", {
        "status": "complete", "completed": summaries, "parents": parents,
    })
    support_path = cache / "selection_support_audit.json"
    write(support_path, {
        "status": "complete", "rows": 100,
        "role_counts": {"selection_event": 50, "selection_ordinary": 50},
        "val_summary_sha256": summaries["val"]["summary_sha256"],
        "by_role_and_primary_family": {"selection_event": {
            "conflictWith": {"rows": 50, "rows_with_primary_safe_unsafe_contrast": 20}}},
    })
    write(study / "grouped_profile_audit_status.json", {
        "status": "complete", "rows": 100,
        "role_counts": {"selection_event": 50, "selection_ordinary": 50},
        "audit_sha256": queue.sha256(support_path),
    })
    return study, cache


def test_profile_pilot_requires_hashed_support_and_matching_parents(tmp_path: Path) -> None:
    study, cache = fixture_root(tmp_path)
    ready, reason, evidence = queue.profile_ready(tmp_path)
    assert ready and reason == "ready"
    assert evidence["support_sha256"] == queue.sha256(cache / "selection_support_audit.json")

    audit = queue.read_json(study / "grouped_profile_audit_status.json")
    audit["audit_sha256"] = "wrong"
    write(study / "grouped_profile_audit_status.json", audit)
    with pytest.raises(ValueError, match="audit artifact differs"):
        queue.profile_ready(tmp_path)

    audit["audit_sha256"] = queue.sha256(cache / "selection_support_audit.json")
    write(study / "grouped_profile_audit_status.json", audit)
    (tmp_path / "models/a1/checkpoint.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent/cache hash differs"):
        queue.profile_ready(tmp_path)


def test_profile_pilot_stops_when_event_pool_has_no_primary_contrast(tmp_path: Path) -> None:
    study, cache = fixture_root(tmp_path)
    support_path = cache / "selection_support_audit.json"
    support = queue.read_json(support_path)
    support["by_role_and_primary_family"]["selection_event"]["conflictWith"][
        "rows_with_primary_safe_unsafe_contrast"] = 0
    write(support_path, support)
    audit = queue.read_json(study / "grouped_profile_audit_status.json")
    audit["audit_sha256"] = queue.sha256(support_path)
    write(study / "grouped_profile_audit_status.json", audit)
    with pytest.raises(ValueError, match="lacks an informative primary"):
        queue.profile_ready(tmp_path)
