"""Integrity checks for H100-to-A30 joint-pilot collection."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/collect_joint_consequence_pilot.py"
SPEC = importlib.util.spec_from_file_location("joint_consequence_collection_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
collection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collection)


def write_run(root: Path) -> None:
    root.mkdir()
    for name in collection.RUN_FILES:
        if name in {"status.json", "config.json"}:
            continue
        (root / name).write_bytes(f"contents:{name}".encode())
    config = {"stage": "warm_start_joint_consequence_development_pilot",
              "args": {"model": "a1"}, "source_sha256": "a" * 64}
    (root / "config.json").write_text(json.dumps(config))
    status = {"status": "complete"}
    for name, key in collection.STATUS_HASHES.items():
        status[key] = collection.sha256(root / name)
    (root / "status.json").write_text(json.dumps(status))


def test_bundle_verification_detects_changed_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "a1-100x32-seed91427"
    write_run(run)
    bundle = collection.make_bundle(run, run_name=run.name)
    assert len(bundle["files"]) == len(collection.RUN_FILES)
    collection.verify_bundle(run, run_name=run.name)
    (run / "best.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        collection.verify_bundle(run, run_name=run.name)


def test_pair_check_rejects_different_validation_identities(tmp_path: Path) -> None:
    a1 = tmp_path / "a1"
    b0 = tmp_path / "b0"
    a1.mkdir()
    b0.mkdir()
    payload = {
        "train_selection": {"source_keys_sha256": "train"},
        "val_selection": {"source_keys_sha256": "val"},
        "cache_provenance": {"chunks": {}},
        "source_sha256": "source",
        "head": {"training_statistics_sha256": "1" * 64},
        "args": {key: 1 for key in ("train_per_family", "val_per_family", "seed", "epochs",
                                    "batch_graphs", "backbone_lr", "head_lr", "weight_decay",
                                    "imitation_weight", "consequence_only_epochs", "batchnorm_mode",
                                    "mask_std_at_or_below")},
    }
    (a1 / "config.json").write_text(json.dumps(payload))
    (b0 / "config.json").write_text(json.dumps(payload))
    assert collection.paired_config_check(a1, b0)["val_source_keys_sha256"] == "val"
    different_head = dict(payload)
    different_head["head"] = {"training_statistics_sha256": "2" * 64}
    (b0 / "config.json").write_text(json.dumps(different_head))
    assert collection.paired_config_check(a1, b0)["val_source_keys_sha256"] == "val"
    different = dict(payload)
    different["val_selection"] = {"source_keys_sha256": "different"}
    (b0 / "config.json").write_text(json.dumps(different))
    with pytest.raises(ValueError, match="val_selection"):
        collection.paired_config_check(a1, b0)
