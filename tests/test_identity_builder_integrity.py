"""Small input-integrity regressions; no real generation files are opened."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from modules.class_hierarchy import sha256_file


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder_identity(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("identity_builder_integrity", ROOT / "scripts/build_identity_dataset.py")
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)
    directory = tmp_path / "bootstrap"
    directory.mkdir()
    artifacts = {
        "semantic_interner_sha256": directory / "globalintencoder.txt",
        "output_vocabulary_sha256": directory / "target_vocabs.json",
        "registry_sha256": tmp_path / "registry.parquet",
        "hierarchy_sha256": tmp_path / "hierarchy.json",
    }
    for field, path in artifacts.items():
        path.write_bytes(field.encode())
    contract = {field: sha256_file(path) for field, path in artifacts.items()}
    (directory / "identity_contract.json").write_text(json.dumps(contract))
    monkeypatch.setattr(builder, "REGISTRY", artifacts["registry_sha256"])
    monkeypatch.setattr(builder, "HIERARCHY", artifacts["hierarchy_sha256"])
    return builder, directory, contract, artifacts


def test_builder_authenticates_all_generation_inputs(builder_identity):
    builder, directory, contract, _artifacts = builder_identity
    assert builder.authenticated_identity(directory) == contract


@pytest.mark.parametrize("field", ["semantic_interner_sha256", "output_vocabulary_sha256",
                                   "registry_sha256", "hierarchy_sha256"])
def test_builder_rejects_changed_generation_input(builder_identity, field):
    builder, directory, _contract, artifacts = builder_identity
    artifacts[field].write_bytes(b"changed after primary verification")
    with pytest.raises(ValueError, match="differs from"):
        builder.authenticated_identity(directory)


def test_prepare_rejects_changed_bootstrap_contract_before_loading_interner(builder_identity, monkeypatch):
    builder, directory, contract, _artifacts = builder_identity
    primary = {"contract": {"bootstrap_identity": {**contract, "input_features": 999}}}
    (directory.parent / "primary_manifest.json").write_text(json.dumps(primary))
    monkeypatch.setattr(builder.IdentityEncoder, "load", lambda _: pytest.fail("loaded a different bootstrap"))
    with pytest.raises(ValueError, match="Bootstrap identity changed"):
        builder.prepare_verified_vocabulary(SimpleNamespace(output=directory.parent))


def test_primary_rejects_interner_drift_before_encoder_load(builder_identity, monkeypatch):
    builder, directory, _contract, artifacts = builder_identity
    artifacts["semantic_interner_sha256"].write_bytes(b"changed interner")
    monkeypatch.setattr(builder.IdentityEncoder, "load", lambda _: pytest.fail("loaded unauthenticated interner"))
    with pytest.raises(ValueError, match="semantic interner differs"):
        builder.primary_all(SimpleNamespace(output=directory.parent))


@pytest.mark.parametrize("replacement", [b"", b"changed!"])
def test_sources_rejects_truncation_and_same_size_corruption_before_resume(builder_identity, monkeypatch, replacement):
    builder, directory, _contract, _artifacts = builder_identity
    root = directory.parent
    raw = root / "data/raw/full/fixture.tsv.gz"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"original")
    imported = root / "provenance"
    imported.mkdir()
    (imported / "import_manifest.json").write_text(json.dumps({"raw_shards": [{
        "path": str(raw.relative_to(root)), "size_bytes": raw.stat().st_size, "sha256": sha256_file(raw)}]}))
    output = root / "generation"
    (output / "semantic_sources").mkdir(parents=True)
    (output / "semantic_sources/manifest.json").write_text("{}")
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "IMPORT", imported)
    raw.write_bytes(replacement)
    with pytest.raises(ValueError, match="Raw source differs from authenticated input"):
        builder.rebuild_sources(SimpleNamespace(output=output, workers=1))
