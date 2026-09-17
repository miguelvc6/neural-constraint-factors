"""Compatibility gates for validator-derived datasets, graphs, and runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from modules.class_hierarchy import (
    HIERARCHY_CACHE_SCHEMA_VERSION,
    HIERARCHY_CUTOFF,
    HIERARCHY_PARSER_VERSION,
    HIERARCHY_SCHEMA_VERSION,
    load_hierarchy_artifact,
    sha256_file,
)
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.semantic_versions import semantic_contract_versions


DEFAULT_HIERARCHY_PATH = Path("data/static/wikidata-p279-2018-07-01.v2.json")


def load_dataset_identity_contract(dataset_path: Path) -> dict[str, object] | None:
    """Load an identity generation and verify the actual semantic interner."""
    dataset_path = Path(dataset_path)
    directory = dataset_path if dataset_path.is_dir() else dataset_path.parent
    contract_path = directory / "identity_contract.json"
    if not contract_path.exists():
        return None  # Legacy datasets use their existing compatibility path.
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("semantic_interner_sha256") != sha256_file(directory / "globalintencoder.txt"):
        raise ValueError("Dataset semantic interner differs from its identity contract")
    return contract


def validate_runtime_registry(
    registry_path: str | Path,
    identity_contract: dict[str, object] | None,
) -> dict[str, object]:
    """Bind the registry actually loaded by validators to the dataset generation."""
    registry_path = Path(registry_path)
    checksum = sha256_file(registry_path)
    if identity_contract is not None:
        expected = identity_contract.get("registry_sha256")
        if not expected or expected != checksum:
            raise ValueError("Runtime constraint registry differs from the dataset identity contract")
    return {"path": str(registry_path.resolve()), "sha256": checksum,
            "size_bytes": registry_path.stat().st_size}


def expected_semantic_contracts() -> dict[str, int]:
    return {
        "hierarchy_schema_version": HIERARCHY_SCHEMA_VERSION,
        "hierarchy_parser_version": HIERARCHY_PARSER_VERSION,
        "hierarchy_cache_schema_version": HIERARCHY_CACHE_SCHEMA_VERSION,
        **semantic_contract_versions(),
    }


def graph_manifest_path(graph_path: Path) -> Path:
    return graph_path.with_suffix(graph_path.suffix + ".manifest.json")


def validate_graph_semantics(
    graph_paths: Iterable[Path],
    *,
    hierarchy_path: Path = DEFAULT_HIERARCHY_PATH,
) -> dict[str, object]:
    _payload, identity = load_hierarchy_artifact(hierarchy_path, expected_cutoff=HIERARCHY_CUTOFF)
    manifests: list[dict[str, object]] = []
    dataset_identities = []
    for graph_path in graph_paths:
        manifest_path = graph_manifest_path(Path(graph_path))
        if not manifest_path.exists():
            raise FileNotFoundError(f"Graph suite lacks semantics manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest.get("validator_semantics_version", -1)) != VALIDATOR_SEMANTICS_VERSION:
            raise ValueError(f"Graph suite has incompatible validator semantics: {manifest_path}")
        provenance = manifest.get("validator_provenance") or {}
        semantic_identity = provenance.get("identity")
        if manifest.get("identity_representation_version") is not None:
            from modules.identity_encoding import REPRESENTATION_VERSION
            if not semantic_identity or semantic_identity.get("representation_version") != REPRESENTATION_VERSION:
                raise ValueError(f"Graph suite lacks semantic identity provenance: {manifest_path}")
            if not semantic_identity.get("semantic_interner_sha256") or not semantic_identity.get("output_vocabulary_sha256"):
                raise ValueError(f"Graph suite lacks interner/output vocabulary fingerprints: {manifest_path}")
        dataset_identities.append(semantic_identity)
        if provenance.get("semantic_contracts") != expected_semantic_contracts():
            raise ValueError(f"Graph suite has incompatible semantic contracts: {manifest_path}")
        graph_hierarchy = provenance.get("hierarchy") or {}
        if graph_hierarchy.get("content_sha256") != identity.content_sha256:
            raise ValueError(f"Graph suite has incompatible hierarchy: {manifest_path}")
        if manifest.get("constraint_representation") == "factorized":
            labels = provenance.get("labels") or {}
            if not labels.get("sha256"):
                raise ValueError(f"Factor graph lacks label-manifest identity: {manifest_path}")
        build_contract = manifest.get("build_contract") or {}
        contract_path_raw = build_contract.get("path")
        if not contract_path_raw:
            raise ValueError(f"Graph suite lacks build-contract identity: {manifest_path}")
        contract_path = Path(str(contract_path_raw))
        if not contract_path.exists():
            raise FileNotFoundError(f"Graph build contract is missing: {contract_path}")
        if build_contract.get("sha256") != sha256_file(contract_path):
            raise ValueError(f"Graph build contract checksum mismatch: {contract_path}")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if contract.get("validator_provenance") != provenance:
            raise ValueError(f"Graph build contract has incompatible provenance: {contract_path}")
        manifests.append(
            {
                "path": str(manifest_path.resolve()),
                "sha256": sha256_file(manifest_path),
                "split": manifest.get("split"),
                "constraint_representation": manifest.get("constraint_representation"),
            }
        )
    if dataset_identities and any(value != dataset_identities[0] for value in dataset_identities):
        raise ValueError("Graph suite mixes semantic identity generations")
    return {
        "validator_semantics_version": VALIDATOR_SEMANTICS_VERSION,
        "hierarchy": dict(identity.__dict__),
        "semantic_contracts": expected_semantic_contracts(),
        "graph_manifests": manifests,
        "identity": dataset_identities[0] if dataset_identities else None,
    }


def validate_checkpoint_identity(checkpoint, dataset_path: Path) -> None:
    """Reject old topology/output contracts even when neural shapes still fit."""
    contract_path = Path(dataset_path) / "identity_contract.json"
    if not contract_path.exists():
        return  # Explicit legacy datasets retain their separate compatibility path.
    expected = json.loads(contract_path.read_text())
    if not isinstance(checkpoint, dict):
        raise ValueError("Identity datasets require checkpoint provenance, not a legacy model object")
    provenance = checkpoint.get("training_provenance") or {}
    if provenance.get("identity") != expected or provenance.get("semantic_contracts") != expected_semantic_contracts():
        raise ValueError("Checkpoint was not trained on this semantic identity and frozen V1 generation")
    if provenance.get("validator_semantics_version") != VALIDATOR_SEMANTICS_VERSION:
        raise ValueError("Checkpoint validator semantics do not match this generation")
    registry = provenance.get("runtime_registry") or {}
    if not expected.get("registry_sha256") or registry.get("sha256") != expected["registry_sha256"]:
        raise ValueError("Checkpoint runtime registry does not match this identity generation")
    if checkpoint.get("num_graph_nodes") != expected["input_features"]:
        raise ValueError("Checkpoint embedding table does not match the frozen input vocabulary")
    vocabulary = json.loads((Path(dataset_path) / "target_vocabs.json").read_text())
    config = checkpoint.get("model_cfg") or {}
    for key in ("entity_class_ids", "predicate_class_ids"):
        if sorted(config.get(key, [])) != sorted(vocabulary[key]):
            raise ValueError(f"Checkpoint {key} differs from frozen V1")
