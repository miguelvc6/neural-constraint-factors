#!/usr/bin/env python3
"""Validate the trainer-resolved role vocabulary against a grouped parent plan."""
from __future__ import annotations

import hashlib
from pathlib import Path


ROLE_ENCODER_SHA256 = "791784a97a54938221448557e26e0075dcd9171435c5f3ace1e1374162473382"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def effective_model_matches_plan(repo: Path, planned: dict, effective: dict,
                                 system: str) -> bool:
    """Allow only factor-count inference and the pinned 4-to-8 role expansion."""
    if sha256(repo / "src/modules/data_encoders.py") != ROLE_ENCODER_SHA256:
        raise ValueError("Grouped parent role-inference source changed")
    if system not in {"A1", "B0"}:
        raise ValueError("Unknown grouped parent system")
    shared_keys = set(planned) | set(effective)
    shared_keys.difference_update({"num_factor_types", "num_role_types"})
    if any(planned.get(key) != effective.get(key) for key in shared_keys):
        return False
    planned_role = planned.get("num_role_types")
    actual_role = effective.get("num_role_types")
    if planned_role != actual_role and not (
            planned_role == 4 and actual_role == 8 and
            planned.get("use_role_embeddings") is True and
            effective.get("use_role_embeddings") is True):
        return False
    if system == "B0":
        return (effective.get("constraint_representation") == "eswc_passive" and
                effective.get("num_factor_types") == 0)
    return (effective.get("constraint_representation") == "factorized" and
            isinstance(effective.get("num_factor_types"), int) and
            effective["num_factor_types"] > 0)
