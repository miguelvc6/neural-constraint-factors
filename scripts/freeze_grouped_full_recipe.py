#!/usr/bin/env python3
"""Freeze the measured grouped development recipe after the engineering gate."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from prepare_grouped_full_seed_plan import (
    PARENT_PLAN_SHA256, PILOT, READINESS, SOURCE_COMMIT, SOURCES, STUDY,
    check_gate, check_recipe, read_json, sha256,
)


def build_recipe(repo: Path, settings: dict, decision_note: str) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / STUDY / "plan.json") != PARENT_PLAN_SHA256:
        raise ValueError("Grouped recipe checkout or parent plan moved")
    readiness_path = repo / READINESS
    readiness = read_json(readiness_path)
    if not decision_note.strip():
        raise ValueError("A resource decision note is required")
    recipe = {
        "schema_version": 1,
        "stage": "grouped_full_equal_supervision_development",
        "source_commit": SOURCE_COMMIT,
        "parent_plan_sha256": PARENT_PLAN_SHA256,
        "confirmation_rows_used": 0,
        "pilot_status_sha256": sha256(repo / PILOT),
        "profile_audit_sha256": readiness["profile_audit_sha256"],
        "readiness_audit_sha256": sha256(readiness_path),
        "source_sha256": {name: sha256(repo / relative)
                          for name, relative in SOURCES.items()},
        "joint_imitation_weight": 0.1,
        **settings,
        "resource_decision_note": decision_note.strip(),
        "measured_profile_cache_gib_per_full_seed": readiness[
            "storage_projection"]["projected_one_seed_cache_gib"],
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    check_recipe(recipe)
    check_gate(repo, recipe)
    return recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-batch-size", type=int, required=True)
    parser.add_argument("--validator-workers", type=int, required=True)
    parser.add_argument("--head-epochs", type=int, required=True)
    parser.add_argument("--head-patience", type=int, required=True)
    parser.add_argument("--head-batch-rows", type=int, required=True)
    parser.add_argument("--joint-epochs", type=int, required=True)
    parser.add_argument("--consequence-only-epochs", type=int, required=True)
    parser.add_argument("--min-free-gib", type=int, required=True)
    parser.add_argument("--resource-decision-note", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    output = Path(args.output).resolve()
    if not output.is_relative_to(repo):
        raise ValueError("Grouped recipe output must remain inside checkout")
    if output.exists() and not args.preflight_only:
        raise FileExistsError(output)
    settings = {
        "cache_batch_size": args.cache_batch_size,
        "validator_workers": args.validator_workers,
        "head_epochs": args.head_epochs,
        "head_patience": args.head_patience,
        "head_batch_rows": args.head_batch_rows,
        "joint_epochs": args.joint_epochs,
        "consequence_only_epochs": args.consequence_only_epochs,
        "min_free_gib": args.min_free_gib,
    }
    recipe = build_recipe(repo, settings, args.resource_decision_note)
    if not args.preflight_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError(temporary)
        temporary.write_text(json.dumps(recipe, sort_keys=True, indent=2,
                                        allow_nan=False) + "\n")
        temporary.replace(output)
    print(json.dumps({"status": "preflight_ok" if args.preflight_only else "frozen",
                      "output": str(output),
                      "readiness_audit_sha256": recipe["readiness_audit_sha256"],
                      "projected_one_seed_cache_gib":
                          recipe["measured_profile_cache_gib_per_full_seed"]},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
