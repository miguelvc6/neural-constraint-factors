"""Full-population primary and output-domain acceptance for identity datasets.

Every row is re-evaluated from evidence and raw historical edits. Stored labels
are checked for consistency, never used as an oracle. Broader verified and
unexpressible cohorts are intentionally outside this core-domain acceptance.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from modules.class_hierarchy import sha256_file
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SLOT_NAMES
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.semantic_identity import ROLE_NAMES
from modules.semantics_provenance import load_dataset_identity_contract, expected_semantic_contracts


ROOT = Path(__file__).resolve().parents[2]
CORE_SPLITS = ("train", "val", "test")
CHECKS = (
    "primary_recomputed", "primary_pre_checkable", "primary_pre_violated",
    "primary_post_checkable", "primary_post_satisfied", "edit_fully_applicable",
    "complete_operations", "v1_all_slots_legal", "v1_exact_historical_grounding",
    "stored_labels_consistent", "stored_core_membership_consistent",
)
_WORKER_CONTEXT = None


@dataclass
class AcceptanceContext:
    dataset: Path
    evaluator: CandidateConstraintEvaluator
    vocabulary: OutputVocabulary
    contract: dict[str, Any]
    manifest: dict[str, Any]


def load_acceptance_context(
    dataset: str | Path, *, registry_path: str | Path | None = None,
    hierarchy_path: str | Path | None = None,
) -> AcceptanceContext:
    dataset = Path(dataset).resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Requested acceptance dataset does not exist: {dataset}")
    contract = load_dataset_identity_contract(dataset)
    if contract is None:
        raise ValueError("Core acceptance requires an identity dataset contract")
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    if manifest["contract"]["identity"] != contract:
        raise ValueError("Dataset and identity manifests disagree")
    if contract.get("validator_semantics_version") != VALIDATOR_SEMANTICS_VERSION:
        raise ValueError("Dataset validator semantics do not match the acceptance evaluator")
    if manifest["contract"].get("semantic_contracts") != expected_semantic_contracts():
        raise ValueError("Dataset semantic contracts do not match the acceptance evaluator")
    encoder = IdentityEncoder.load(dataset / "globalintencoder.txt")
    vocabulary_path = dataset / "target_vocabs.json"
    if sha256_file(vocabulary_path) != contract["output_vocabulary_sha256"]:
        raise ValueError("Output vocabulary checksum differs from the identity contract")
    payload = json.loads(vocabulary_path.read_text())
    if payload != encoder.output_vocab_payload:
        raise ValueError("Encoder and persisted output vocabularies disagree")
    vocabulary = OutputVocabulary(payload, encoder)
    registry = Path(registry_path) if registry_path else dataset.parent / f"constraint_registry_{dataset.name}.parquet"
    hierarchy = Path(hierarchy_path) if hierarchy_path else ROOT / "data/static/wikidata-p279-2018-07-01.v2.json"
    if sha256_file(hierarchy) != contract["hierarchy_sha256"]:
        raise ValueError("Runtime hierarchy checksum differs from the identity contract")
    evaluator = CandidateConstraintEvaluator(str(registry), encoder=encoder, assume_complete=True,
        constraint_scope="local", use_encoded_ids=True, hierarchy_path=hierarchy,
        require_hierarchy=True, identity_contract=contract)
    return AcceptanceContext(dataset, evaluator, vocabulary, contract, manifest)


def inspect_core_row(
    row: Mapping[str, Any] | Any, *, evaluator: CandidateConstraintEvaluator,
    vocabulary: OutputVocabulary,
) -> dict[str, Any]:
    """Check one row, retaining failures rather than trusting cached flags."""
    if isinstance(row, Mapping):
        row = SimpleNamespace(**row)
    checks = dict.fromkeys(CHECKS, False)
    errors: list[str] = []
    detail = None
    try:
        constraint_id = int(row.constraint_id)
        # Explicit primary selection prevents secondary costs and positional
        # assumptions; the shared evaluator still checks primary identity.
        detail = evaluator.evaluate_historical(row, factor_constraint_ids=[constraint_id], primary_factor_index=0)
        checks["primary_recomputed"] = True
        checks["primary_pre_checkable"] = detail["pre_checkable"] == [True]
        checks["primary_pre_violated"] = detail["pre_outcomes"] == ["violated"]
        checks["primary_post_checkable"] = detail["post_checkable"] == [True]
        checks["primary_post_satisfied"] = detail["post_outcomes"] == ["satisfied"]
        checks["edit_fully_applicable"] = bool(detail["edit_applicable"]) and not detail["unresolved_edits"]
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, AssertionError) as error:
        errors.append(f"primary evaluation: {type(error).__name__}: {error}")
    try:
        history = tuple(int(getattr(row, f"historical_{name}")) for name in SLOT_NAMES)
        targets = tuple(int(getattr(row, name)) for name in SLOT_NAMES)
        roles = tuple(int(getattr(row, name)) for name in ROLE_NAMES)
        checks["complete_operations"] = all(all(group) or not any(group) for group in (history[:3], history[3:]))
        checks["v1_all_slots_legal"] = all(value in vocabulary.allowed[slot] for slot, value in enumerate(targets))
        grounded = vocabulary.ground(targets, roles)
        checks["v1_exact_historical_grounding"] = grounded.fully_grounded and grounded.semantic_slots == history
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        errors.append(f"output grounding: {type(error).__name__}: {error}")
    try:
        primary = int(row.primary_factor_index)
        ids = list(row.factor_constraint_ids)
        checks["stored_labels_consistent"] = (
            0 <= primary < len(ids)
            and ids.count(row.constraint_id) == 1 and ids[primary] == row.constraint_id
            and row.primary_pre_outcome == "violated" and row.primary_post_outcome == "satisfied"
            and row.factor_outcome_pre[primary] == "violated"
            and row.factor_outcome_post_gold[primary] == "satisfied"
            and bool(row.factor_checkable_pre[primary]) and bool(row.factor_checkable_post_gold[primary])
            and not bool(row.factor_satisfied_pre[primary]) and bool(row.factor_satisfied_post_gold[primary])
            and bool(row.edit_applicable)
        )
        checks["stored_core_membership_consistent"] = all(
            bool(getattr(row, name)) for name in ("verified_fix", "target_expressible", "core_eligible")
        )
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        errors.append(f"stored labels: {type(error).__name__}: {error}")
    errors.extend(name for name, passed in checks.items() if not passed)
    return {"source_key": str(getattr(row, "source_key", "missing")),
            "source_index": int(getattr(row, "source_index", -1)),
            "checks": checks, "valid": not errors, "errors": errors,
            "actual_primary_pre": detail["pre_outcomes"] if detail else None,
            "actual_primary_post": detail["post_outcomes"] if detail else None}


def inspect_rows(rows: Iterable[Mapping[str, Any] | Any], *, evaluator, vocabulary) -> dict[str, Any]:
    counts = Counter({name: 0 for name in ("rows", "valid_rows", "failed_rows", *CHECKS)})
    failures = []
    for row in rows:
        result = inspect_core_row(row, evaluator=evaluator, vocabulary=vocabulary)
        counts["rows"] += 1
        counts["valid_rows"] += result["valid"]
        counts["failed_rows"] += not result["valid"]
        counts.update(name for name, passed in result["checks"].items() if passed)
        if not result["valid"] and len(failures) < 20:
            failures.append(result)
    return {"counts": dict(counts), "failure_examples": failures}


def _inspect_row_group(task) -> dict[str, Any]:
    path, row_group = task
    assert _WORKER_CONTEXT is not None
    context = _WORKER_CONTEXT
    rows = pq.ParquetFile(path).read_row_group(row_group, use_threads=False).to_pylist()
    return inspect_rows(rows, evaluator=context.evaluator, vocabulary=context.vocabulary)


def verify_core_split(context: AcceptanceContext, split: str, *, workers: int = 1) -> dict[str, Any]:
    """Recompute every primary outcome and every historical output in one split."""
    if split not in CORE_SPLITS:
        raise ValueError(f"Core acceptance does not impose decoder coverage on broader cohorts: {split}")
    if workers < 1:
        raise ValueError("Acceptance workers must be positive")
    path = context.dataset / f"df_{split}.parquet"
    artifact = context.manifest["splits"][split]
    checksum = sha256_file(path)
    if checksum != artifact["sha256"]:
        raise ValueError(f"{split} dataset checksum differs from the manifest")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != artifact["rows"]:
        raise ValueError(f"{split} dataset row count differs from the manifest")
    counts = Counter({name: 0 for name in ("rows", "valid_rows", "failed_rows", *CHECKS)})
    failures = []
    tasks = [(str(path), group) for group in range(parquet.num_row_groups)]
    started = time.monotonic()
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context
    pa.set_cpu_count(1)
    if workers == 1:
        results = map(_inspect_row_group, tasks)
        for result in results:
            counts.update(result["counts"])
            failures.extend(result["failure_examples"][:max(0, 20 - len(failures))])
    else:
        # The frozen interner is shared copy-on-write, rather than reloaded per
        # row group or serialized with each task. This repository runs on Linux.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for result in pool.map(_inspect_row_group, tasks):
                counts.update(result["counts"])
                failures.extend(result["failure_examples"][:max(0, 20 - len(failures))])
    if counts["rows"] != artifact["rows"]:
        raise AssertionError("Acceptance scan did not cover every manifest row")
    return {"split": split, "scope": "all core rows; primary only; exact V1 historical grounding",
            "path": str(path), "sha256": checksum, "expected_rows": artifact["rows"],
            "counts": dict(counts), "failure_examples": failures,
            "status": "passed" if not counts["failed_rows"] else "failed",
            "runtime_seconds": time.monotonic() - started}


def persist_acceptance_report(context: AcceptanceContext, result: dict[str, Any], *, report_path: Path | None = None):
    """Persist split progress and the combined report without discarding failures."""
    dataset_report = context.dataset / "identity_acceptance_tests.json"
    combined = json.loads(dataset_report.read_text()) if dataset_report.exists() else {}
    identity = {"dataset": str(context.dataset), "identity_contract": context.contract,
                "validator_semantics_version": VALIDATOR_SEMANTICS_VERSION,
                "semantic_contracts": expected_semantic_contracts(),
                "acceptance_code_sha256": sha256_file(Path(__file__))}
    if combined and any(combined.get(key) != value for key, value in identity.items()):
        raise ValueError("Existing acceptance report belongs to a different generation")
    combined.update(identity)
    combined.setdefault("splits", {})[result["split"]] = result
    complete = set(combined["splits"]) == set(CORE_SPLITS)
    combined["status"] = ("passed" if complete else "partial") if all(
        item["status"] == "passed" for item in combined["splits"].values()) else "failed"
    combined["counts"] = {name: sum(item["counts"][name] for item in combined["splits"].values())
                          for name in ("rows", "valid_rows", "failed_rows", *CHECKS)}
    for path in (dataset_report, report_path or ROOT / "reports/identity_acceptance_tests.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
    return combined
