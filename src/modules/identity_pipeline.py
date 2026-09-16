"""Production row construction shared by labeling, graph generation, and replay."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pyarrow.parquet as pq

from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SEMANTIC_COLUMNS, SLOT_NAMES
from modules.semantic_identity import ROLE_NAMES, canonical_term


def load_raw_registry(path: Path) -> dict[str, dict]:
    value = pq.read_table(path, columns=["registry_json"])["registry_json"][0].as_py()
    return json.loads(value) if isinstance(value, str) else value


def prepare_registry(encoder: IdentityEncoder, registry: Mapping[str, dict]) -> dict[str, dict]:
    """Intern registry identities independently of feature frequency.

    Preserve raw parameter spellings for the shared Wikidata parser. Only blank
    nodes get definition scope; their spelling never supplies snak semantics.
    """
    result = {}
    for raw_id, raw in registry.items():
        constraint = canonical_term(raw_id)
        entry = dict(raw)
        entry["param_predicates"] = [canonical_term(v, blank_scope=f"constraint:{constraint}") if str(v).startswith("_:") else v
                                     for v in raw.get("param_predicates", [])]
        entry["param_objects"] = [canonical_term(v, blank_scope=f"constraint:{constraint}") if str(v).startswith("_:") else v
                                  for v in raw.get("param_objects", [])]
        for value in (raw_id, f"constraint_factor::{raw_id}", entry.get("constrained_property", ""),
                      *entry["param_predicates"], *entry["param_objects"]):
            encoder.encode(value, add_new=True)
        result[constraint] = entry
    for value in ("P31", "P279", "P2306", "P2309"):
        encoder.encode(value, add_new=True)
    return result


def intern_record(encoder: IdentityEncoder, record: Mapping[str, Any]) -> None:
    for name in (*SEMANTIC_COLUMNS, *SLOT_NAMES):
        value = record.get(name)
        if isinstance(value, (list, tuple)):
            for item in value:
                encoder.encode(item, add_new=True)
        elif value is not None:
            encoder.encode(value, add_new=True)


def encode_record(record: Mapping[str, Any], encoder: IdentityEncoder,
                  vocabulary: OutputVocabulary, registry: Mapping[str, dict]) -> dict[str, Any]:
    """Make one model row while preserving the complete raw historical action."""
    def resolve(term: str) -> int:
        result = encoder.encode(term, add_new=False)
        if term and not result:
            raise ValueError(f"Semantic table is missing {term!r} in {record['source_key']}")
        return result

    row = {name: record[name] for name in ("source_index", "source_key", "source_file", "source_line",
                                         "parent_row", "split", "existing_sample", "edit_kind",
                                         "same_subject_property_replacement") if name in record}
    row["constraint_type"] = record["family"]
    row["representation_version"] = encoder.representation_version
    for name in SEMANTIC_COLUMNS:
        if name not in record:
            continue
        value = record[name]
        row[name] = [resolve(item) for item in value] if isinstance(value, (list, tuple)) else resolve(value)
    terms = tuple(record.get(name, "") for name in SLOT_NAMES)
    references = vocabulary.encode_historical(terms, [record.get(name, "") for name in ROLE_NAMES])
    row["target_expressible"] = all(value is not None for value in references)
    for name, term, reference in zip(SLOT_NAMES, terms, references):
        row[name] = reference if reference is not None else -1
        row[f"historical_{name}"] = resolve(term)
    entry = registry[record["constraint_id"]]
    row["constraint_predicates"] = [resolve(term) for term in entry["param_predicates"]]
    row["constraint_objects"] = [resolve(term) for term in entry["param_objects"]]
    row["local_constraint_ids_focus"] = [row["constraint_id"]]
    row["factor_constraint_ids"] = list(row["local_constraint_ids"])
    row["primary_factor_index"] = row["factor_constraint_ids"].index(row["constraint_id"])
    return row


def label_record(row: dict[str, Any], evaluator) -> dict[str, Any]:
    """Label all selected definitions using the same historical evaluator."""
    result = evaluator.evaluate_historical(SimpleNamespace(**row))
    row = dict(row)
    for output, source in (("factor_checkable_pre", "pre_checkable"), ("factor_satisfied_pre", "pre_satisfied"),
                           ("factor_checkable_post_gold", "post_checkable"), ("factor_satisfied_post_gold", "post_satisfied"),
                           ("factor_outcome_pre", "pre_outcomes"), ("factor_outcome_post_gold", "post_outcomes")):
        row[output] = result[source]
    row["factor_types"] = [evaluator.constraint_instance(cid).constraint_type_id for cid in row["factor_constraint_ids"]]
    row["edit_applicable"] = result["edit_applicable"]
    row["unresolved_edits_json"] = json.dumps(result["unresolved_edits"], sort_keys=True)
    row["historical_base_preserved"] = bool(result["focus_preserved"])
    primary = row["primary_factor_index"]
    row["primary_pre_outcome"] = result["pre_outcomes"][primary]
    row["primary_post_outcome"] = result["post_outcomes"][primary]
    row["verified_fix"] = row["primary_pre_outcome"] == "violated" and row["primary_post_outcome"] == "satisfied"
    row["core_eligible"] = row["verified_fix"] and row["target_expressible"]
    return row
