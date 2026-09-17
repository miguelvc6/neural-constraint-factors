"""Opt in to full population checks with IDENTITY_ACCEPTANCE_DATASET=/path.

IDENTITY_ACCEPTANCE_WORKERS controls forked row-group workers (default 4).
Without a dataset, only the small positive/adversarial regression fixtures run.
An explicitly requested missing dataset is an error, never an implicit skip.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch_geometric.data import Batch, Data

from modules.class_hierarchy import HIERARCHY_CUTOFF, canonical_sha256, sha256_file
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.identity_acceptance import (
    AcceptanceContext, CHECKS, CORE_SPLITS, inspect_core_row, inspect_rows,
    load_acceptance_context, persist_acceptance_report, verify_core_split,
)
from modules.identity_encoding import IdentityEncoder, OutputVocabulary
from modules.identity_pipeline import encode_record, intern_record, label_record, prepare_registry
from modules.identity_vocabulary import fit_output_vocabulary
from modules.models import RepairGIN, RepairGINFactorPressure
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.semantic_identity import ROLE_NAMES
from modules.semantics_provenance import expected_semantic_contracts
from modules.training_utils import load_precomputed_target_vocabs


@pytest.fixture
def acceptance_fixture(tmp_path):
    encoder = IdentityEncoder({"": 0, "P10": 1, "Q3": 2,
        **{name: 10 + i for i, name in enumerate(ROLE_NAMES)}, "unknown": 20,
        "http://www.wikidata.org/entity/statement/P10-C": 21})
    payload = {"fingerprint": "acceptance-fixture",
        "role_tokens": [{"encoder_id": 10 + i, "role_index": i} for i in range(6)],
        "entity_constant_classes": [{"encoder_id": 2, "semantic_term": "wd:Q3"}],
        "predicate_constant_classes": [{"encoder_id": 1, "semantic_term": "wd:P10"}],
        "per_slot": [{"class_ids": [0, 1, 11, 14] if i in (1, 4) else [0, 2, 10, 12, 13, 15],
                      "role_indices": [1, 4] if i in (1, 4) else [0, 2, 3, 5]} for i in range(6)]}
    encoder.output_vocab_payload = payload
    vocabulary = OutputVocabulary(payload, encoder)
    cid = "http://www.wikidata.org/entity/statement/P10-C"
    registry_raw = {cid: {"constraint_family": "single", "constraint_family_supported": True,
        "constraint_type_index": 0, "constrained_property": "P10", "param_predicates": [], "param_objects": []}}
    registry = prepare_registry(encoder, registry_raw)
    registry_path = tmp_path / "registry.parquet"
    pd.DataFrame({"registry_json": [json.dumps(registry_raw)]}).to_parquet(registry_path)
    raw = {"source_index": 0, "source_key": "fixture:1", "family": "single", "split": "train",
        "constraint_id": "iri:" + cid, "subject": "wd:Q1", "predicate": "wd:P10", "object": "wd:Q2",
        "other_subject": "wd:Q1", "other_predicate": "wd:P10", "other_object": "wd:Q3",
        "subject_predicates": ["wd:P10", "wd:P10"], "subject_objects": ["wd:Q2", "wd:Q3"],
        "object_predicates": [], "object_objects": [], "other_entity_predicates": [], "other_entity_objects": [],
        "described_owners": ["wd:Q1"], "local_constraint_ids": ["iri:" + cid],
        "add_subject": "", "add_predicate": "", "add_object": "",
        "del_subject": "wd:Q1", "del_predicate": "wd:P10", "del_object": "wd:Q2"}
    intern_record(encoder, raw)
    evaluator = CandidateConstraintEvaluator(str(registry_path), encoder=encoder,
        assume_complete=True, constraint_scope="local", use_encoded_ids=True, hierarchy_path=None,
        identity_contract={"registry_sha256": sha256_file(registry_path)})
    row = label_record(encode_record(raw, encoder, vocabulary, registry), evaluator)
    return row, evaluator, vocabulary


def test_acceptance_recomputes_a_valid_core_row(acceptance_fixture):
    row, evaluator, vocabulary = acceptance_fixture
    result = inspect_core_row(row, evaluator=evaluator, vocabulary=vocabulary)
    assert result["valid"], result
    assert all(result["checks"].values())


@pytest.mark.parametrize("mutation,failed_check", [
    ("no_op_history", "primary_post_satisfied"),
    ("pre_already_satisfied", "primary_pre_violated"),
    ("legal_wrong_role", "v1_exact_historical_grounding"),
    ("neural_unknown_output", "v1_all_slots_legal"),
    ("unresolved_historical_owner", "edit_fully_applicable"),
    ("partial_operation", "complete_operations"),
    ("forged_membership", "stored_core_membership_consistent"),
    ("wrong_factor_position", "stored_labels_consistent"),
    ("negative_factor_position", "stored_labels_consistent"),
])
def test_acceptance_rejects_adversarial_core_rows(acceptance_fixture, mutation, failed_check):
    original, evaluator, vocabulary = acceptance_fixture
    row = deepcopy(original)
    if mutation == "no_op_history":
        for name in ("subject", "predicate", "object"):
            row[f"historical_del_{name}"] = 0
    elif mutation == "pre_already_satisfied":
        row["other_object"] = row["object"]
        row["subject_predicates"] = [row["predicate"]]
        row["subject_objects"] = [row["object"]]
    elif mutation == "legal_wrong_role":
        row["del_object"] = 15
    elif mutation == "neural_unknown_output":
        row["del_object"] = vocabulary.encoder.unknown_feature_id
    elif mutation == "unresolved_historical_owner":
        row["historical_del_subject"] = vocabulary.encoder.encode("Q999", add_new=True)
    elif mutation == "partial_operation":
        row["historical_del_object"] = 0
    elif mutation == "forged_membership":
        row["core_eligible"] = False
    elif mutation == "wrong_factor_position":
        row["primary_factor_index"] = 1
    elif mutation == "negative_factor_position":
        row["primary_factor_index"] = -1
    result = inspect_core_row(row, evaluator=evaluator, vocabulary=vocabulary)
    assert not result["valid"]
    assert not result["checks"][failed_check], result
    assert result["checks"]["primary_recomputed"], "bad cached metadata must not replace independent evaluation"


def test_acceptance_scans_past_failed_rows(acceptance_fixture):
    row, evaluator, vocabulary = acceptance_fixture
    bad = {**row, "source_key": "fixture:bad", "del_object": vocabulary.encoder.unknown_feature_id}
    result = inspect_rows([row, bad, row], evaluator=evaluator, vocabulary=vocabulary)
    assert result["counts"]["rows"] == result["counts"]["primary_recomputed"] == 3
    assert result["counts"]["valid_rows"] == 2
    assert result["counts"]["failed_rows"] == 1
    assert result["failure_examples"][0]["source_key"] == "fixture:bad"


def test_split_scan_and_report_cover_every_row_group(acceptance_fixture, tmp_path):
    row, evaluator, vocabulary = acceptance_fixture
    path = tmp_path / "df_train.parquet"
    rows = [{**row, "source_index": index, "source_key": f"fixture:{index}"} for index in range(5)]
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    manifest = {"splits": {"train": {"rows": 5, "sha256": sha256_file(path)}}}
    context = AcceptanceContext(tmp_path, evaluator, vocabulary, {}, manifest)
    result = verify_core_split(context, "train", workers=2)
    assert result["status"] == "passed"
    assert result["counts"]["rows"] == result["counts"]["valid_rows"] == 5
    assert all(result["counts"][name] == 5 for name in CHECKS)
    report = persist_acceptance_report(context, result, report_path=tmp_path / "reports/acceptance.json")
    assert report["status"] == "partial"
    assert report["counts"]["rows"] == 5
    assert report["counts"]["failed_rows"] == 0
    assert json.loads((tmp_path / "identity_acceptance_tests.json").read_text()) == report
    with pytest.raises(ValueError, match="broader cohorts"):
        verify_core_split(context, "test_unexpressible")
    manifest["splits"]["train"]["sha256"] = "invalid"
    with pytest.raises(ValueError, match="checksum"):
        verify_core_split(context, "train")


def test_explicitly_missing_acceptance_dataset_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Requested acceptance dataset"):
        load_acceptance_context(tmp_path / "not-generated")


def test_load_acceptance_context_binds_generation_inputs(acceptance_fixture, tmp_path):
    _row, _evaluator, vocabulary = acceptance_fixture
    vocabulary.encoder.save(tmp_path / "globalintencoder.txt")
    (tmp_path / "target_vocabs.json").write_text(json.dumps(vocabulary.payload))
    hierarchy_path = tmp_path / "hierarchy.json"
    hierarchy = {"schema_version": 2, "parser_version": 2, "cache_schema_version": 2,
                 "cutoff": HIERARCHY_CUTOFF, "records": {}}
    hierarchy["content_sha256"] = canonical_sha256(hierarchy)
    hierarchy_path.write_text(json.dumps(hierarchy))
    registry_path = tmp_path / "registry.parquet"
    contract = {"validator_semantics_version": VALIDATOR_SEMANTICS_VERSION,
                "registry_sha256": sha256_file(registry_path),
                "semantic_interner_sha256": sha256_file(tmp_path / "globalintencoder.txt"),
                "output_vocabulary_sha256": sha256_file(tmp_path / "target_vocabs.json"),
                "hierarchy_sha256": sha256_file(hierarchy_path)}
    (tmp_path / "identity_contract.json").write_text(json.dumps(contract))
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"contract": {
        "identity": contract, "semantic_contracts": expected_semantic_contracts()}}))
    context = load_acceptance_context(tmp_path, registry_path=registry_path, hierarchy_path=hierarchy_path)
    assert context.vocabulary.fingerprint == vocabulary.fingerprint
    assert context.contract == contract
    (tmp_path / "target_vocabs.json").write_text("{}")
    with pytest.raises(ValueError, match="Output vocabulary checksum"):
        load_acceptance_context(tmp_path, registry_path=registry_path, hierarchy_path=hierarchy_path)


def _assert_actual_output_heads_cover_vocabulary(dataset, vocabulary):
    """Connect full-population slot legality to the production loader and heads.

    This demonstrates output capacity under some parameter values, never learned
    accuracy or proposal recall. One domain check covers all rows using it.
    """
    loaded = load_precomputed_target_vocabs(dataset, splits=("train", "val"))
    assert loaded is not None, "Training must load the persisted output vocabulary"
    entity_ids, predicate_ids = loaded
    assert set(entity_ids) == set(vocabulary.payload["entity_class_ids"])
    assert set(predicate_ids) == set(vocabulary.payload["predicate_class_ids"])
    for slot, allowed in enumerate(vocabulary.allowed):
        group = predicate_ids if slot in (1, 4) else entity_ids
        assert set(group) == set(allowed), f"Actual model head and V1 slot {slot} disagree"
        assert 0 in allowed
        assert vocabulary.encoder.unknown_feature_id not in allowed
        assert all(0 <= value < vocabulary.encoder.input_feature_count for value in allowed)

    for model_class in (RepairGIN, RepairGINFactorPressure):
        model = model_class(num_input_graph_nodes=vocabulary.encoder.input_feature_count,
            num_embedding_size=2, num_layers=1, hidden=4, head_hidden=4, dropout=0,
            use_edge_attributes=False, entity_class_ids=entity_ids,
            predicate_class_ids=predicate_ids, num_factor_types=0)
        model.eval()
        heads = (model.subject_add_head, model.predicate_add_head, model.object_add_head,
                 model.subject_del_head, model.predicate_del_head, model.object_del_head)
        with torch.no_grad():
            # Distinct slot offsets expose wrong ADD/DEL or S/P/O head wiring.
            for slot, head in enumerate(heads):
                ids = predicate_ids if slot in (1, 4) else entity_ids
                assert head.out_features == len(ids)
                assert head.bias is not None and head.bias.requires_grad
                head.weight.zero_()
                head.bias.copy_(torch.arange(len(ids), dtype=head.bias.dtype) + 10000 * slot)
            graph = Batch.from_data_list([Data(x=torch.tensor([0]),
                edge_index=torch.empty((2, 0), dtype=torch.long))])
            logits = model.forward_for_evaluation(graph)["edit_logits"][0]
            assert logits.shape == (6, max(*entity_ids, *predicate_ids) + 1)
            for slot, head in enumerate(heads):
                ids = predicate_ids if slot in (1, 4) else entity_ids
                torch.testing.assert_close(logits[slot, list(ids)], head.bias)
                excluded = torch.ones(model.num_target_ids, dtype=torch.bool)
                excluded[list(ids)] = False
                assert torch.all(logits[slot, excluded] == model._mask_fill_value)
                assert int(logits[slot].argmax()) in vocabulary.allowed[slot]


def _persist_fitted_fixture_vocabulary(acceptance_fixture, path):
    row, _evaluator, vocabulary = acceptance_fixture
    encoder = vocabulary.encoder
    raw = {name: encoder.decode(row[name]) for name in ROLE_NAMES}
    raw.update({name: encoder.decode(row[f"historical_{name}"])
                for name in ("add_subject", "add_predicate", "add_object", "del_subject", "del_predicate", "del_object")})
    raw.update(split="train", verified_fix=True)
    payload = fit_output_vocabulary([raw], encoder)
    (path / "target_vocabs.json").write_text(json.dumps(payload))
    return OutputVocabulary(payload, encoder)


def test_fitted_vocabulary_matches_actual_six_model_output_heads(acceptance_fixture, tmp_path):
    vocabulary = _persist_fitted_fixture_vocabulary(acceptance_fixture, tmp_path)
    _assert_actual_output_heads_cover_vocabulary(tmp_path, vocabulary)


def test_output_capacity_check_rejects_head_group_slot_mask_disagreement(acceptance_fixture, tmp_path):
    vocabulary = _persist_fitted_fixture_vocabulary(acceptance_fixture, tmp_path)
    vocabulary.payload["entity_class_ids"].remove(12)
    (tmp_path / "target_vocabs.json").write_text(json.dumps(vocabulary.payload))
    with pytest.raises(AssertionError, match="head and V1 slot"):
        _assert_actual_output_heads_cover_vocabulary(tmp_path, vocabulary)


def test_output_capacity_check_rejects_split_specific_training_domain(acceptance_fixture, tmp_path):
    vocabulary = _persist_fitted_fixture_vocabulary(acceptance_fixture, tmp_path)
    vocabulary.payload["per_split"] = {"train": {
        "entity_class_ids": [0, 10], "predicate_class_ids": vocabulary.payload["predicate_class_ids"]}}
    (tmp_path / "target_vocabs.json").write_text(json.dumps(vocabulary.payload))
    with pytest.raises(AssertionError):
        _assert_actual_output_heads_cover_vocabulary(tmp_path, vocabulary)


@pytest.fixture(scope="session")
def full_population_context():
    dataset = os.environ.get("IDENTITY_ACCEPTANCE_DATASET")
    if not dataset:
        pytest.skip("Set IDENTITY_ACCEPTANCE_DATASET to recompute every core train/val/test row")
    context = load_acceptance_context(dataset,
        registry_path=os.environ.get("IDENTITY_ACCEPTANCE_REGISTRY"),
        hierarchy_path=os.environ.get("IDENTITY_ACCEPTANCE_HIERARCHY"))
    _assert_actual_output_heads_cover_vocabulary(context.dataset, context.vocabulary)
    return context


@pytest.mark.parametrize("split", CORE_SPLITS)
def test_full_core_population_acceptance(full_population_context, split):
    context = full_population_context
    result = verify_core_split(context, split, workers=int(os.environ.get("IDENTITY_ACCEPTANCE_WORKERS", "4")))
    report_path = os.environ.get("IDENTITY_ACCEPTANCE_REPORT")
    persist_acceptance_report(context, result, report_path=Path(report_path) if report_path else None)
    assert result["counts"]["failed_rows"] == 0, json.dumps(result, indent=2)
    assert result["counts"]["rows"] > 0, f"{split} core is unexpectedly empty"
    assert all(result["counts"][name] == result["counts"]["rows"] for name in CHECKS)
