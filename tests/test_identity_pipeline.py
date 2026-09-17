from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modules.constraint_checkers import ValidationOutcome
from modules.evidence_state import build_pre_state
from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SLOT_NAMES
from modules.identity_pipeline import encode_record, intern_record, label_record, prepare_registry
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.semantic_identity import ROLE_NAMES, canonical_term


@pytest.fixture
def bridge(tmp_path):
    features = {"": 0, "P7": 1, "P8": 2, "Q9": 3,
                **{role: 10 + i for i, role in enumerate(ROLE_NAMES)}, "unknown": 20,
                "http://www.wikidata.org/entity/statement/P7-C": 21,
                "constraint_factor::http://www.wikidata.org/entity/statement/P7-C": 22}
    encoder = IdentityEncoder(features)
    entity_roles, predicate_roles = [0, 2, 3, 5], [1, 4]
    vocab_payload = {"fingerprint": "fixture-v1", "role_tokens": [
        {"encoder_id": 10+i, "role_index": i} for i in range(6)],
        "entity_constant_classes": [{"encoder_id": 3, "semantic_term": "wd:Q9"}],
        "predicate_constant_classes": [{"encoder_id": 1, "semantic_term": "wd:P7"}, {"encoder_id": 2, "semantic_term": "wd:P8"}],
        "per_slot": [{"class_ids": [0, 1, 2, 11, 14] if i in (1,4) else [0, 3, 10, 12, 13, 15],
                      "role_indices": predicate_roles if i in (1,4) else entity_roles} for i in range(6)]}
    encoder.output_vocab_payload = vocab_payload
    vocab = OutputVocabulary(vocab_payload, encoder)

    def construct(family="symmetric", *, extra_features=(), described=True, rename=None):
        for item in extra_features:
            sid = encoder.encode(item, add_new=True)
            encoder._features[canonical_term(item)] = 3
        entry = {"constraint_family": family, "constraint_family_supported": True,
                 "constraint_type_index": 0, "constrained_property": "P7",
                 "param_predicates": [], "param_objects": []}
        raw_registry = {"http://www.wikidata.org/entity/statement/P7-C": entry}
        registry = prepare_registry(encoder, raw_registry)
        registry_path = tmp_path / "registry.parquet"
        pd.DataFrame({"registry_json": [json.dumps(raw_registry)]}).to_parquet(registry_path)
        a, b = rename or ("wd:Q100001", "wd:Q100002")
        raw = dict(source_index=0, source_key="fixture:1", family=family,
                   constraint_id="iri:http://www.wikidata.org/entity/statement/P7-C",
                   subject=a, predicate="wd:P7", object=b,
                   other_subject="", other_predicate="", other_object="",
                   subject_predicates=["wd:P7"], subject_objects=[b],
                   object_predicates=[], object_objects=[], other_entity_predicates=[], other_entity_objects=[],
                   described_owners=[a,b] if described else [a],
                   local_constraint_ids=["iri:http://www.wikidata.org/entity/statement/P7-C"],
                   add_subject=b, add_predicate="wd:P7", add_object=a,
                   del_subject="", del_predicate="", del_object="")
        if family == "single":
            raw.update(other_subject=a, other_predicate="wd:P7", other_object="wd:Q100003",
                       add_subject="",add_predicate="",add_object="",del_subject=a,del_predicate="wd:P7",del_object=b)
        intern_record(encoder, raw)
        row = encode_record(raw, encoder, vocab, registry)
        evaluator = CandidateConstraintEvaluator(str(registry_path), encoder=encoder, assume_complete=True,
                                                  constraint_scope="local", use_encoded_ids=True, hierarchy_path=None,
                                                  identity_contract={"registry_sha256": __import__("hashlib").sha256(registry_path.read_bytes()).hexdigest()})
        return encoder, vocab, registry, row, evaluator
    return construct


def graph_module():
    spec = importlib.util.spec_from_file_location("identity_graph", ROOT / "src/06_graph.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rare_symmetric_endpoints_and_role_constant_grounding(bridge):
    enc, vocab, registry, row, evaluator = bridge()
    assert row["subject"] != row["object"]
    assert enc.feature_id(row["subject"]) == enc.feature_id(row["object"]) == 20
    raw = SimpleNamespace(**row)
    historical = evaluator.evaluate_historical(raw)
    assert historical["pre_outcomes"] == ["violated"]
    assert historical["post_outcomes"] == ["satisfied"]
    slots = [row[name] for name in SLOT_NAMES]
    roles = evaluator.evaluate_full(raw, candidate_slots=slots)
    assert roles["resolved_add"] == (row["object"], row["predicate"], row["subject"])
    assert roles["post_outcomes"] == historical["post_outcomes"]
    slots[1] = 1  # The retained concrete P7 equals the raw predicate role.
    assert evaluator.evaluate_full(raw, candidate_slots=slots)["resolved_add"] == roles["resolved_add"]


def test_graph_identity_features_and_batching(bridge):
    from modules.identity_graph_audit import audit_identity_graph
    enc, vocab, registry, row, evaluator = bridge()
    row = label_record(row, evaluator)
    build = graph_module().create_graph
    graph = build(row, None, enc, registry, encoding="node_id", include_debug_fields=False)
    audit_identity_graph(row, graph, enc, registry, "factorized")
    focus_nodes = graph.edge_index[:, :2]
    assert focus_nodes[0, 0] != focus_nodes[1, 1]
    assert graph.x[focus_nodes[0, 0]] == graph.x[focus_nodes[1, 1]] == 20
    assert graph.factor_checkable_pre.tolist() == [True]
    assert graph.factor_satisfied_pre.tolist() == [0]
    assert graph.factor_satisfied_post_gold.tolist() == [1]
    batch = Batch.from_data_list([graph, graph])
    assert batch.factor_node_index[1] == graph.factor_node_index[0] + graph.num_nodes
    assert batch.factor_constraint_ids.tolist() == graph.factor_constraint_ids.tolist() * 2
    assert batch.y.shape == (2, 6)
    edge_count = graph.edge_attr_non_flattened.numel()
    assert torch.equal(batch.edge_attr_non_flattened[edge_count:], graph.edge_attr_non_flattened + graph.num_nodes)


def test_renaming_and_feature_threshold_do_not_change_semantics_or_topology(bridge):
    first = bridge()
    second = bridge(extra_features=["Q200001", "Q200002"], rename=("wd:Q200001", "wd:Q200002"))
    graphs = []
    for enc, vocab, registry, row, evaluator in (first,second):
        labeled = label_record(row, evaluator)
        assert (labeled["primary_pre_outcome"],labeled["primary_post_outcome"]) == ("violated", "satisfied")
        graphs.append(graph_module().create_graph(labeled,None,enc,registry,encoding="node_id",include_debug_fields=False))
    assert torch.equal(graphs[0].edge_index, graphs[1].edge_index)


def test_unknown_feature_and_missing_role_remain_uncertain_requests(bridge):
    enc, vocab, registry, row, evaluator = bridge()
    raw = SimpleNamespace(**row)
    for slots in ([20,20,20,0,0,0], [13,11,10,0,0,0]):
        detail = evaluator.evaluate_full(raw, candidate_slots=slots)
        assert not detail["edit_applicable"]
        assert len(detail["unresolved_edits"]) == 1
        assert detail["resolved_add"] is None
        assert detail["post_outcomes"] == ["unknown"]
        assert detail["raw_candidate_slots"] == slots


def test_known_identity_without_outgoing_evidence_is_not_represented(bridge):
    enc, vocab, registry, row, evaluator = bridge(described=False)
    pre, _ = build_pre_state(SimpleNamespace(**row), assume_complete=True, cast_int=True)
    assert not pre.entity_in_scope(row["object"])
    detail = evaluator.evaluate_historical(SimpleNamespace(**row))
    assert detail["pre_outcomes"] == ["unknown"]
    assert not detail["edit_applicable"]


def test_cardinality_preserves_rare_values_and_candidate_isolation(bridge):
    enc, vocab, registry, row, evaluator = bridge("single")
    raw = SimpleNamespace(**row)
    assert row["object"] != row["other_object"]
    gold = [row[name] for name in SLOT_NAMES]
    results = evaluator.evaluate_candidates(raw, candidates=[gold, [0]*6, gold])
    assert [r["post_outcomes"] for r in results] == [["satisfied"], ["violated"], ["satisfied"]]
    assert all(r["pre_outcomes"] == ["violated"] for r in results)


def test_semantic_fidelity_and_final_metrics_keep_unknown_in_denominator(bridge):
    from modules.identity_metrics import semantic_fidelity
    from modules.repair_eval import evaluate_paper_metric_instance
    enc, vocab, registry, row, evaluator = bridge()
    raw = SimpleNamespace(**row)
    slots = [row[name] for name in SLOT_NAMES]
    slots[1] = 1
    fidelity = semantic_fidelity(raw, slots, vocab)
    assert fidelity["exact_semantic_action"]
    assert fidelity["actions"]["add"] == {"tp": 1, "fp": 0, "fn": 0}
    partial = [row["add_subject"], 0, row["add_object"], 0, 0, 0]
    fidelity = semantic_fidelity(raw, partial, vocab)
    assert not fidelity["exact_semantic_action"]
    assert fidelity["actions"]["add"] == {"tp": 0, "fp": 1, "fn": 1}
    detail = evaluator.evaluate_full(raw, candidate_slots=partial)
    metrics = evaluate_paper_metric_instance(row=raw,evaluator=evaluator,candidate_slots=partial,
                                            constraint_type="symmetric",row_index=0,none_class=0)
    assert detail["post_outcomes"] == ["unknown"]
    assert metrics["events"]["pfr"] == {"numerator": 0, "denominator": 1}
    assert metrics["historical_stratum"] == "historical_fix"


def test_compressed_identity_graphs_stream_without_merging_nodes(bridge, tmp_path):
    import gzip
    import io
    from modules.training_utils import load_graph_dataset
    enc, vocab, registry, row, evaluator = bridge()
    labeled = label_record(row, evaluator)
    graph = graph_module().create_graph(labeled,None,enc,registry,encoding="node_id",include_debug_fields=False)
    payload = io.BytesIO()
    torch.save([graph, graph.clone()], payload)
    (tmp_path / "train_graph-node_id-shard000000.pt.gz").write_bytes(gzip.compress(payload.getvalue(), mtime=0))
    restored = list(load_graph_dataset(tmp_path / "train_graph-node_id.pkl"))
    assert len(restored) == 2
    assert [g.context_index for g in restored] == [0, 1]
    assert all(torch.equal(g.edge_index, graph.edge_index) for g in restored)
    assert all(torch.equal(g.factor_constraint_ids, graph.factor_constraint_ids) for g in restored)


def test_base_preservation_requires_evidence_and_respects_operation_order(bridge):
    from modules.repair_eval import evaluate_paper_metric_instance
    enc, vocab, registry, row, evaluator = bridge()
    raw = SimpleNamespace(**row)
    partial_delete = [0, 0, 0, 10, 11, 0]
    detail = evaluator.evaluate_full(raw, candidate_slots=partial_delete)
    assert detail["focus_preservation_outcome"] == "unknown"
    assert detail["focus_preserved"] == detail["focus_deleted"] == 0
    metric = evaluate_paper_metric_instance(row=raw, evaluator=evaluator, candidate_slots=partial_delete,
                                            constraint_type="symmetric", row_index=0, none_class=0)
    assert metric["events"]["base_deletion_rate"] == {"numerator": 0, "denominator": 1}
    reinsert = [10, 11, 12, 10, 11, 0]
    detail = evaluator.evaluate_full(raw, candidate_slots=reinsert)
    assert detail["focus_preservation_outcome"] == "preserved"
    assert detail["focus_preserved"] == 1


def test_predicate_occurrences_do_not_capture_property_term_nodes():
    from modules.data_encoders import GlobalToLocalNodeMap
    mapping = GlobalToLocalNodeMap()
    occurrence = mapping.store(10, 7, force_create=True)
    term = mapping.store(10, 7)
    second_occurrence = mapping.store(10, 7, force_create=True)
    assert len({occurrence, term, second_occurrence}) == 3
    assert mapping.store(10, 7) == term


def test_true_role_aliases_share_description_and_term_node(bridge):
    from modules.identity_graph_audit import audit_identity_graph
    enc, vocab, registry, row, evaluator = bridge(rename=("wd:Q100001", "wd:Q100001"))
    row["object_predicates"] = list(row["subject_predicates"])
    row["object_objects"] = list(row["subject_objects"])
    row = label_record(row, evaluator)
    graph = graph_module().create_graph(row, None, enc, registry, encoding="node_id", include_debug_fields=False)
    counts = audit_identity_graph(row, graph, enc, registry, "factorized")
    assert counts["fact_triples"] == 2  # Focus occurrence plus one owner description.
    assert graph.edge_index[0, 0] == graph.edge_index[1, 1]
    broken = graph.clone()
    broken.edge_index[1, 1] = broken.edge_index[1, 0]
    with pytest.raises(AssertionError):
        audit_identity_graph(row, broken, enc, registry, "factorized")


def test_heuristic_candidates_ground_pre_state_terms_to_frozen_outputs(bridge):
    from modules.candidates import CandidateConfig, build_candidates
    from modules.repair_eval import ConstraintRepairHeuristics, ViolationContext
    enc, vocab, registry, row, evaluator = bridge()
    placeholders = {name: enc.encode(name, add_new=False) for name in ROLE_NAMES}
    heuristics = ConstraintRepairHeuristics(encoder=enc, placeholder_ids=placeholders, none_class=0)
    context = ViolationContext(**{name: row[name] for name in
        ("constraint_type", "constraint_id", *ROLE_NAMES, "constraint_predicates", "constraint_objects")})
    logits = torch.full((6, enc.input_feature_count), float("-inf"))
    for slot, allowed in enumerate(vocab.allowed):
        logits[slot, list(allowed)] = 0
    candidates, gold_index = build_candidates(context=context, heuristics=heuristics,
        proposal_logits=logits, cfg=CandidateConfig(include_gold=False), placeholder_ids=set(placeholders.values()),
        num_target_ids=enc.input_feature_count)
    assert gold_index is None
    assert all(value in vocab.allowed[slot] for candidate in candidates for slot, value in enumerate(candidate))
    assert (0, 0, 0, 10, 11, 12) in candidates
    assert (12, 11, 10, 0, 0, 0) in candidates
    for candidate in candidates:
        assert evaluator.evaluate_full(SimpleNamespace(**row), candidate_slots=candidate)["raw_candidate_slots"] == list(candidate)


@pytest.mark.parametrize("pressure", [False, True])
def test_model_forward_uses_feature_table_and_ignores_unexpressible_gold(bridge, pressure):
    from modules.models import RepairGIN, RepairGINFactorPressure
    enc, vocab, registry, row, evaluator = bridge()
    row = label_record(row, evaluator)
    graph = graph_module().create_graph(row, None, enc, registry, encoding="node_id", include_debug_fields=False)
    model_class = RepairGINFactorPressure if pressure else RepairGIN
    model = model_class(num_input_graph_nodes=enc.input_feature_count, num_embedding_size=8, num_layers=2,
        hidden=8, head_hidden=8, dropout=0, use_node_embeddings=True, use_edge_attributes=True,
        entity_class_ids=sorted(vocab.allowed[0]), predicate_class_ids=sorted(vocab.allowed[1]), num_factor_types=1,
        use_role_embeddings=True, num_role_types=8, factor_executor_impl="per_type_grouped_v2",
        active_factor_type_ids=(0,), gold_edit_embedding_mode="compact",
        **({"pressure_enabled": True} if pressure else {}))
    model.eval()
    assert model.node_embeddings.num_embeddings == enc.input_feature_count
    assert model.node_embeddings.weight.requires_grad
    assert model.node_embeddings.padding_idx != enc.unknown_feature_id
    with torch.no_grad():
        first = model.forward_for_evaluation(Batch.from_data_list([graph]))
        graph.y[:] = -1
        second = model.forward_for_evaluation(Batch.from_data_list([graph]))
        different = graph.clone()
        different.x = (different.x + 1) % enc.input_feature_count
        alone = model.forward_for_evaluation(Batch.from_data_list([different]))
        batched = model.forward_for_evaluation(Batch.from_data_list([graph, different]))
    assert torch.equal(first["edit_logits"], second["edit_logits"])
    assert second["factor_logits_post_gold"] is None
    assert torch.allclose(alone["edit_logits"][0], batched["edit_logits"][1], atol=1e-6)
    prediction = second["edit_logits"].argmax(dim=-1)[0].tolist()
    assert all(value in vocab.allowed[slot] for slot, value in enumerate(prediction))


def test_reranker_prediction_artifacts_preserve_partial_slots_and_replay(bridge, tmp_path):
    import hashlib
    from modules.evaluation_artifacts import load_and_validate_predictions
    enc, vocab, registry, row, evaluator = bridge()
    row = label_record(row, evaluator)
    enc.save(tmp_path / "globalintencoder.txt")
    (tmp_path / "identity_contract.json").write_text(json.dumps({"representation_version": 1,
        "registry_sha256": evaluator.registry_identity["sha256"],
        "semantic_interner_sha256": hashlib.sha256((tmp_path / "globalintencoder.txt").read_bytes()).hexdigest()}))
    dataset = tmp_path / "df_test_verified.parquet"
    pd.DataFrame([row]).to_parquet(dataset)
    spec = importlib.util.spec_from_file_location("identity_reranker_persistence", ROOT / "src/08_train_reranker.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    predictions = [{"add": [12, 0, 10], "del": [0, 0, 0]}]
    loaded_rows = module._load_parquet_rows(tmp_path, "test_verified")
    path = module._persist_identity_predictions(predictions, loaded_rows, evaluator,
        output_dir=tmp_path / "predictions/test_verified", dataset_path=dataset,
        graph_path=tmp_path / "test_graph.pkl", config_path=None, checkpoint_path=None, dataset_variant="fixture",
        split="test_verified")
    slots, _ = load_and_validate_predictions(path, rows=[SimpleNamespace(**row)], dataset_path=dataset,
        graph_paths=[], dataset_variant="fixture", hierarchy_identity=evaluator.hierarchy_identity,
        split="test_verified", registry_path=evaluator.registry_path)
    assert slots.tolist() == [[12, 0, 10, 0, 0, 0]]
    frame = pd.read_parquet(path)
    assert frame.iloc[0]["grounding_statuses"].tolist() == ["role", "absent", "role", "absent", "absent", "absent"]
    assert frame.iloc[0]["historical_stratum"] == "historical_fix"


def test_rule_baseline_cannot_emit_semantic_ids_outside_v1(bridge):
    from modules.baselines import AddMirrorBaseline, BaselineAdapter
    enc, vocab, registry, row, evaluator = bridge()
    row["constraint_type"] = "inverse"
    graph = graph_module().create_graph(label_record(row, evaluator), None, enc, registry,
        encoding="node_id", include_debug_fields=False)
    graph.raw_role_ids = torch.tensor([row[name] for name in ROLE_NAMES])
    rare_property = enc.encode("wd:P987654321", add_new=True)
    baseline = AddMirrorBaseline(enc.input_feature_count, inverse_by_constraint={row["constraint_id"]: rare_property},
        placeholders={name: enc.encode(name) for name in ROLE_NAMES})
    model = BaselineAdapter(baseline)
    model.output_vocabulary = vocab
    assert model.forward_for_evaluation(Batch.from_data_list([graph])).argmax(-1).tolist() == [[0]*6]
