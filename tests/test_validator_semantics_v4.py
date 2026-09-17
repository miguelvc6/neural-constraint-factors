from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from modules.class_hierarchy import ClassHierarchy
from modules.constraint_checkers import (
    EvidenceState,
    ValidationOutcome as O,
    evaluate_constraint_outcome,
    make_term_kind_resolver,
    parse_constraint_instance,
    semantic_term_kind,
)
from modules.evidence_state import apply_evidence_edits
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.semantic_identity import SemanticEncoder


ENCODER = SemanticEncoder()
ID = ENCODER.encode


def definition(family, params=()):
    return parse_constraint_instance(
        constraint_id=ID("P10-C"), constraint_type=family, constraint_type_id=0,
        constrained_property_raw="P10",
        param_predicates_raw=[p for p, _ in params],
        param_objects_raw=[o for _, o in params], resolve_id=ID,
        p31_predicate=ID("P31"), p279_predicate=ID("P279"),
    )


def evidence(facts, *, subject="Q1", obj="Q5", complete=True):
    encoded = {ID(s): {ID(p): {ID(o) for o in objects} for p, objects in predicates.items()}
               for s, predicates in facts.items()}
    return EvidenceState(
        facts_by_entity=encoded,
        predicates_present={s: set(predicates) for s, predicates in encoded.items()},
        assume_complete=complete, missing_edits=set(),
        focus_subject=ID(subject), focus_predicate=ID("P10"), focus_object=ID(obj),
        other_subject=0, other_predicate=0, other_object=0,
        term_kind=make_term_kind_resolver(ENCODER.decode),
    )


@pytest.mark.parametrize("family", ["type", "valueType"])
@pytest.mark.parametrize("selector", ["Q21514624", "Q30208840"])
def test_subclass_requires_an_edge_even_when_checked_entity_is_allowed(family, selector):
    state = evidence({"Q5": {"P10": {"Q5"}}}, subject="Q5")
    constraint = definition(family, [("P2308", "Q5"), ("P2309", selector)])
    hierarchy = ClassHierarchy(parents={}, complete={})
    assert evaluate_constraint_outcome(state, constraint, hierarchy=hierarchy) == O.VIOLATED
    assert evaluate_constraint_outcome(replace(state, assume_complete=False), constraint,
                                       hierarchy=hierarchy) == O.UNKNOWN


@pytest.mark.parametrize("selector", ["Q21503252", "Q30208840"])
def test_instance_first_edge_still_allows_reflexive_class_continuation(selector):
    state = evidence({"Q1": {"P10": {"Q5"}, "P31": {"Q5"}}})
    constraint = definition("type", [("P2308", "Q5"), ("P2309", selector)])
    assert evaluate_constraint_outcome(state, constraint, hierarchy=ClassHierarchy(
        parents={}, complete={})) == O.SATISFIED


def test_subclass_accepts_positive_cycle_but_not_deleted_background_self_edge():
    q5, q6, p279 = ID("Q5"), ID("Q6"), ID("P279")
    hierarchy = ClassHierarchy(parents={q5: {q5}, q6: {q5}}, complete={q5: True, q6: True})
    constraint = definition("type", [("P2308", "Q5"), ("P2309", "Q21514624")])
    pre = evidence({"Q5": {"P10": {"Q5"}, "P279": {"Q5"}}}, subject="Q5")
    assert evaluate_constraint_outcome(pre, constraint, hierarchy=hierarchy) == O.SATISFIED
    deleted, _ = apply_evidence_edits(pre, p_local={ID("P10"), p279}, delete=(q5, p279, q5), add=None)
    assert evaluate_constraint_outcome(deleted, constraint, hierarchy=hierarchy) == O.VIOLATED
    alternate, _ = apply_evidence_edits(pre, p_local={ID("P10"), p279},
                                      delete=(q5, p279, q5), add=(q5, p279, q6))
    assert evaluate_constraint_outcome(alternate, constraint, hierarchy=hierarchy) == O.SATISFIED
    restored, _ = apply_evidence_edits(pre, p_local={ID("P10"), p279},
                                     delete=(q5, p279, q5), add=(q5, p279, q5))
    assert evaluate_constraint_outcome(restored, constraint, hierarchy=hierarchy) == O.SATISFIED


@pytest.mark.parametrize("family", ["inverse", "symmetric", "valueRequiresStatement", "valueType"])
@pytest.mark.parametrize("target,expected", [
    ('lit:"literal"', O.VIOLATED), ("iri:https://example.org/value", O.VIOLATED),
    ("wd:Q5", O.UNKNOWN), ("bnode:record:opaque", O.UNKNOWN),
    ("special:record:novalue", O.UNKNOWN),
])
def test_known_nonentity_is_violated_while_missing_or_opaque_evidence_is_unknown(family, target, expected):
    params = [("P2306", "P20")] if family in {"inverse", "valueRequiresStatement"} else []
    if family == "valueType":
        params = [("P2308", "Q5"), ("P2309", "Q21503252")]
    state = evidence({"Q1": {"P10": {target}}}, obj=target)
    constraint = definition(family, params)
    assert evaluate_constraint_outcome(state, constraint) == expected
    unchanged, _ = apply_evidence_edits(state, p_local={ID("P10")}, delete=None, add=None)
    assert evaluate_constraint_outcome(unchanged, constraint) == expected
    removed, _ = apply_evidence_edits(state, p_local={ID("P10")},
                                    delete=(ID("Q1"), ID("P10"), ID(target)), add=None)
    assert evaluate_constraint_outcome(removed, constraint) == O.SATISFIED


def test_legacy_opaque_ids_remain_unknown_without_term_metadata():
    state = evidence({"Q1": {"P10": {'lit:"literal"'}}}, obj='lit:"literal"')
    assert evaluate_constraint_outcome(replace(state, term_kind=None), definition("symmetric")) == O.UNKNOWN
    assert make_term_kind_resolver({}.get)(123) is None


@pytest.mark.parametrize("raw,expected", [
    ("<https://www.wikidata.org/entity/Q5>", "entity"),
    ("^<http://www.wikidata.org/entity/Q5>", "entity"),
    ("https://www.wikidata.org/prop/direct/P10", "entity"),
    ('"five"@en', "literal"), ("<https://example.org/value>", "iri"),
    ("somevalue", None), ("unknown", None),
])
def test_raw_term_kind_aliases_are_conservative(raw, expected):
    assert semantic_term_kind(raw) == expected


@pytest.mark.parametrize("scopes,valid", [
    ([], True), (["Q46466787"], True), (["Q46466787", "Q46466783"], True),
    (["Q46466787", "Q46466805"], True), (["Q46466787", "Q46466783", "Q46466805"], True),
    (["Q46466783"], False), (["Q46466805"], False),
    (["Q54828448"], False), (["Q46466787", "Q54828448"], False),
])
def test_scope_intersection_uses_constraint_scope_vocabulary(scopes, valid):
    assert definition("single", [("P4680", scope) for scope in scopes]).definition_valid is valid


def test_property_entity_exception_does_not_invalidate_other_anchors():
    constraint = definition("single", [("P2303", "P999")])
    assert constraint.definition_valid
    assert constraint.exceptions == frozenset({ID("P999")})
    regular = evidence({"Q1": {"P10": {"Q5"}}})
    assert evaluate_constraint_outcome(regular, constraint) == O.SATISFIED
    exempt = evidence({"P999": {"P10": {"Q5", "Q6"}}}, subject="P999")
    assert evaluate_constraint_outcome(exempt, constraint) == O.UNKNOWN


def test_labeler_and_candidate_evaluation_share_term_kind_semantics(tmp_path: Path):
    entry = {"constraint_family": "symmetric", "constraint_family_supported": True,
             "constraint_type_index": 0, "constrained_property": "P10",
             "param_predicates": [], "param_objects": []}
    registry_path = tmp_path / "registry.parquet"
    pd.DataFrame({"registry_json": [json.dumps({"P10-C": entry})]}).to_parquet(registry_path)
    row = dict(constraint_id=ID("P10-C"), constraint_type="symmetric", subject=ID("Q1"),
               predicate=ID("P10"), object=ID('lit:"literal"'),
               other_subject=0, other_predicate=0, other_object=0,
               subject_predicates=[], subject_objects=[], object_predicates=[], object_objects=[],
               other_entity_predicates=[], other_entity_objects=[],
               local_constraint_ids=[ID("P10-C")], local_constraint_ids_focus=[ID("P10-C")],
               add_subject=0, add_predicate=0, add_object=0,
               del_subject=ID("Q1"), del_predicate=ID("P10"), del_object=ID('lit:"literal"'))
    spec = importlib.util.spec_from_file_location("datatype_labeler", Path(__file__).parents[1] / "src/05_constraint_labeler.py")
    assert spec is not None and spec.loader is not None
    labeler = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = labeler
    spec.loader.exec_module(labeler)
    registry = labeler._resolve_registry_mapping(labeler._load_registry(registry_path), encoder=ENCODER, use_encoded_ids=True)
    frame, _, _ = labeler._process_dataframe(pd.DataFrame([row]), registry, encoder=ENCODER,
                                            assume_complete=True, use_encoded_ids=True,
                                            constraint_scope="local", factor_family_policy="supported_only")
    evaluator = CandidateConstraintEvaluator(str(registry_path), encoder=ENCODER, assume_complete=True,
                                             constraint_scope="local", use_encoded_ids=True, hierarchy_path=None)
    detail = evaluator.evaluate_full(SimpleNamespace(**row), candidate_slots=(0, 0, 0,
                                     row["del_subject"], row["del_predicate"], row["del_object"]))
    assert list(frame.iloc[0].factor_outcome_pre) == detail["pre_outcomes"] == ["violated"]
    assert list(frame.iloc[0].factor_outcome_post_gold) == detail["post_outcomes"] == ["satisfied"]
