from __future__ import annotations

import json
from types import SimpleNamespace

from modules.constraint_checkers import parse_constraint_instance, evaluate_constraint_outcome
from modules.evidence_state import build_pre_state, apply_evidence_edits
from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SLOT_NAMES
from modules.identity_vocabulary import fit_output_vocabulary
from modules.semantic_identity import DELETE, ROLE_NAMES, SemanticEncoder, parse_raw_record


def test_raw_blank_value_has_one_identity_across_description_role_and_deletion():
    fields = ["http://www.wikidata.org/entity/statement/P7-C", "revision", "Q1", "P7", "_:same",
              "", "", "", "separator", "Q1", "P7", "_:same", DELETE,
              json.dumps({"type": "entity", "id": "Q1", "facts": {"P7": ["_:same"]}})]
    parsed = parse_raw_record(fields, source_key="file:1")
    value = parsed.roles[2]
    assert parsed.facts_by_owner[parsed.roles[0]] == [(parsed.roles[1], value)]
    assert parsed.deletions[0].object == value
    assert parse_raw_record(fields, source_key="file:2").roles[2] != value
    encoder = SemanticEncoder()
    s, p, o = map(encoder.encode, parsed.roles[:3])
    row = SimpleNamespace(subject=s, predicate=p, object=o, other_subject=0, other_predicate=0, other_object=0,
        described_owners=[s], subject_predicates=[p], subject_objects=[o],
        object_predicates=[], object_objects=[], other_entity_predicates=[], other_entity_objects=[])
    state, local = build_pre_state(row, assume_complete=True, cast_int=True)
    assert state.values_for(s, p) == {o}
    constraint = parse_constraint_instance(constraint_id=1, constraint_type="single", constraint_type_id=0,
        constrained_property_raw="P7", param_predicates_raw=[], param_objects_raw=[], resolve_id=encoder.encode)
    assert evaluate_constraint_outcome(state, constraint).value == "satisfied"
    # A deletion cannot leave a separately scoped copy of the same raw fact.
    edited, _ = apply_evidence_edits(state, p_local=local, delete=(s, p, o), add=None)
    assert not edited.values_for(s, p)


def test_vocabulary_fit_uses_only_verified_training_with_fixed_feature_eligibility():
    features = {"": 0, "P7": 1, "Q8": 2, "Q9": 3, "Q10": 4,
                **{role: 10 + i for i, role in enumerate(ROLE_NAMES)}, "unknown": 20}
    encoder = IdentityEncoder(features)
    encoder.encode("Q999999", add_new=True)  # Semantic presence cannot make a concrete output eligible.
    roles = dict(zip(ROLE_NAMES, ("wd:Q1", "wd:P7", "wd:Q2", "", "", "")))
    def row(obj, split="train", verified=True):
        return {**roles, "split": split, "verified_fix": verified,
                **dict(zip(SLOT_NAMES, ("wd:Q1", "wd:P7", obj, "", "", "")))}
    fitted = fit_output_vocabulary([row("wd:Q8"), row("wd:Q9", "test"),
                                   row("wd:Q10", verified=False), row("wd:Q999999")], encoder)
    assert fitted["fit_rows"] == 2
    assert fitted["entity_terms"] == ["wd:Q8"]
    assert fitted["predicate_terms"] == []  # P7 is represented through the raw predicate role.
    assert fitted["entity_role_indices"] == [0]
    assert fitted["predicate_role_indices"] == [1]
    assert fitted["fit_slot_counts"]["unrepresentable"] == 1
    vocabulary = OutputVocabulary(fitted, encoder)
    reference = vocabulary.encode_historical(["wd:Q1", "wd:P7", "wd:Q8", "", "", ""], list(roles.values()))
    assert all(value is not None for value in reference)
