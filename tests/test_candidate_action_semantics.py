from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from modules.candidates import (
    CandidateConfig,
    CandidateCoverage,
    _ranked_pairs,
    _topk_triples_from_logits,
    build_candidates,
    candidate_action,
)
from modules.models import RepairGIN
from modules.repair_eval import CandidateRepairs, ViolationContext


class _NoHeuristics:
    def candidates_for(self, _context):
        return CandidateRepairs()


class _UnreadableGold:
    @property
    def y(self):
        raise AssertionError("Inference read the historical action")


def _context():
    return ViolationContext(
        constraint_type="single", constraint_id=1,
        subject=1, predicate=2, object=3,
        other_subject=0, other_predicate=0, other_object=0,
        constraint_predicates=(), constraint_objects=(),
    )


def _build(cfg, logits=None, **kwargs):
    if logits is None:
        logits = torch.full((6, 12), -10.0)
        for slot, value in enumerate((1, 2, 4, 1, 2, 3)):
            logits[slot, value] = 10.0
    return build_candidates(
        context=_context(), heuristics=_NoHeuristics(),
        proposal_logits=logits, cfg=cfg, placeholder_ids=set(),
        num_target_ids=logits.size(-1), **kwargs,
    )


def test_paired_replacement_available_without_reading_or_injecting_gold():
    cfg = CandidateConfig(include_gold=False, topk_candidates=1, topk_per_slot=1)
    candidates, index = _build(cfg, graph=_UnreadableGold())
    paired = (1, 2, 4, 1, 2, 3)
    assert index is None
    assert paired in candidates
    assert {candidate_action(candidate) for candidate in candidates} == {"add_only", "delete_only", "paired"}
    training_candidates, index = _build(replace(cfg, include_gold=True), gold_slots=paired)
    assert training_candidates == candidates
    assert training_candidates[index] == paired


@pytest.mark.parametrize("target", [(1, 2, 4, 0, 0, 0), (0, 0, 0, 1, 2, 3), (1, 2, 4, 1, 2, 3)])
def test_all_complete_action_shapes_are_structurally_reachable_with_oracle_logits(target):
    # This is a capacity diagnostic, not measured proposal recall: setting six
    # maxima from the target deliberately provides an ideal proposal oracle.
    logits = torch.full((6, 12), -10.0)
    for slot, value in enumerate(target):
        logits[slot, value] = 10.0
    candidates, index = _build(
        CandidateConfig(include_gold=False, topk_candidates=1, topk_per_slot=1, max_candidates_total=3),
        logits=logits, graph=_UnreadableGold(),
    )
    assert index is None
    assert target in candidates


def test_shared_cap_deduplication_and_bounded_gold_injection():
    cfg = CandidateConfig(include_gold=False, max_candidates_total=8)
    adds = [(1, 2, value) for value in range(3, 11)]
    deletes = [(1, 2, value) for value in range(3, 11)]
    kwargs = dict(precomputed_add_topk=adds + adds, precomputed_del_topk=deletes + deletes)
    candidates, _ = _build(cfg, **kwargs)
    assert len(candidates) == len(set(candidates)) == 8
    assert [candidate_action(candidate) for candidate in candidates[:3]] == ["add_only", "delete_only", "paired"]
    for gold in ((11, 2, 1, 0, 0, 0), candidates[2]):
        training, index = _build(replace(cfg, include_gold=True), gold_slots=gold, **kwargs)
        assert len(training) == len(set(training)) == 8
        assert training[index] == gold
        assert training[:-1] == candidates[:-1]


def test_paired_search_matches_top_scored_cartesian_product():
    logits = torch.randn((6, 12), generator=torch.Generator().manual_seed(91))
    adds = [(1, 2, value) for value in range(3, 10)]
    deletes = [(value, 2, 3) for value in range(4, 11)]
    expected = sorted(
        (add + delete for add in adds for delete in deletes),
        key=lambda candidate: sum(float(logits[slot, value]) for slot, value in enumerate(candidate)),
        reverse=True,
    )[:13]
    assert _ranked_pairs(adds, deletes, logits, limit=13) == expected


def test_pairs_retain_complete_operations_and_singles_retain_partial_requests():
    candidates, _ = _build(
        CandidateConfig(include_gold=False),
        precomputed_add_topk=[(1, 2, 0), (1, 2, 4)],
        precomputed_del_topk=[(0, 2, 3), (1, 2, 3)],
    )
    assert (1, 2, 0, 0, 0, 0) in candidates
    assert (0, 0, 0, 0, 2, 3) in candidates
    assert [candidate for candidate in candidates if candidate_action(candidate) == "paired"] == [(1, 2, 4, 1, 2, 3)]


def test_small_allowed_slot_sets_never_expand_to_full_vocabulary():
    logits = torch.arange(72, dtype=torch.float32).reshape(6, 12)
    allowed = (torch.tensor([1, 3, 5]), torch.tensor([2]), torch.tensor([4, 6]))
    triples = _topk_triples_from_logits(logits, slots=(0, 1, 2), topk_triples=20, topk_per_slot=5, slot_allowed_ids=allowed)
    assert len(triples) == 6
    assert set(triples) == {(s, 2, o) for s in (1, 3, 5) for o in (4, 6)}
    assert _topk_triples_from_logits(logits, slots=(0, 1, 2), topk_triples=20, topk_per_slot=5, slot_allowed_ids=(allowed[0], torch.tensor([]), allowed[2])) == []


def test_precomputed_candidates_and_gold_are_checked_against_slot_vocabulary():
    allowed = tuple(torch.tensor(values) for values in ((0, 1), (0, 2), (0, 3, 4), (0, 1), (0, 2), (0, 3, 4)))
    kwargs = dict(slot_allowed_ids=allowed, precomputed_add_topk=[(9, 2, 4), (1, 2, 4)], precomputed_del_topk=[(1, 2, 3)])
    candidates, _ = _build(CandidateConfig(include_gold=False), **kwargs)
    assert (1, 2, 4, 1, 2, 3) in candidates
    assert all(value in allowed[slot] for candidate in candidates for slot, value in enumerate(candidate))
    with pytest.raises(ValueError, match="allowed target vocabulary"):
        _build(CandidateConfig(include_gold=True), gold_slots=(9, 2, 4, 0, 0, 0), **kwargs)


def test_coverage_is_observational_and_separates_unexpressible_targets():
    candidates, _ = _build(CandidateConfig(include_gold=False, topk_candidates=1, topk_per_slot=1))
    before = list(candidates)
    coverage = CandidateCoverage()
    coverage.update(candidates, torch.tensor([[1, 2, 4, 1, 2, 3]]))
    coverage.update(candidates, [11, 2, 4, 0, 0, 0])
    coverage.update(candidates, [-100, 2, 4, 0, 0, 0])
    report = coverage.as_dict()
    assert candidates == before
    assert report["rows"] == 3
    assert report["expressible_rows"] == 2
    assert report["exact_gold_coverage"] == 0.5
    assert report["by_gold_action"]["paired"]["exact_gold_coverage"] == 1.0
    assert report["by_gold_action"]["unexpressible"]["exact_gold_coverage"] is None
    assert report["rows_with_paired_candidates"] == 3


def _model():
    return RepairGIN(
        num_input_graph_nodes=12, num_embedding_size=4, num_layers=1,
        hidden=4, head_hidden=4, dropout=0.0, use_edge_attributes=False,
        num_factor_types=1, entity_class_ids=tuple(range(12)), predicate_class_ids=tuple(range(12)),
    )


def test_chooser_can_distinguish_direction_and_action_with_packed_parity():
    model = _model()
    model.enable_chooser()
    with torch.no_grad():
        for parameter in model._chooser_head.parameters():
            parameter.zero_()
        model._candidate_id_embeddings.weight.zero_()
        model._candidate_id_embeddings.weight[:, 0] = torch.arange(12)
        # A permitted scorer that reads the addition's subject only. A mean of
        # six embeddings cannot implement this distinction for permutations.
        model._chooser_head[0].weight[0, model.head_hidden] = 1
        model._chooser_head[2].weight[0, 0] = 1
    candidates = torch.tensor([[1, 2, 3, 0, 0, 0], [3, 2, 1, 0, 0, 0], [0, 0, 0, 1, 2, 3]])
    graph = torch.zeros(4)
    independent = model.score_candidates(graph, candidates)
    packed = model.score_candidates_packed(torch.zeros((2, 4)), candidates, torch.tensor([0, 1, 0]))
    assert independent.tolist() == [1, 3, 0]
    torch.testing.assert_close(independent, packed)
    packed.sum().backward()
    assert model._candidate_id_embeddings.weight.grad is not None


def test_post_gold_auxiliary_encoding_preserves_slot_and_action_identity():
    model = _model()
    with torch.no_grad():
        model._gold_edit_embeddings.weight.zero_()
        model._gold_edit_embeddings.weight[:, 0] = torch.arange(12)
        model._gold_edit_projection.weight.zero_()
        model._gold_edit_projection.bias.zero_()
        model._gold_edit_projection.weight[0, 0] = 1
    targets = torch.tensor([[1, 2, 3, 0, 0, 0], [3, 2, 1, 0, 0, 0], [0, 0, 0, 1, 2, 3]])
    representations = model._gold_edit_representation(targets, torch.arange(3))
    assert representations[:, 0].tolist() == [1, 3, 0]
    representations.sum().backward()
    assert model._gold_edit_projection.weight.grad is not None
