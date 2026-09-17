from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import zip_longest
from typing import Iterable, Sequence

import torch
from torch_geometric.data import Data

from .repair_eval import ConstraintRepairHeuristics, ViolationContext


NUM_SLOTS = 6
NONE_CLASS_INDEX = 0
CANDIDATE_GENERATION = "bounded_paired_v2"


@dataclass(frozen=True)
class CandidateConfig:
    topk_candidates: int = 20
    topk_per_slot: int = 5
    heuristic_max_candidates: int = 30
    heuristic_max_values: int = 3
    include_gold: bool = True
    max_candidates_total: int = 80

    def __post_init__(self) -> None:
        if self.max_candidates_total < 1:
            raise ValueError("max_candidates_total must be positive")
        if self.topk_per_slot < 1 or self.heuristic_max_values < 1:
            raise ValueError("Per-slot and heuristic value limits must be positive")
        if self.topk_candidates < 0 or self.heuristic_max_candidates < 0:
            raise ValueError("Candidate source limits must be nonnegative")


def candidate_action(slots: Sequence[int]) -> str:
    """Classify the requested edit, retaining incomplete operation requests."""
    add = [int(value) != NONE_CLASS_INDEX for value in slots[:3]]
    delete = [int(value) != NONE_CLASS_INDEX for value in slots[3:]]
    if (any(add) and not all(add)) or (any(delete) and not all(delete)):
        return "partial"
    if all(add) and all(delete):
        return "paired"
    if all(add):
        return "add_only"
    if all(delete):
        return "delete_only"
    return "noop"


@dataclass
class CandidateCoverage:
    """Observe label-blind inference sets after construction, without changing them.

    Exact target inclusion is separate from whether a candidate is a symbolic
    fix. Unexpressible labels (negative slots) are outside the exact denominator.
    Training sets with gold injection must never be passed to this accumulator.
    """

    rows: int = 0
    expressible_rows: int = 0
    exact_gold_present: int = 0
    candidate_count_total: int = 0
    candidate_count_min: int | None = None
    candidate_count_max: int = 0
    rows_with_paired_candidates: int = 0
    candidate_count_by_action: dict[str, int] = field(default_factory=dict)
    by_gold_action: dict[str, dict[str, int]] = field(default_factory=dict)

    def update(self, candidates: Sequence[Sequence[int]], gold_slots: Sequence[int] | torch.Tensor) -> None:
        if isinstance(gold_slots, torch.Tensor):
            gold_slots = gold_slots.detach().cpu().reshape(-1).tolist()
        gold = tuple(int(value) for value in gold_slots)
        if len(gold) != NUM_SLOTS:
            raise ValueError(f"Expected gold_slots length {NUM_SLOTS}, got {len(gold)}")
        candidate_set = {tuple(int(value) for value in candidate) for candidate in candidates}
        if any(len(candidate) != NUM_SLOTS for candidate in candidate_set):
            raise ValueError("Coverage candidates must each contain six slots")
        count = len(candidate_set)
        expressible = all(value >= 0 for value in gold)
        exact = expressible and gold in candidate_set
        self.rows += 1
        self.expressible_rows += int(expressible)
        self.exact_gold_present += int(exact)
        self.candidate_count_total += count
        self.candidate_count_min = count if self.candidate_count_min is None else min(self.candidate_count_min, count)
        self.candidate_count_max = max(self.candidate_count_max, count)
        actions = [candidate_action(candidate) for candidate in candidate_set]
        self.rows_with_paired_candidates += int("paired" in actions)
        for action in actions:
            self.candidate_count_by_action[action] = self.candidate_count_by_action.get(action, 0) + 1
        action = candidate_action(gold) if expressible else "unexpressible"
        bucket = self.by_gold_action.setdefault(action, {"rows": 0, "expressible_rows": 0, "exact_gold_present": 0})
        bucket["rows"] += 1
        bucket["expressible_rows"] += int(expressible)
        bucket["exact_gold_present"] += int(exact)

    def as_dict(self) -> dict[str, object]:
        def fraction(numerator: int, denominator: int) -> float | None:
            return numerator / denominator if denominator else None

        return {
            "candidate_generation": CANDIDATE_GENERATION,
            "coverage_scope": "exact_target_in_label_blind_inference_set",
            "rows": self.rows,
            "expressible_rows": self.expressible_rows,
            "exact_gold_present": self.exact_gold_present,
            "exact_gold_coverage": fraction(self.exact_gold_present, self.expressible_rows),
            "candidate_count_total": self.candidate_count_total,
            "candidate_count_min": self.candidate_count_min,
            "candidate_count_max": self.candidate_count_max,
            "candidate_count_mean": fraction(self.candidate_count_total, self.rows),
            "rows_with_paired_candidates": self.rows_with_paired_candidates,
            "candidate_count_by_action": dict(sorted(self.candidate_count_by_action.items())),
            "by_gold_action": {
                action: {
                    **bucket,
                    "exact_gold_coverage": fraction(bucket["exact_gold_present"], bucket["expressible_rows"]),
                }
                for action, bucket in sorted(self.by_gold_action.items())
            },
        }


def gold_candidate(graph: Data) -> tuple[int, int, int, int, int, int]:
    y = getattr(graph, "y", None)
    if y is None:
        raise ValueError("Graph missing y target tensor.")
    if y.dim() == 2:
        y = y[0]
    return tuple(int(v) for v in y.tolist())


def _coerce_gold_candidate(
    *,
    graph: Data | None,
    gold_slots: Sequence[int] | None,
) -> tuple[int, int, int, int, int, int]:
    if gold_slots is not None:
        if len(gold_slots) != NUM_SLOTS:
            raise ValueError(f"Expected gold_slots length {NUM_SLOTS}, got {len(gold_slots)}")
        return tuple(int(v) for v in gold_slots)
    if graph is None:
        raise ValueError("Either graph or gold_slots must be provided to build_candidates().")
    return gold_candidate(graph)


def candidate_from_triple(triple: tuple[int, int, int], *, action: str) -> tuple[int, int, int, int, int, int]:
    if action == "add":
        return (triple[0], triple[1], triple[2], 0, 0, 0)
    return (0, 0, 0, triple[0], triple[1], triple[2])


def _select_values(
    values: Iterable[int] | None, *, placeholder_ids: set[int], none_class: int, max_values: int
) -> list[int]:
    if not values:
        return []
    unique = []
    seen: set[int] = set()
    for value in sorted(value for value in values if value is not None):
        if value in (none_class, None):
            continue
        if value in placeholder_ids:
            continue
        if value in seen:
            continue
        seen.add(int(value))
        unique.append(int(value))
        if len(unique) >= max_values:
            break
    return unique


def _instantiate_patterns(
    patterns,
    *,
    placeholder_ids: set[int],
    none_class: int,
    max_values: int,
    max_candidates: int,
) -> list[tuple[int, int, int]]:
    candidates: list[tuple[int, int, int]] = []
    if max_candidates <= 0:
        return candidates
    for pattern in patterns:
        subj_vals = _select_values(pattern.subjects, placeholder_ids=placeholder_ids, none_class=none_class, max_values=max_values)
        pred_vals = _select_values(pattern.predicates, placeholder_ids=placeholder_ids, none_class=none_class, max_values=max_values)
        obj_vals = _select_values(pattern.objects, placeholder_ids=placeholder_ids, none_class=none_class, max_values=max_values)
        if not subj_vals or not pred_vals or not obj_vals:
            continue
        for s in subj_vals:
            for p in pred_vals:
                for o in obj_vals:
                    candidates.append((s, p, o))
                    if len(candidates) >= max_candidates:
                        return candidates
    return candidates


def _topk_triples_from_logits(
    logits: torch.Tensor,
    *,
    slots: tuple[int, int, int],
    topk_triples: int,
    topk_per_slot: int,
    slot_allowed_ids: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
) -> list[tuple[int, int, int]]:
    if topk_triples <= 0:
        return []
    slot_vals = []
    slot_ids = []
    for local_idx, slot in enumerate(slots):
        allowed_ids = None if slot_allowed_ids is None else slot_allowed_ids[local_idx]
        if allowed_ids is None:
            k = max(1, min(topk_per_slot, logits.size(-1)))
            vals, ids = torch.topk(logits[slot], k=k)
        else:
            allowed = allowed_ids
            if allowed.device != logits.device:
                allowed = allowed.to(device=logits.device)
            if allowed.dtype != torch.long:
                allowed = allowed.to(dtype=torch.long)
            if allowed.numel() > 0:
                restricted = logits[slot].index_select(0, allowed)
                k = max(1, min(topk_per_slot, restricted.size(0)))
                vals_local, idx_local = torch.topk(restricted, k=k)
                ids = allowed.index_select(0, idx_local)
                vals = vals_local
            else:
                return []
        slot_vals.append(vals.cpu())
        slot_ids.append(ids.cpu())
    if len(slot_vals) != 3:
        return []
    if any(len(values) == 0 for values in slot_vals):
        return []
    combos: list[tuple[float, int, int, int]] = []
    for i in range(len(slot_vals[0])):
        for j in range(len(slot_vals[1])):
            for k in range(len(slot_vals[2])):
                score = float(slot_vals[0][i] + slot_vals[1][j] + slot_vals[2][k])
                combos.append((score, int(slot_ids[0][i]), int(slot_ids[1][j]), int(slot_ids[2][k])))
    combos.sort(key=lambda x: x[0], reverse=True)
    return [(s, p, o) for _, s, p, o in combos[:topk_triples]]


def batch_topk_candidate_triples(
    proposal_logits: torch.Tensor,
    *,
    topk_triples: int,
    topk_per_slot: int,
) -> tuple[list[list[tuple[int, int, int]]], list[list[tuple[int, int, int]]]]:
    """Precompute add/delete top-k triples for a batch with one vocabulary scan."""
    if proposal_logits.dim() != 3 or proposal_logits.size(1) != NUM_SLOTS:
        raise ValueError(
            f"proposal_logits must be shaped (batch, {NUM_SLOTS}, vocab), "
            f"got {tuple(proposal_logits.shape)}"
        )
    k = max(1, min(topk_per_slot, proposal_logits.size(-1)))
    slot_values, slot_ids = torch.topk(proposal_logits, k=k, dim=-1)
    slot_values = slot_values.detach().cpu()
    slot_ids = slot_ids.detach().cpu()

    def triples_for(slot_offset: int) -> list[list[tuple[int, int, int]]]:
        scores = (
            slot_values[:, slot_offset, :, None, None]
            + slot_values[:, slot_offset + 1, None, :, None]
            + slot_values[:, slot_offset + 2, None, None, :]
        ).reshape(proposal_logits.size(0), -1)
        keep = min(topk_triples, scores.size(1))
        # Stable descending order matches the legacy Python sort's i/j/k tie order.
        flat_indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :keep]
        first_index = flat_indices // (k * k)
        second_index = (flat_indices // k) % k
        third_index = flat_indices % k
        first = slot_ids[:, slot_offset].gather(1, first_index)
        second = slot_ids[:, slot_offset + 1].gather(1, second_index)
        third = slot_ids[:, slot_offset + 2].gather(1, third_index)
        rows = torch.stack((first, second, third), dim=-1).tolist()
        return [[tuple(int(value) for value in triple) for triple in row] for row in rows]

    return triples_for(0), triples_for(3)


def _interleave(*groups):
    """Give bounded sources/action shapes turns before any can fill the cap."""
    for values in zip_longest(*groups):
        for value in values:
            if value is not None:
                yield value


def _ranked_pairs(
    add_triples: Sequence[tuple[int, int, int]],
    del_triples: Sequence[tuple[int, int, int]],
    proposal_logits: torch.Tensor,
    *,
    limit: int,
) -> list[tuple[int, int, int, int, int, int]]:
    """Best-first Cartesian search over complete, bounded atomic proposals.

    The six-slot score is additive, so exploring adjacent indices of sorted
    add/delete pools returns the highest-scoring pairs without materializing
    the entire product. Partial requests remain in the single-action pools.
    """
    logits = proposal_logits.detach().cpu()

    def rank(triples, offset):
        ranked = []
        for triple in triples:
            if not all(value != NONE_CLASS_INDEX for value in triple):
                continue
            score = sum(float(logits[offset + slot, value]) for slot, value in enumerate(triple))
            ranked.append((score, triple))
        return sorted(ranked, key=lambda item: item[0], reverse=True)

    adds, deletes = rank(add_triples, 0), rank(del_triples, 3)
    if not adds or not deletes or limit <= 0:
        return []
    heap = [(-(adds[0][0] + deletes[0][0]), 0, 0)]
    visited = {(0, 0)}
    result = []
    while heap and len(result) < limit:
        _, add_index, delete_index = heappop(heap)
        result.append(adds[add_index][1] + deletes[delete_index][1])
        for next_add, next_delete in ((add_index + 1, delete_index), (add_index, delete_index + 1)):
            if next_add >= len(adds) or next_delete >= len(deletes) or (next_add, next_delete) in visited:
                continue
            visited.add((next_add, next_delete))
            heappush(heap, (-(adds[next_add][0] + deletes[next_delete][0]), next_add, next_delete))
    return result


def build_candidates(
    *,
    graph: Data | None = None,
    gold_slots: Sequence[int] | None = None,
    context: ViolationContext,
    heuristics: ConstraintRepairHeuristics,
    proposal_logits: torch.Tensor,
    cfg: CandidateConfig,
    placeholder_ids: set[int],
    num_target_ids: int,
    slot_allowed_ids: tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
    | None = None,
    precomputed_add_topk: Sequence[tuple[int, int, int]] | None = None,
    precomputed_del_topk: Sequence[tuple[int, int, int]] | None = None,
) -> tuple[list[tuple[int, int, int, int, int, int]], int | None]:
    """Build the same bounded proposal space in training and inference.

    Proposal and heuristic triples alternate within each action pool. Add-only,
    delete-only, and paired requests then alternate under one shared total cap.
    Training can inject one missing supervised target by replacing the final
    generated entry; labels never influence generated proposals or pair ranks.
    """
    gold = (
        _coerce_gold_candidate(graph=graph, gold_slots=gold_slots)
        if cfg.include_gold
        else None
    )

    candidate_map = heuristics.candidates_for(context)
    add_triples = _instantiate_patterns(
        candidate_map.add,
        placeholder_ids=placeholder_ids,
        none_class=NONE_CLASS_INDEX,
        max_values=cfg.heuristic_max_values,
        max_candidates=cfg.heuristic_max_candidates,
    )
    del_triples = _instantiate_patterns(
        candidate_map.delete,
        placeholder_ids=placeholder_ids,
        none_class=NONE_CLASS_INDEX,
        max_values=cfg.heuristic_max_values,
        max_candidates=cfg.heuristic_max_candidates,
    )
    vocabulary = getattr(heuristics, "output_vocabulary", None)
    if vocabulary is not None:
        # Heuristic patterns describe semantic triples; decoder logits describe
        # frozen role/constant references. Project only pre-state candidates,
        # without adding historical edits to these pools.
        from modules.semantic_identity import ROLE_NAMES
        roles = [vocabulary.encoder.decode(getattr(context, name)) for name in ROLE_NAMES]

        def output_triples(triples, offset):
            projected = []
            for triple in triples:
                terms = [""] * 6
                terms[offset:offset + 3] = [vocabulary.encoder.decode(value) for value in triple]
                refs = vocabulary.encode_historical(terms, roles)
                if all(value is not None for value in refs):
                    projected.append(tuple(refs[offset:offset + 3]))
            return projected

        add_triples = output_triples(add_triples, 0)
        del_triples = output_triples(del_triples, 3)
    if precomputed_add_topk is None:
        add_slots = (0, 1, 2)
        add_topk = _topk_triples_from_logits(
            proposal_logits,
            slots=add_slots,
            topk_triples=cfg.topk_candidates,
            topk_per_slot=cfg.topk_per_slot,
            slot_allowed_ids=(slot_allowed_ids[0], slot_allowed_ids[1], slot_allowed_ids[2])
            if slot_allowed_ids is not None
            else None,
        )
    else:
        add_topk = [(int(s), int(p), int(o)) for s, p, o in precomputed_add_topk[:cfg.topk_candidates]]

    if precomputed_del_topk is None:
        del_slots = (3, 4, 5)
        del_topk = _topk_triples_from_logits(
            proposal_logits,
            slots=del_slots,
            topk_triples=cfg.topk_candidates,
            topk_per_slot=cfg.topk_per_slot,
            slot_allowed_ids=(slot_allowed_ids[3], slot_allowed_ids[4], slot_allowed_ids[5])
            if slot_allowed_ids is not None
            else None,
        )
    else:
        del_topk = [(int(s), int(p), int(o)) for s, p, o in precomputed_del_topk[:cfg.topk_candidates]]

    allowed_sets = (
        tuple(None if allowed is None else set(allowed.detach().cpu().tolist()) for allowed in slot_allowed_ids)
        if slot_allowed_ids is not None
        else None
    )

    def valid_candidate(candidate):
        if any(value < 0 or value >= num_target_ids for value in candidate):
            return False
        if vocabulary is not None and any(value not in vocabulary.allowed[slot] for slot, value in enumerate(candidate)):
            return False
        if allowed_sets is not None:
            for slot, value in enumerate(candidate):
                allowed = allowed_sets[slot]
                if allowed is not None and value not in allowed:
                    return False
        return True

    def atomic_pool(proposals, heuristic_triples, action):
        result, seen_triples = [], set()
        for triple in _interleave(proposals, heuristic_triples):
            if triple in seen_triples or not valid_candidate(candidate_from_triple(triple, action=action)):
                continue
            seen_triples.add(triple)
            result.append(triple)
        return result

    add_pool = atomic_pool(add_topk, add_triples, "add")
    delete_pool = atomic_pool(del_topk, del_triples, "delete")
    paired = _ranked_pairs(add_pool, delete_pool, proposal_logits, limit=cfg.max_candidates_total)
    candidates = _interleave(
        (candidate_from_triple(triple, action="add") for triple in add_pool),
        (candidate_from_triple(triple, action="delete") for triple in delete_pool),
        paired,
    )

    deduped: list[tuple[int, int, int, int, int, int]] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        deduped.append(cand)
        if len(deduped) >= cfg.max_candidates_total:
            break

    if gold is None:
        return deduped, None

    if not valid_candidate(gold):
        raise ValueError("Gold candidate is outside the allowed target vocabulary")
    if gold not in seen:
        if len(deduped) == cfg.max_candidates_total:
            deduped[-1] = gold
        else:
            deduped.append(gold)
    return deduped, deduped.index(gold)


def score_candidates_from_logits(
    proposal_logits: torch.Tensor,
    candidate_slots: torch.Tensor,
) -> torch.Tensor:
    """Score candidate edits by summing the corresponding per-slot proposal logits."""
    if proposal_logits.dim() != 2 or proposal_logits.size(0) != NUM_SLOTS:
        raise ValueError(
            f"proposal_logits must be shaped ({NUM_SLOTS}, vocab), got {tuple(proposal_logits.shape)}"
        )
    if candidate_slots.dim() != 2 or candidate_slots.size(-1) != NUM_SLOTS:
        raise ValueError(
            f"candidate_slots must be shaped (num_candidates, {NUM_SLOTS}), got {tuple(candidate_slots.shape)}"
        )
    candidate_slots = candidate_slots.to(device=proposal_logits.device, dtype=torch.long)
    if candidate_slots.numel() == 0:
        return proposal_logits.new_zeros((0,))
    if int(candidate_slots.min().item()) < 0 or int(candidate_slots.max().item()) >= proposal_logits.size(-1):
        raise ValueError("candidate_slots contains out-of-range ids for proposal logits.")
    gathered = proposal_logits.gather(1, candidate_slots.transpose(0, 1)).transpose(0, 1)
    return gathered.sum(dim=-1)


def score_candidates_from_logits_packed(
    proposal_logits: torch.Tensor,
    candidate_slots: torch.Tensor,
    candidate_graph_index: torch.Tensor,
) -> torch.Tensor:
    """Score packed candidate rows against their corresponding batched logits."""
    if proposal_logits.dim() != 3 or proposal_logits.size(1) != NUM_SLOTS:
        raise ValueError(
            f"proposal_logits must be shaped (batch, {NUM_SLOTS}, vocab), "
            f"got {tuple(proposal_logits.shape)}"
        )
    if candidate_slots.dim() != 2 or candidate_slots.size(-1) != NUM_SLOTS:
        raise ValueError(
            f"candidate_slots must be shaped (num_candidates, {NUM_SLOTS}), "
            f"got {tuple(candidate_slots.shape)}"
        )
    candidate_slots = candidate_slots.to(device=proposal_logits.device, dtype=torch.long)
    candidate_graph_index = candidate_graph_index.to(
        device=proposal_logits.device, dtype=torch.long
    ).view(-1)
    if candidate_graph_index.numel() != candidate_slots.size(0):
        raise ValueError("candidate_graph_index length must match candidate_slots rows.")
    if candidate_graph_index.numel() == 0:
        return proposal_logits.new_empty((0,))
    if (
        int(candidate_graph_index.min().item()) < 0
        or int(candidate_graph_index.max().item()) >= proposal_logits.size(0)
    ):
        raise ValueError("candidate_graph_index contains out-of-range graph ids.")
    if int(candidate_slots.min().item()) < 0 or int(candidate_slots.max().item()) >= proposal_logits.size(-1):
        raise ValueError("candidate_slots contain out-of-range vocabulary ids.")

    slot_index = torch.arange(NUM_SLOTS, device=proposal_logits.device).view(1, -1)
    selected = proposal_logits[
        candidate_graph_index.view(-1, 1),
        slot_index,
        candidate_slots,
    ]
    return selected.sum(dim=-1)
