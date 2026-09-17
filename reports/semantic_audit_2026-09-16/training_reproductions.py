"""Read-only production audit; tiny fixtures and results stay beside this script."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch_geometric.data import Data
from torch.utils.data import DataLoader as TorchDataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from modules.candidates import CandidateConfig, build_candidates
from modules.data_encoders import ShardedGraphStreamDataset
from modules.models import RepairGIN
from modules.repair_eval import CandidateRepairs, ViolationContext

OUT = Path(__file__).resolve().parent
FIXTURES = OUT / "training_fixtures"
FIXTURES.mkdir(exist_ok=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def index_list(graphs):
    # Ordinary integer IPC avoids tensor-sharing socket restrictions in sandbox.
    return [int(graph.context_index) for graph in graphs]


def main():
    torch.manual_seed(20260916)
    fixture_module = load_module("training_audit_fixture", ROOT / "tests/test_identity_pipeline.py")
    construct = fixture_module.bridge.__wrapped__(FIXTURES)
    enc, vocab, registry, row, evaluator = construct()
    raw_row = SimpleNamespace(**row)

    # Fixed two-item symmetric state: A p B exists, B p A does not.
    # ADD(A,p,B) changes nothing; ADD(B,p,A) repairs symmetry.
    candidates = torch.tensor([[10, 11, 12, 0, 0, 0],
                               [12, 11, 10, 0, 0, 0],
                               [0, 0, 0, 10, 11, 12]])
    model = RepairGIN(num_input_graph_nodes=enc.input_feature_count,
        num_embedding_size=8, num_layers=1, hidden=8, head_hidden=8, dropout=0,
        use_node_embeddings=True, entity_class_ids=sorted(vocab.allowed[0]),
        predicate_class_ids=sorted(vocab.allowed[1]))
    model.enable_chooser()
    model.eval()
    # Exact binary fractions remove irrelevant floating summation roundoff.
    with torch.no_grad():
        weights = model._candidate_id_embeddings.weight
        weights.copy_(torch.arange(weights.numel()).reshape_as(weights) / 16)
    graph_embedding = torch.zeros((1, 8))
    with torch.no_grad():
        scores = model.score_candidates(graph_embedding, candidates)
        packed_scores = model.score_candidates_packed(graph_embedding, candidates,
                                                       torch.zeros(3, dtype=torch.long))
    symbolic = [evaluator.evaluate_full(raw_row, candidate_slots=slots.tolist())
                for slots in candidates]
    assert [d["post_outcomes"][0] for d in symbolic] == ["violated", "satisfied", "satisfied"]
    assert scores.unique().numel() == packed_scores.unique().numel() == 1
    results = {"chooser_slot_permutation": {
        "candidates": candidates.tolist(), "scores": scores.tolist(),
        "packed_scores": packed_scores.tolist(),
        "symbolic_post_primary": [d["post_outcomes"][0] for d in symbolic],
        "assertion": "Different symbolic outcomes receive the same chooser score for any parameters, up to floating summation roundoff.",
    }}

    class NoHeuristics:
        def candidates_for(self, context):
            return CandidateRepairs()

    context = ViolationContext(constraint_type="single", constraint_id=1,
        subject=1, predicate=2, object=3, other_subject=0, other_predicate=0,
        other_object=0, constraint_predicates=(), constraint_objects=())
    paired_gold = (1, 2, 4, 1, 2, 3)
    logits = torch.full((6, 10), -100.0)
    for slot, value in enumerate(paired_gold):
        logits[slot, value] = 100
    sets = {}
    for include_gold in (True, False):
        built, gold_index = build_candidates(gold_slots=paired_gold, context=context,
            heuristics=NoHeuristics(), proposal_logits=logits,
            cfg=CandidateConfig(include_gold=include_gold, topk_candidates=1,
                                topk_per_slot=1), placeholder_ids=set(), num_target_ids=10)
        sets["training" if include_gold else "inference"] = {
            "candidates": built, "gold_index": gold_index}
    assert paired_gold in sets["training"]["candidates"]
    assert paired_gold not in sets["inference"]["candidates"]
    assert all(not(any(c[:3]) and any(c[3:])) for c in sets["inference"]["candidates"])
    statistics = json.loads((ROOT / "reports/identity_dataset_statistics.json").read_text())
    results["paired_candidate_gap"] = {
        "direct_decoder_argmax": logits.argmax(-1).tolist(),
        **sets,
        "affected_cohort_counts": {
            key: value for key, value in statistics["by_action_and_split"].items()
            if key.endswith(":paired")},
    }

    shard = FIXTURES / "training_order_shard.pt"
    torch.save([Data(x=torch.tensor([[index]]), edge_index=torch.empty((2, 0), dtype=torch.long),
                     num_nodes=1, source_index=index) for index in range(8)], shard)
    orders = {}
    for workers in (0, 2):
        loader = TorchDataLoader(ShardedGraphStreamDataset([shard]), batch_size=2,
                                 num_workers=workers, shuffle=False, collate_fn=index_list)
        orders[workers] = [index for batch in loader for index in batch]
    assert orders[0] == list(range(8))
    assert orders[2] == [0, 2, 1, 3, 4, 6, 5, 7]
    results["reranker_stream_order"] = {
        "emitted_context_indices_by_worker_count": orders,
        "rows_used_by_persistence": list(range(8)),
        "default_generated_g0_workers": 0,
        "scope": "Supported nondefault num_workers>0 with batch_size>1; default G0 is unaffected.",
    }
    target = OUT / "training_reproductions.json"
    target.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
