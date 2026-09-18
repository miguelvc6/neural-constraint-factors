"""Canonical index optimization must preserve the frozen selector's behavior."""
from collections import defaultdict, deque
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from modules import models
from modules.config import ModelConfig
from modules.data_encoders import IdentityGraphData


def _legacy_select(node_emb, data):
    """Frozen pre-optimization algorithm from source commit 3843632."""
    factor_node_index = getattr(data, 'factor_node_index', None)
    factor_node_mask = getattr(data, 'is_factor_node', None)
    batch = getattr(data, 'batch', None)
    if batch is None:
        return None, None
    mask = None
    if factor_node_mask is not None:
        mask = torch.as_tensor(factor_node_mask, dtype=torch.bool, device=node_emb.device).view(-1)
        if mask.numel() != node_emb.size(0):
            mask = None
    if mask is not None and mask.any():
        factor_global_indices = torch.nonzero(mask, as_tuple=False).view(-1)
        factor_graph_index = batch.index_select(0, factor_global_indices)
        ptr = getattr(data, 'ptr', None)
        if factor_node_index is not None and ptr is not None:
            factor_node_index = torch.as_tensor(factor_node_index, device=node_emb.device).view(-1)
            ptr = torch.as_tensor(ptr, device=node_emb.device).view(-1)
            local_indices = factor_global_indices - ptr[factor_graph_index]
            if factor_node_index.numel() == factor_global_indices.numel():
                order, offset = [], 0
                num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
                for graph_id in range(num_graphs):
                    graph_mask = factor_graph_index == graph_id
                    count = int(graph_mask.sum().item())
                    if count == 0:
                        continue
                    expected = factor_node_index[offset:offset + count]
                    offset += count
                    local_g = local_indices[graph_mask]
                    if expected.numel() != count:
                        idxs = torch.argsort(local_g)
                    else:
                        positions = defaultdict(deque)
                        for pos_idx, value in enumerate(local_g.tolist()):
                            positions[int(value)].append(pos_idx)
                        reorder, missing = [], False
                        for value in expected.tolist():
                            queue = positions.get(int(value))
                            if not queue:
                                missing = True
                                break
                            reorder.append(queue.popleft())
                        idxs = (torch.argsort(local_g) if missing else
                                torch.tensor(reorder, device=node_emb.device, dtype=torch.long))
                    factor_indices_g = torch.nonzero(graph_mask, as_tuple=False).view(-1)
                    order.append(factor_indices_g.index_select(0, idxs))
                if order:
                    perm = torch.cat(order, dim=0)
                    factor_global_indices = factor_global_indices.index_select(0, perm)
                    factor_graph_index = factor_graph_index.index_select(0, perm)
        return factor_global_indices, factor_graph_index
    if factor_node_index is not None:
        factor_node_index = torch.as_tensor(factor_node_index, device=node_emb.device).view(-1)
        factor_graph_index = batch.index_select(0, factor_node_index)
        return factor_node_index, factor_graph_index
    return None, None


def _selector_case(case):
    data = SimpleNamespace(
        batch=torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2]),
        ptr=torch.tensor([0, 4, 7, 9]),
        is_factor_node=torch.tensor([False, True, False, True, True, False, True, False, False]),
        factor_node_index=torch.tensor([1, 3, 4, 6]),
    )
    if case == 'local_reordered':
        data.factor_node_index = torch.tensor([3, 1, 2, 0])
    elif case == 'global_reordered':
        data.factor_node_index = torch.tensor([3, 1, 6, 4])
    elif case == 'duplicate_expected':
        data.factor_node_index = torch.tensor([1, 1, 4, 4])
    elif case == 'wrong_length':
        data.factor_node_index = torch.tensor([1, 3])
    elif case == 'interleaved_graph_ids':
        data.batch = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 1])
    elif case == 'negative_graph_ids':
        data.batch = torch.tensor([-1, -1, -1, -1, 0, 0, 0, 0, 0])
    elif case == 'negative_ptr':
        data.ptr = torch.tensor([0, -4, 7, 9])
    elif case == 'overflow_ptr':
        data.ptr = torch.tensor([0, torch.iinfo(torch.long).min + 5, 7, 9])
    elif case == 'floating_ptr':
        data.ptr = data.ptr.float() + 0.5
    elif case == 'missing_ptr':
        del data.ptr
    elif case == 'missing_index':
        del data.factor_node_index
    elif case == 'missing_mask':
        del data.is_factor_node
    elif case == 'mask_length_mismatch':
        data.is_factor_node = torch.tensor([True])
    elif case == 'zero_mask_with_duplicate_indices':
        data.is_factor_node = torch.zeros(9, dtype=torch.bool)
        data.factor_node_index = torch.tensor([3, 1, 3, 4])
    elif case == 'no_factors':
        data.is_factor_node = torch.zeros(9, dtype=torch.bool)
        data.factor_node_index = torch.empty(0, dtype=torch.long)
    elif case == 'no_nodes':
        data.batch = torch.empty(0, dtype=torch.long)
        data.ptr = torch.tensor([0])
        data.is_factor_node = torch.empty(0, dtype=torch.bool)
        data.factor_node_index = torch.empty(0, dtype=torch.long)
    elif case == 'missing_batch':
        del data.batch
    else:
        assert case == 'canonical_unequal_nodes'
    count = data.batch.numel() if hasattr(data, 'batch') else 9
    return torch.arange(count * 3, dtype=torch.float32).view(count, 3), data


@pytest.mark.parametrize('case', [
    'canonical_unequal_nodes', 'local_reordered', 'global_reordered',
    'duplicate_expected', 'wrong_length', 'interleaved_graph_ids',
    'negative_graph_ids', 'negative_ptr', 'overflow_ptr', 'floating_ptr',
    'missing_ptr', 'missing_index', 'missing_mask', 'mask_length_mismatch',
    'zero_mask_with_duplicate_indices', 'no_factors', 'no_nodes', 'missing_batch',
])
def test_selector_indices_and_gradients_match_legacy(case):
    node_emb, data = _selector_case(case)
    expected = _legacy_select(node_emb, data)
    actual = models._select_factor_node_indices(node_emb, data)
    for old, new in zip(expected, actual):
        if old is None:
            assert new is None
        else:
            assert torch.equal(old, new)
    if expected[0] is not None:
        reference = node_emb.clone().requires_grad_(True)
        optimized = node_emb.clone().requires_grad_(True)
        weights = torch.arange(expected[0].numel() * 3, dtype=torch.float32).view(-1, 3)
        (reference.index_select(0, expected[0]) * weights).sum().backward()
        (optimized.index_select(0, actual[0]) * weights).sum().backward()
        assert torch.equal(reference.grad, optimized.grad)


def test_equal_indices_with_interleaved_graph_ids_still_use_legacy_grouping():
    embeddings = torch.randn(4, 3)
    data = SimpleNamespace(batch=torch.tensor([0, 1, 0, 1]), ptr=torch.tensor([0, 2, 4]),
                           factor_node_index=torch.arange(4), is_factor_node=torch.ones(4, dtype=torch.bool))
    indices, graph_ids = models._select_factor_node_indices(embeddings, data)
    assert indices.tolist() == [0, 2, 1, 3]
    assert graph_ids.tolist() == [0, 0, 1, 1]


def test_canonical_path_does_not_convert_per_graph_tensors_to_python_lists(monkeypatch):
    embeddings, data = _selector_case('canonical_unequal_nodes')

    def reject_lists(self):
        raise AssertionError('Canonical fastpath entered the legacy per-graph loop')

    monkeypatch.setattr(torch.Tensor, 'tolist', reject_lists)
    indices, graph_ids = models._select_factor_node_indices(embeddings, data)
    assert torch.equal(indices, torch.tensor([1, 3, 4, 6]))
    assert torch.equal(graph_ids, torch.tensor([0, 0, 1, 1]))


def _a1_graph(nodes, factor_type):
    factor = nodes - 1
    edges = torch.tensor([[0, 1, factor, factor, factor], [1, 2, 1, 0, 2]])
    graph = IdentityGraphData(
        x=torch.tensor([2, 5, 7] + [8] * (nodes - 4) + [9]),
        edge_index=edges, edge_type=torch.tensor([0, 1, 4, 5, 6]),
        edge_index_non_flattened=edges.clone(), edge_attr_non_flattened=torch.ones(5, dtype=torch.long),
        y=torch.tensor([[2, 5, 7, 0, 0, 0]]),
    )
    graph.factor_node_index = torch.tensor([factor])
    graph.is_factor_node = torch.arange(nodes) == factor
    graph.factor_types = torch.tensor([factor_type])
    graph.factor_checkable_pre = torch.tensor([True])
    return graph


@pytest.mark.parametrize('normalization', ['batch', 'layer'])
@pytest.mark.parametrize('training', [False, True])
def test_complete_grouped_a1_forward_backward_state_and_rng_match_legacy(monkeypatch, normalization, training):
    config = ModelConfig.from_mapping({
        'model': 'GIN_PRESSURE', 'encoding': 'node_id', 'normalization': normalization,
        'num_layers': 4, 'num_embedding_size': 8, 'hidden_channels': 16, 'head_hidden': 16,
        'dropout': 0.17, 'use_edge_attributes': True,
        'entity_class_ids': [0, 2, 7], 'predicate_class_ids': [0, 5],
        'num_factor_types': 3, 'active_factor_type_ids': [0, 2],
        'pressure_enabled': True, 'factor_executor_impl': 'per_type_grouped_v2',
        'gold_edit_embedding_mode': 'compact', 'pressure_module_sharing': 'per_type',
        'pressure_type_conditioning': 'concat',
    })
    torch.manual_seed(19)
    optimized = models.build_model('GIN_PRESSURE', 32, config)
    reference = deepcopy(optimized)
    optimized.train(training)
    reference.train(training)
    batch = Batch.from_data_list([_a1_graph(4, 0), _a1_graph(7, 2), _a1_graph(5, 0)])
    assert torch.equal(batch.factor_node_index, torch.nonzero(batch.is_factor_node).view(-1))
    rng = torch.get_rng_state()
    outputs = optimized(batch.clone())
    optimized_rng = torch.get_rng_state()
    with monkeypatch.context() as patch:
        patch.setattr(models, '_select_factor_node_indices', _legacy_select)
        torch.set_rng_state(rng)
        expected = reference(batch.clone())
    assert torch.equal(torch.get_rng_state(), optimized_rng)
    for name in outputs:
        if outputs[name] is None:
            assert expected[name] is None
        else:
            torch.testing.assert_close(outputs[name], expected[name], rtol=0, atol=0)

    def objective(output):
        logits = output['edit_logits']
        return (F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch.y.reshape(-1))
                + 0.1 * output['factor_logits_pre'].square().mean()
                + 0.1 * output['factor_logits_post_gold'].square().mean())

    objective(outputs).backward()
    objective(expected).backward()
    for (name, parameter), (old_name, old_parameter) in zip(optimized.named_parameters(), reference.named_parameters()):
        assert name == old_name
        if parameter.grad is None:
            assert old_parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, old_parameter.grad, rtol=0, atol=0)
    for name, tensor in optimized.state_dict().items():
        torch.testing.assert_close(tensor, reference.state_dict()[name], rtol=0, atol=0)
