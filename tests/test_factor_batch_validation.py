"""CPU preparation and batched dynamic guards preserve legacy validation."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from modules.data_encoders import IdentityGraphData


@pytest.fixture(scope="module")
def trainer():
    path = Path(__file__).resolve().parents[1] / "src/07_train.py"
    spec = importlib.util.spec_from_file_location("factor_validation_trainer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _graph(nodes=5, count=2, primary=1, *, cls=IdentityGraphData):
    ids = torch.arange(100, 100 + count)
    return cls(
        x=torch.arange(nodes),
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        factor_node_index=torch.arange(nodes - count, nodes),
        factor_constraint_ids=ids,
        primary_factor_index=primary,
        shape_id=int(ids[primary]),
        factor_types=torch.arange(count) % 3,
        factor_checkable_pre=torch.ones(count, dtype=torch.bool),
        factor_checkable_post_gold=torch.ones(count, dtype=torch.bool),
        factor_satisfied_pre=torch.ones(count, dtype=torch.long),
        factor_satisfied_post_gold=torch.ones(count, dtype=torch.long),
    )


def _batch():
    return Batch.from_data_list([_graph(5, 2, 1), _graph(7, 1, 0), _graph(6, 3, 2)])


def _prepare(trainer, data, validate=True):
    return trainer._prepare_factor_batch_validation(
        data, num_factor_types=3, validate_factor_labels=validate
    )


def _legacy_static(trainer, data, validate=True):
    trainer._assert_factor_type_ids_supported(data, 3)
    if validate:
        trainer._assert_factor_labels_batch(data)


def _error(call):
    with pytest.raises(AssertionError) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize("batched", [False, True])
def test_valid_preparation_preserves_labels_and_legacy_alignment(trainer, batched):
    data = _batch() if batched else _graph()
    original = data.clone()
    _legacy_static(trainer, data)
    validation = _prepare(trainer, data)
    expected_graphs = [0, 0, 1, 2, 2, 2] if batched else [0, 0]
    expected_primaries = [1, 2, 5] if batched else [1]
    assert validation.graph_index.tolist() == expected_graphs
    assert validation.primary_logit_index.tolist() == expected_primaries
    assert validation.graph_index.device.type == "cpu"
    if batched:
        # PyG increments names containing "index" by cumulative node counts.
        assert data.primary_factor_index.tolist() == [1, 5, 14]
    for key, value in original:
        actual = data[key]
        assert torch.equal(actual, value) if torch.is_tensor(value) else actual == value
    logits = torch.linspace(-2, 2, len(expected_graphs))
    graph_index = torch.tensor(expected_graphs)
    trainer._assert_factor_logit_alignment(data, logits, graph_index)
    trainer._assert_factor_logit_alignment(data, logits, graph_index, validation=validation)


class _LocalPrimaryGraph(IdentityGraphData):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "primary_factor_index":
            return 0
        return super().__inc__(key, value, *args, **kwargs)


def test_actual_pyg_increment_policy_is_respected(trainer):
    data = Batch.from_data_list([
        _graph(5, 2, 1, cls=_LocalPrimaryGraph),
        _graph(9, 3, 2, cls=_LocalPrimaryGraph),
    ])
    assert data.primary_factor_index.tolist() == [1, 2]
    assert _prepare(trainer, data).primary_logit_index.tolist() == [1, 4]


_MISSING = object()


@pytest.mark.parametrize(("name", "value"), [
    ("factor_constraint_ids", _MISSING),
    ("factor_constraint_ids", torch.empty(0, dtype=torch.long)),
    ("primary_factor_index", _MISSING),
    ("primary_factor_index", torch.tensor([0, 1])),
    ("primary_factor_index", -1),
    ("primary_factor_index", 2),
    ("shape_id", torch.tensor([100, 101])),
    ("shape_id", 100),
    ("factor_checkable_pre", _MISSING),
    ("factor_checkable_post_gold", _MISSING),
    ("factor_satisfied_pre", _MISSING),
    ("factor_satisfied_post_gold", _MISSING),
    ("factor_types", _MISSING),
    ("factor_checkable_pre", torch.tensor([True])),
    ("factor_checkable_post_gold", torch.tensor([True])),
    ("factor_satisfied_pre", torch.tensor([1])),
    ("factor_satisfied_post_gold", torch.tensor([1])),
    ("factor_types", torch.tensor([0])),
    ("factor_checkable_pre", torch.tensor([1, 1])),
    ("factor_checkable_post_gold", torch.tensor([1, 1])),
    ("factor_satisfied_pre", torch.tensor([1., 1.])),
    ("factor_satisfied_post_gold", torch.tensor([1., 1.])),
    ("factor_types", torch.tensor([0., 1.])),
    ("factor_types", torch.tensor([-1, 1])),
    ("factor_types", torch.tensor([0, 3])),
])
def test_malformed_static_labels_keep_legacy_error(trainer, name, value):
    graph = _graph()
    if value is _MISSING:
        del graph[name]
    else:
        graph[name] = value
    assert _error(lambda: _prepare(trainer, graph)) == _error(
        lambda: _legacy_static(trainer, graph)
    )


@pytest.mark.parametrize("validate", [False, True])
def test_type_range_still_checked_without_label_validation(trainer, validate):
    graphs = [_graph(5, 2, 1), _graph(7, 2, 0)]
    graphs[1].factor_types[0] = 3
    data = Batch.from_data_list(graphs)
    message = _error(lambda: _prepare(trainer, data, validate))
    assert message.startswith("graph[1] contains factor_types outside")
    assert message == _error(lambda: _legacy_static(trainer, data, validate))


def test_unvalidated_labels_and_disabled_type_guard_remain_optional(trainer):
    graph = _graph()
    del graph.factor_checkable_pre
    assert _prepare(trainer, graph, validate=False) is None
    graph.factor_types[:] = -1
    assert trainer._prepare_factor_batch_validation(
        graph, num_factor_types=0, validate_factor_labels=False
    ) is None


@pytest.mark.parametrize("case", ["short", "long", "wrong_graph", "reordered_graphs",
                                  "nan_primary", "inf_primary"])
def test_dynamic_failures_keep_legacy_error_and_graph_identity(trainer, case):
    data = _batch()
    validation = _prepare(trainer, data)
    logits = torch.zeros(6)
    graph_index = validation.graph_index.clone()
    if case == "short":
        logits = logits[:-1]
    elif case == "long":
        logits = torch.zeros(7)
    elif case == "wrong_graph":
        graph_index[2] = 2
    elif case == "reordered_graphs":
        graph_index = graph_index.flip(0)
    elif case == "nan_primary":
        logits[2] = float("nan")  # Second graph's primary, not its batched node offset.
    else:
        logits[5] = float("inf")
    assert _error(lambda: trainer._assert_factor_logit_alignment(
        data, logits, graph_index, validation=validation
    )) == _error(lambda: trainer._assert_factor_logit_alignment(data, logits, graph_index))


def test_nonprimary_finiteness_has_unchanged_scope_and_no_gradient_effect(trainer):
    data = _batch()
    validation = _prepare(trainer, data)
    logits = torch.tensor([float("inf"), 1., 2., 3., 4., 5.], requires_grad=True)
    trainer._assert_factor_logit_alignment(data, logits, validation.graph_index)
    trainer._assert_factor_logit_alignment(
        data, logits, validation.graph_index, validation=validation
    )
    assert logits.grad is None
    logits[1:].sum().backward()
    assert torch.equal(logits.grad, torch.tensor([0., 1., 1., 1., 1., 1.]))


@pytest.mark.parametrize("length", [0, 3, 7])
def test_every_logit_requires_exactly_one_graph_index(trainer, length):
    data = _batch()
    validation = _prepare(trainer, data)
    indices = validation.graph_index[:length]
    if length > 6:
        indices = torch.cat([indices, torch.tensor([2])])
    # These malformed lengths escaped the old loop through empty all() or
    # ignored trailing entries; the prepared path now rejects them explicitly.
    trainer._assert_factor_logit_alignment(data, torch.zeros(6), indices)
    with pytest.raises(AssertionError, match="factor_graph_index length"):
        trainer._assert_factor_logit_alignment(
            data, torch.zeros(6), indices, validation=validation
        )


def test_successful_dynamic_guard_never_separates_device_batch_again(trainer, monkeypatch):
    data = _batch()
    validation = _prepare(trainer, data)
    def forbidden(*args, **kwargs):
        pytest.fail("successful dynamic validation must not reconstruct the device batch")
    monkeypatch.setattr(type(data), "to_data_list", forbidden)
    trainer._assert_factor_logit_alignment(
        data, torch.zeros(6), validation.graph_index, validation=validation
    )


@pytest.mark.parametrize("prefetch", [False, True])
def test_iterator_validates_cpu_batches_and_preserves_metadata_pairing(trainer, monkeypatch, prefetch):
    if prefetch and not torch.cuda.is_available():
        pytest.skip("CUDA prefetch requires CUDA")
    graphs = [_graph(4 + count, count, count - 1) for count in (1, 3, 2)]
    loader = DataLoader(graphs, batch_size=1, shuffle=False)
    original = trainer._prepare_factor_batch_validation
    calls = []
    def checked(data, **kwargs):
        assert data.x.device.type == "cpu"
        calls.append(data.factor_constraint_ids.numel())
        return original(data, **kwargs)
    monkeypatch.setattr(trainer, "_prepare_factor_batch_validation", checked)
    device = torch.device("cuda" if prefetch else "cpu")
    batches = trainer._iter_factor_validated_batches(
        loader, device=device, prefetch_enabled=prefetch,
        num_factor_types=3, validate_factor_labels=True,
    )
    for (data, on_device, validation), count in zip(batches, (1, 3, 2), strict=True):
        assert on_device == prefetch
        assert data.x.device.type == device.type
        assert validation.graph_index.tolist() == [0] * count
        assert validation.primary_logit_index.tolist() == [count - 1]
        trainer._assert_factor_logit_alignment(
            data, torch.zeros(count, device=device),
            torch.zeros(count, dtype=torch.long, device=device), validation=validation,
        )
    assert calls == [1, 3, 2]
