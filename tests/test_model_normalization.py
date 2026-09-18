"""Normalization choices preserve old checkpoints and support stable inference."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch_geometric.data import Batch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from modules.config import ModelConfig
from modules.data_encoders import IdentityGraphData
from modules.models import build_model


def _config(model_name: str, use_edges: bool, **overrides) -> ModelConfig:
    return ModelConfig.from_mapping({
        "model": model_name,
        "encoding": "node_id",
        "num_layers": 3,
        "num_embedding_size": 8,
        "hidden_channels": 16,
        "head_hidden": 16,
        "dropout": 0.0,
        "use_edge_attributes": use_edges,
        "entity_class_ids": [0, 2, 7],
        "predicate_class_ids": [0, 5],
        "num_factor_types": 1,
        "pressure_enabled": model_name == "GIN_PRESSURE",
        **overrides,
    })


def _graph(offset: int = 0, *, factor_type: int = 0) -> IdentityGraphData:
    edges = torch.tensor([[0, 1, 3, 3, 3], [1, 2, 1, 0, 2]])
    graph = IdentityGraphData(
        x=torch.tensor([2 + offset, 5, 7 + offset, 9]),
        edge_index=edges,
        edge_type=torch.tensor([0, 1, 4, 5, 6]),
        edge_index_non_flattened=edges.clone(),
        edge_attr_non_flattened=torch.tensor([1, 1, 1, 1, 1]),
        y=torch.tensor([[2, 5, 7, 0, 0, 0]]),
    )
    graph.factor_node_index = torch.tensor([3])
    graph.is_factor_node = torch.tensor([False, False, False, True])
    graph.factor_types = torch.tensor([factor_type])
    graph.factor_checkable_pre = torch.tensor([True])
    return graph


@pytest.mark.parametrize("model_name", ["GIN", "GIN_PRESSURE"])
@pytest.mark.parametrize("use_edges", [False, True])
def test_default_normalization_preserves_batchnorm_checkpoint(model_name, use_edges):
    config = _config(model_name, use_edges)
    assert config.normalization == "batch"
    torch.manual_seed(41)
    model = build_model(model_name, 32, config)
    old_state = model.state_dict()

    # These are the original GIN/GINE state paths, including BatchNorm buffers.
    for layer in range(2):
        norm = model.mp_layers[layer].nn[2]
        assert type(norm) is nn.BatchNorm1d
        assert {f"mp_layers.{layer}.nn.2.{name}" for name in (
            "weight", "bias", "running_mean", "running_var", "num_batches_tracked"
        )}.issubset(old_state)
        norm.running_mean.fill_(layer + 0.25)
        norm.running_var.fill_(layer + 1.5)
        norm.num_batches_tracked.fill_(17)

    # Historical checkpoint config mappings omit the new option entirely.
    old_config = config.to_dict()
    old_config.pop("normalization")
    restored = build_model(model_name, 32, ModelConfig.from_mapping(old_config))
    result = restored.load_state_dict(old_state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert tuple(restored.state_dict()) == tuple(old_state)
    for key, value in old_state.items():
        assert torch.equal(restored.state_dict()[key], value), key

    # Explicit batch selection leaves initialization and checkpoint layout intact.
    torch.manual_seed(41)
    explicit = build_model(model_name, 32, config.updated(normalization="batch"))
    assert tuple(explicit.state_dict()) == tuple(old_state)
    assert all(type(layer.nn[2]) is nn.BatchNorm1d for layer in explicit.mp_layers)
    for key, value in model.named_parameters():
        assert torch.equal(dict(explicit.named_parameters())[key], value), key
    model.eval()
    restored.eval()
    batch = Batch.from_data_list([_graph(), _graph(3)])
    with torch.no_grad():
        torch.testing.assert_close(
            model.forward_for_evaluation(batch)["edit_logits"],
            restored.forward_for_evaluation(batch)["edit_logits"],
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("model_name,grouped", [
    ("GIN", False), ("GIN_PRESSURE", False), ("GIN_PRESSURE", True),
])
@pytest.mark.parametrize("use_edges", [False, True])
def test_layer_norm_is_independent_of_mode_and_batch_neighbors(model_name, grouped, use_edges):
    torch.manual_seed(12)
    grouped_config = {
        "num_layers": 4,
        "num_factor_types": 3,
        "active_factor_type_ids": [0, 2],
        "factor_executor_impl": "per_type_grouped_v2",
        "gold_edit_embedding_mode": "compact",
        "pressure_module_sharing": "per_type",
        "pressure_type_conditioning": "concat",
    } if grouped else {}
    config = _config(model_name, use_edges, normalization="layer", **grouped_config)
    assert ModelConfig.from_mapping(config.to_dict()).normalization == "layer"
    model = build_model(model_name, 32, config)
    assert all(type(layer.nn[2]) is nn.LayerNorm for layer in model.mp_layers)
    assert not any(isinstance(module, nn.BatchNorm1d) for module in model.modules())
    graph = _graph()
    mixed = Batch.from_data_list([graph, _graph(3, factor_type=2 if grouped else 0)])
    with torch.no_grad():
        model.train()
        training = model(mixed)
        model.eval()
        evaluation = model(mixed)
        single = model(Batch.from_data_list([graph]))
    for key in ("edit_logits", "node_emb", "graph_emb", "factor_logits_pre", "factor_logits_post_gold"):
        torch.testing.assert_close(training[key], evaluation[key], rtol=0, atol=0)
    torch.testing.assert_close(single["edit_logits"][0], evaluation["edit_logits"][0])
    torch.testing.assert_close(single["factor_logits_pre"][0], evaluation["factor_logits_pre"][0])
    torch.testing.assert_close(single["factor_logits_post_gold"][0], evaluation["factor_logits_post_gold"][0])


@pytest.mark.parametrize("value", ["none", "group", "", None, 3])
def test_invalid_normalization_is_rejected(value):
    with pytest.raises(ValueError, match="normalization must be"):
        ModelConfig.from_mapping({"normalization": value})
    with pytest.raises(ValueError, match="normalization must be"):
        build_model("GIN", 32, ModelConfig(normalization=value))


def test_normalization_mapping_accepts_case_insensitive_explicit_choice():
    assert ModelConfig.from_mapping({"normalization": "Layer"}).normalization == "layer"


def test_strict_initialization_defaults_old_checkpoint_to_batch_and_rejects_layer(tmp_path):
    spec = importlib.util.spec_from_file_location("train_07_normalization_tests", SRC / "07_train.py")
    assert spec is not None and spec.loader is not None
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)

    config = _config("GIN", True, dataset_variant="normalization_fixture")
    source = build_model("GIN", 32, config)
    old_config = config.to_dict()
    old_config.pop("normalization")
    checkpoint = tmp_path / "checkpoint.pth"
    torch.save({"model_state": source.state_dict(), "model_cfg": old_config}, checkpoint)
    restored = build_model("GIN", 32, config)
    training._strict_initialize_model(
        restored, model_cfg=config, config_path=tmp_path / "config.json",
        checkpoint_reference=str(checkpoint),
    )
    for name, value in source.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name

    layer_config = config.updated(normalization="layer")
    layer_model = build_model("GIN", 32, layer_config)
    with pytest.raises(ValueError, match="normalization"):
        training._strict_initialize_model(
            layer_model, model_cfg=layer_config, config_path=tmp_path / "config.json",
            checkpoint_reference=str(checkpoint),
        )
