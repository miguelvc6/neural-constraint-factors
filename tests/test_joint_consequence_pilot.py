"""Contract checks for the paired warm-start consequence pilot."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/train_joint_consequence_pilot.py"
SPEC = importlib.util.spec_from_file_location("joint_consequence_pilot_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)
PROBE = SCRIPT.with_name("train_factor_consequence_probe.py")
PROBE_SPEC = importlib.util.spec_from_file_location("frozen_consequence_probe_tested", PROBE)
assert PROBE_SPEC is not None and PROBE_SPEC.loader is not None
probe = importlib.util.module_from_spec(PROBE_SPEC)
PROBE_SPEC.loader.exec_module(probe)


class FakeCache:
    def __init__(self, rows):
        self._rows = rows

    def rows(self, split):
        for row in self._rows:
            if row["identity"]["split"] == split:
                yield row


def test_subset_selection_is_independent_of_candidate_labels() -> None:
    rows = [
        {"identity": {"split": "train", "split_row_index": index,
                      "constraint_type": family, "source_key": f"{family}:{index}"},
         "candidate_outcome": torch.tensor([[index % 3]])}
        for family in ("single", "inverse") for index in range(10)
    ]
    selected, receipt = pilot.select_rows(FakeCache(rows), "train", 3, 91427)
    assert receipt["rows"] == 6
    keys = [row["identity"]["source_key"] for row in selected]
    for row in rows:
        row["candidate_outcome"][:] = (int(row["candidate_outcome"][0, 0]) + 1) % 3
    repeated, repeated_receipt = pilot.select_rows(FakeCache(rows), "train", 3, 91427)
    assert [row["identity"]["source_key"] for row in repeated] == keys
    assert repeated_receipt["source_keys_sha256"] == receipt["source_keys_sha256"]


def test_capped_validation_sampler_keeps_small_family_without_label_selection() -> None:
    rows = [
        {"identity": {"split": "val", "split_row_index": index,
                      "constraint_type": family, "source_key": f"{family}:{index}"},
         "candidate_outcome": torch.tensor([[index % 3]])}
        for family, size in (("conflictWith", 5), ("oneOf", 2))
        for index in range(size)
    ]
    try:
        pilot.select_rows(FakeCache(rows), "val", 4, 91427)
    except ValueError as error:
        assert "oneOf" in str(error)
    else:
        raise AssertionError("Strict sampler accepted an undersized family")
    selected, receipt = pilot.select_rows(
        FakeCache(rows), "val", 4, 91427, allow_capped=True
    )
    assert len(selected) == 6
    assert receipt["actual_per_family"] == {"conflictWith": 4, "oneOf": 2}
    assert receipt["capped_families"] == {"oneOf": 2}
    keys = [row["identity"]["source_key"] for row in selected]
    for row in rows:
        row["candidate_outcome"][:] = 2
    repeated, repeated_receipt = pilot.select_rows(
        FakeCache(rows), "val", 4, 91427, allow_capped=True
    )
    assert [row["identity"]["source_key"] for row in repeated] == keys
    assert repeated_receipt == receipt


def test_b0_scope_pooling_backpropagates_to_aligned_base_nodes() -> None:
    graph = SimpleNamespace(
        factor_node_index=torch.tensor([3]),
        edge_index=torch.tensor([[3, 3, 3], [0, 1, 2]]),
        edge_type=torch.tensor([4, 5, 6]),
    )
    nodes = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    features = pilot.differentiable_b0_scope(graph, nodes, base_count=3)
    assert features.shape == (1, 9)
    features[0, :6].sum().backward()
    torch.testing.assert_close(nodes.grad, torch.ones_like(nodes))


def test_live_head_inputs_match_frozen_contract_and_keep_encoder_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    row = {
        "candidate_outcome": torch.tensor([[0, 1], [1, 2]]),
        "factor_type": torch.tensor([0, 1]),
        "factor_metadata": torch.tensor([[1.0], [2.0]]),
        "candidate_edit": torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
        "a1_factor_states": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "b0_scope_features": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        "b0_graph": torch.tensor([7.0, 8.0]),
    }
    stats = {"types": [0, 1], "normalizers": {
        name: {"mean": torch.zeros(value.shape[-1]), "std": torch.ones(value.shape[-1])}
        for name, value in row.items() if name in (
            "factor_metadata", "candidate_edit", "a1_factor_states",
            "b0_scope_features", "b0_graph")
    }}
    for kind, live_name in (("a1", "a1_factor_states"), ("b0", "b0_scope_features")):
        expected, expected_family, expected_labels = probe.prepare_row(
            row, kind, stats, torch.device("cpu")
        )
        live = dict(row)
        live[live_name] = row[live_name].to(device).detach().requires_grad_()
        actual, family, labels = pilot.prepare_joint_row(live, kind, stats, device)
        torch.testing.assert_close(actual.cpu(), expected)
        torch.testing.assert_close(family.cpu(), expected_family)
        torch.testing.assert_close(labels.cpu(), expected_labels)
        actual.sum().backward()
        assert live[live_name].grad is not None
        assert bool((live[live_name].grad != 0).all())


def test_frozen_batchnorm_keeps_running_stats_while_dropout_trains() -> None:
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Dropout(0.2))
    head = torch.nn.Linear(3, 1)
    pilot.set_training_mode(model, head, "frozen")
    assert not model[0].training
    assert model[1].training
    assert head.training
    before = model[0].running_mean.clone()
    model(torch.ones(4, 3))
    torch.testing.assert_close(model[0].running_mean, before)


def test_consequence_pretraining_precedes_imitation_anchor() -> None:
    assert pilot.imitation_weight_for_epoch(1, 1, 0.1) == 0.0
    assert pilot.imitation_weight_for_epoch(2, 1, 0.1) == 0.1


def test_train_constant_factor_dimension_cannot_amplify_live_gradient() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor = torch.tensor([[0.01, 1.0]], device=device, requires_grad=True)
    row = {
        "candidate_outcome": torch.tensor([[1]]),
        "factor_type": torch.tensor([0]),
        "factor_metadata": torch.tensor([[0.0]]),
        "candidate_edit": torch.tensor([[0.0]]),
        "a1_factor_states": factor,
    }
    stats = {"types": [0], "mask_std_at_or_below": 1e-4, "normalizers": {
        "factor_metadata": {"mean": torch.zeros(1), "std": torch.ones(1)},
        "candidate_edit": {"mean": torch.zeros(1), "std": torch.ones(1)},
        "a1_factor_states": {"mean": torch.zeros(2),
                              "std": torch.tensor([1e-5, 1.0])},
    }}
    features, _, _ = pilot.prepare_joint_row(row, "a1", stats, device)
    assert features[0, -2].item() == 0.0
    features.sum().backward()
    assert factor.grad[0, 0].item() == 0.0
    assert factor.grad[0, 1].item() == 1.0


def test_pressure_ablation_accepts_independent_off_parent_and_disables_messages() -> None:
    model = SimpleNamespace(_pressure_enabled=True)
    pilot.set_pressure_mode(model, "a1", "off")
    assert model._pressure_enabled is False
    import pytest
    pilot.set_pressure_mode(model, "a1", "off")
    assert model._pressure_enabled is False
    with pytest.raises(ValueError, match="pressure-enabled parent"):
        pilot.set_pressure_mode(model, "a1", "on")
    with pytest.raises(ValueError, match="requires an A1 parent"):
        pilot.set_pressure_mode(SimpleNamespace(_pressure_enabled=True), "b0", "off")
