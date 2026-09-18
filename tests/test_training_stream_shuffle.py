from __future__ import annotations

import gzip
import importlib.util
import io
import json
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.loader import DataLoader

from modules.config import TrainingConfig
from modules.data_encoders import GraphStreamDataset, IdentityGraphData, ShardedGraphStreamDataset


def _graphs(start, count, shard):
    return [IdentityGraphData(x=torch.tensor([index]), y=torch.tensor([[index] * 6]),
                              marker=index, shard=shard)
            for index in range(start, start + count)]


def _shards(tmp_path, *, counts=(3, 7, 2, 5), sidecars=True):
    paths = []
    start = 0
    for shard, count in enumerate(counts):
        path = tmp_path / f"graphs-shard{shard:06d}.pt.gz"
        stream = io.BytesIO()
        torch.save(_graphs(start, count, shard), stream)
        path.write_bytes(gzip.compress(stream.getvalue()))
        if sidecars:
            path.with_suffix(path.suffix + ".json").write_text(json.dumps({"graph_count": count}))
        paths.append(path)
        start += count
    return paths, start


def _order(dataset):
    result = list(dataset)
    # Contexts continue to address the original sidecars after a permutation.
    assert all(graph.context_index == graph.marker for graph in result)
    assert all(graph.y.flatten().tolist() == [graph.marker] * 6 for graph in result)
    return [graph.marker for graph in result]


@pytest.mark.parametrize("sidecars", [False, True])
@pytest.mark.parametrize("buffer_size", [1, 4, 8192])
def test_shuffle_has_full_coverage_and_original_indices_for_uneven_shards(tmp_path, sidecars, buffer_size):
    paths, count = _shards(tmp_path, sidecars=sidecars)
    dataset = ShardedGraphStreamDataset(paths)
    dataset.configure_shuffle(seed=42, buffer_size=buffer_size)
    for epoch in range(3):
        dataset.set_epoch(epoch)
        order = _order(dataset)
        assert sorted(order) == list(range(count))
        assert len(set(order)) == count
        assert order != list(range(count))


def test_shuffle_is_epoch_deterministic_and_replays_without_prior_epochs(tmp_path):
    paths, _ = _shards(tmp_path)
    dataset = ShardedGraphStreamDataset(paths)
    dataset.configure_shuffle(seed=42, buffer_size=8)
    first = _order(dataset)
    random.seed(999)
    for _ in range(20):
        random.random()
    assert _order(dataset) == first  # Does not consume the global training RNG.
    dataset.set_epoch(1)
    second = _order(dataset)
    assert second != first

    resumed = ShardedGraphStreamDataset(paths)
    resumed.configure_shuffle(seed=42, buffer_size=8)
    resumed.set_epoch(1)
    assert _order(resumed) == second
    resumed.configure_shuffle(seed=43, buffer_size=8)
    assert _order(resumed) != second


def test_buffer_mixes_graphs_across_shard_boundaries(tmp_path):
    paths, count = _shards(tmp_path, counts=(8, 8, 8, 8))
    dataset = ShardedGraphStreamDataset(paths)
    dataset.configure_shuffle(seed=42, buffer_size=count)
    graphs = list(dataset)
    # With the buffer covering the fixture, source-shard blocks are broken up,
    # not merely reordered or shuffled independently within each shard.
    switches = sum(left.shard != right.shard for left, right in zip(graphs, graphs[1:]))
    assert switches > len(paths) - 1
    assert len({graph.shard for graph in graphs[:8]}) > 1


def test_existing_sequential_stream_and_worker_partition_are_unchanged(tmp_path, monkeypatch):
    paths, count = _shards(tmp_path)
    dataset = ShardedGraphStreamDataset(paths)
    dataset.set_epoch(7)
    assert _order(dataset) == list(range(count))
    dataset.configure_shuffle(seed=42, buffer_size=0)
    monkeypatch.setattr("modules.data_encoders.get_worker_info", lambda: SimpleNamespace(id=1, num_workers=2))
    assert _order(dataset) == list(range(1, count, 2))


def test_shuffled_stream_rejects_worker_processes(tmp_path, monkeypatch):
    paths, _ = _shards(tmp_path)
    dataset = ShardedGraphStreamDataset(paths)
    dataset.configure_shuffle(seed=42, buffer_size=8)
    monkeypatch.setattr("modules.data_encoders.get_worker_info", lambda: SimpleNamespace(id=0, num_workers=1))
    with pytest.raises(RuntimeError, match="num_workers=0"):
        list(dataset)


def test_shuffle_validates_count_manifest_before_using_its_offsets(tmp_path):
    paths, _ = _shards(tmp_path)
    paths[1].with_suffix(paths[1].suffix + ".json").write_text(json.dumps({"graph_count": 8}))
    dataset = ShardedGraphStreamDataset(paths)
    dataset.configure_shuffle(seed=42, buffer_size=8192)
    with pytest.raises(ValueError, match="Graph count differs"):
        list(dataset)


def test_monolithic_stream_shuffle_retains_contexts_and_all_rows(tmp_path):
    path = tmp_path / "graphs.pkl"
    with path.open("wb") as stream:
        for graph in _graphs(0, 20, 0):
            pickle.dump(graph, stream)
    dataset = GraphStreamDataset(path)
    assert _order(dataset) == list(range(20))
    dataset.configure_shuffle(seed=42, buffer_size=8)
    order = _order(dataset)
    assert sorted(order) == list(range(20))
    assert order != list(range(20))
    dataset.set_epoch(2)
    assert _order(dataset) != order


def test_training_config_shuffle_is_explicit_and_backward_compatible():
    assert TrainingConfig.from_mapping({}).stream_shuffle_buffer_size == 0
    configured = TrainingConfig.from_mapping({"stream_shuffle_buffer_size": 8192})
    assert configured.to_dict()["stream_shuffle_buffer_size"] == 8192
    with pytest.raises(ValueError, match="num_workers=0"):
        configured.updated(num_workers=1)
    for value in (-1, 1.5, True, None):
        with pytest.raises(ValueError, match="non-negative integer"):
            TrainingConfig.from_mapping({"stream_shuffle_buffer_size": value})


def test_shuffled_context_alignment_survives_pyg_batching(tmp_path):
    path = tmp_path / "uneven-nodes.pt"
    graphs = _graphs(0, 12, 0)
    for graph in graphs:
        graph.x = torch.full((1 + graph.marker % 5,), graph.marker, dtype=torch.long)
    torch.save(graphs, path)
    dataset = ShardedGraphStreamDataset([path])
    dataset.configure_shuffle(seed=42, buffer_size=8)

    module_path = Path(__file__).resolve().parents[1] / "src/07_train.py"
    spec = importlib.util.spec_from_file_location("shuffle_training_alignment", module_path)
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    visited = []
    for batch in DataLoader(dataset, batch_size=4):
        original_indices = training._batch_int_attr(batch, "context_index", batch.num_graphs)
        assert original_indices == batch.marker.tolist()
        visited.extend(original_indices)
    assert sorted(visited) == list(range(12))
