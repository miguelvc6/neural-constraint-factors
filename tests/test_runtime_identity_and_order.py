from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from modules.class_hierarchy import sha256_file
from modules.data_encoders import GraphStreamDataset
from modules.evaluation_artifacts import build_predictions_frame, load_and_validate_predictions, write_prediction_artifacts
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.repair_eval import PAPER_METRIC_KEYS
from modules.training_utils import load_graph_dataset


ROOT = Path(__file__).resolve().parents[1]


def _metric_instance():
    return {"events": {key: {"numerator": 0, "denominator": 1} for key in PAPER_METRIC_KEYS}}


def _module(filename):
    name = "runtime_regression_" + filename.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _registry(path, *, value="P8"):
    pd.DataFrame({"registry_json": [json.dumps({"fixture": {
        "constraint_family": "inverse", "constraint_family_supported": True,
        "constrained_property": "P7", "param_predicates": ["P2306"],
        "param_objects": [value]}})]}).to_parquet(path)


def _identity_sources(tmp_path):
    registry = tmp_path / "registry.parquet"
    _registry(registry)
    encoder = tmp_path / "globalintencoder.txt"
    encoder.write_bytes(b"semantic interner fixture")
    contract = {"representation_version": 2, "registry_sha256": sha256_file(registry),
                "semantic_interner_sha256": sha256_file(encoder)}
    (tmp_path / "identity_contract.json").write_text(json.dumps(contract))
    dataset = tmp_path / "df_val.parquet"
    pd.DataFrame({"row": [0]}).to_parquet(dataset)
    return registry, dataset, contract


def test_evaluator_rejects_changed_registry_before_loading_constraints(tmp_path, monkeypatch):
    registry, _dataset, contract = _identity_sources(tmp_path)
    CandidateConstraintEvaluator(str(registry), encoder=None, assume_complete=True,
        constraint_scope="local", use_encoded_ids=False, hierarchy_path=None, identity_contract=contract)
    _registry(registry, value="P9")
    monkeypatch.setattr("modules.reranker_eval._load_registry", lambda _: pytest.fail("loaded unbound registry"))
    with pytest.raises(ValueError, match="Runtime constraint registry"):
        CandidateConstraintEvaluator(str(registry), encoder=None, assume_complete=True,
            constraint_scope="local", use_encoded_ids=False, hierarchy_path=None, identity_contract=contract)


def test_identity_evaluator_requires_registry_contract(tmp_path):
    registry, _dataset, _contract = _identity_sources(tmp_path)
    with pytest.raises(ValueError, match="requires a dataset identity contract"):
        CandidateConstraintEvaluator(str(registry), encoder=SimpleNamespace(representation_version=2),
            assume_complete=True, constraint_scope="local", use_encoded_ids=True, hierarchy_path=None)


def test_eval_registry_override_rejected_even_without_strict_flag(tmp_path, monkeypatch):
    module = _module("09_eval.py")
    dataset_dir = tmp_path / "data/interim/fixture_minocc100"
    dataset_dir.mkdir(parents=True)
    _identity_sources(dataset_dir)
    _registry(dataset_dir.parent / "constraint_registry_override.parquet", value="P9")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Runtime constraint registry"):
        module._maybe_prepare_global_support("fixture_minocc100", 100, split="val", none_class=0,
                                             strict=False, registry_dataset="override")


def test_identity_artifact_write_and_replay_bind_actual_registry_and_val_split(tmp_path):
    registry, dataset, contract = _identity_sources(tmp_path)
    rows = [SimpleNamespace(constraint_id=1, constraint_type="inverse", subject=1, predicate=7, object=2)]
    slots = torch.tensor([[2, 8, 1, 0, 0, 0]])
    frame = build_predictions_frame(slots, rows=rows, kinds=["inverse"], metric_instances=[_metric_instance()])
    kwargs = dict(dataset_path=dataset, graph_paths=[], dataset_variant="fixture", split="val", registry_path=registry)
    path, manifest_path, manifest = write_prediction_artifacts(tmp_path / "predictions", frame,
        config_path=None, checkpoint_path=None, **kwargs)
    assert manifest["split"] == manifest["dataset"]["split"] == "val"
    assert manifest["runtime_registry"]["sha256"] == contract["registry_sha256"]
    actual, _ = load_and_validate_predictions(path, rows=rows, **kwargs)
    torch.testing.assert_close(actual, slots)
    with pytest.raises(ValueError, match="split"):
        load_and_validate_predictions(path, rows=rows, **{**kwargs, "split": "test"})
    with pytest.raises(ValueError, match="actual runtime registry"):
        load_and_validate_predictions(path, rows=rows, **{**kwargs, "registry_path": None})
    manifest["runtime_registry"]["sha256"] = "different"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="registry identities"):
        load_and_validate_predictions(path, rows=rows, **kwargs)
    _registry(registry, value="P9")
    with pytest.raises(ValueError, match="Runtime constraint registry"):
        load_and_validate_predictions(path, rows=rows, **kwargs)
    with pytest.raises(ValueError, match="Runtime constraint registry"):
        write_prediction_artifacts(tmp_path / "invalid", frame, config_path=None, checkpoint_path=None, **kwargs)
    assert not (tmp_path / "invalid" / "predictions.parquet").exists()


def test_eval_persistence_forwards_actual_split(tmp_path):
    module = _module("09_eval.py")
    registry, dataset, _contract = _identity_sources(tmp_path)
    rows = [SimpleNamespace(constraint_id=1, constraint_type="inverse", subject=1, predicate=7, object=2)]
    slots = torch.tensor([[2, 8, 1, 0, 0, 0]])
    graph = Data(x=torch.zeros((1, 1)), edge_index=torch.empty((2, 0), dtype=torch.long), y=slots)
    graph.constraint_type = "inverse"
    module._run_and_save(None, [graph], torch.device("cpu"), tmp_path / "evaluation",
        precomputed_predictions=slots, prediction_rows=rows,
        postprocess_state={"paper_metric_instances": [_metric_instance()]},
        artifact_context={"dataset_path": dataset, "graph_paths": [], "dataset_variant": "fixture",
                          "split": "val", "registry_path": registry})
    replayed, manifest = load_and_validate_predictions(tmp_path / "evaluation/predictions.parquet",
        rows=rows, dataset_path=dataset, graph_paths=[], dataset_variant="fixture", split="val", registry_path=registry)
    assert manifest["split"] == "val"
    torch.testing.assert_close(replayed, slots)


class _Proposal:
    def eval(self):
        return self

    def forward_for_evaluation(self, batch):
        return {"edit_logits": torch.zeros((batch.num_graphs, 6, 20))}


class _Scorer:
    num_target_ids = 20

    def eval(self):
        return self

    def encode_graphs(self, batch):
        return torch.zeros((batch.num_graphs, 1))

    def score_candidates_packed(self, graph_emb, candidates, graph_index):
        return torch.zeros(len(candidates))


@pytest.mark.parametrize("num_workers", [0, 2])
def test_reranker_multiworker_predictions_return_in_context_order(tmp_path, monkeypatch, num_workers):
    if num_workers:
        from multiprocessing.connection import Listener
        try:
            with Listener(family="AF_UNIX"):
                pass
        except PermissionError:
            pytest.skip("Sandbox does not permit PyTorch worker IPC sockets")
    # Keep this CPU fixture single-threaded before forking workers.
    torch.set_num_threads(1)
    module = _module("08_train_reranker.py")
    base_path = tmp_path / "test_graph.pt"
    for shard in range(2):
        graphs = [Data(x=torch.zeros((1, 1)), edge_index=torch.empty((2, 0), dtype=torch.long),
                       y=torch.tensor([[i + 1, 7, 8, 0, 0, 0]])) for i in range(shard * 3, shard * 3 + 3)]
        torch.save(graphs, tmp_path / f"test_graph-shard{shard:03d}.pt")
    base_path.with_suffix(".pt.manifest.json").write_text(json.dumps({"graph_count": 6, "sharded": True}))
    contexts = [SimpleNamespace(subject=i + 1) for i in range(6)]
    observed_order = []

    def build(*, context, **kwargs):
        observed_order.append(context.subject)
        return [(context.subject, 7, 8, 0, 0, 0)], None

    monkeypatch.setattr(module, "_build_candidates", build)
    coverage = {}
    cfg = SimpleNamespace(batch_size=2, num_workers=num_workers, pin_memory=False, topk_candidates=1,
                          topk_per_slot=1, prediction_include_gold=False)
    data = load_graph_dataset(base_path)
    if not num_workers:
        graphs = list(data)
        data = [graphs[index] for index in (0, 2, 1, 3, 4, 5)]
    predictions = module._predict_reranker_edits(model=_Scorer(), proposal_model=_Proposal(),
        data=data, contexts=contexts, rows=contexts,
        heuristics=SimpleNamespace(placeholder_ids={}), evaluator=None, device=torch.device("cpu"),
        cfg=cfg, candidate_coverage=coverage)
    assert observed_order != list(range(1, 7)), "fixture must exercise reordered multiworker delivery"
    assert [prediction["add"][0] for prediction in predictions] == list(range(1, 7))
    assert coverage["rows"] == coverage["exact_gold_present"] == 6
