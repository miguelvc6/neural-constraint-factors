"""CPU integration check of final configs and real graphs; no learning or checkpoints."""
from __future__ import annotations

import argparse
import gc
from itertools import islice
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch_geometric.data import Batch

from modules.class_hierarchy import sha256_file
from modules.config import ModelConfig
from modules.data_encoders import graph_dataset_filename, infer_node_feature_spec
from modules.models import build_model
from modules.reranker import RerankerConfig, build_reranker
from modules.semantics_provenance import validate_graph_semantics
from modules.training_utils import load_graph_dataset


NAMES = {
    "Direct-Passive": "b0_eswc_reproduction",
    "Direct-Factor": "a1_factorized_imitation_compact_grouped",
    "Candidate-C": "m1c_safe_factor_chooser_compact_grouped",
    "Candidate-DP": "m1d_safe_factor_direct_compact_grouped",
    "Candidate-SR": "g0_globalfix_reference_v2",
}


def config(variant, name):
    path = ROOT / "models" / f"{NAMES[name]}__{variant}__node_id/config.json"
    return json.loads(path.read_text()), {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}


def resolve_model_config(payload, graphs, *, reranker=False):
    cfg = ModelConfig.from_mapping(payload["model_config"])
    use_embeddings, feature_dim, _dtype, roles = infer_node_feature_spec(graphs)
    cfg = cfg.updated(use_node_embeddings=use_embeddings, use_role_embeddings=roles.enabled,
                      num_role_types=roles.num_types if roles.enabled else 0,
                      num_embedding_size=cfg.num_embedding_size if use_embeddings else feature_dim)
    if cfg.constraint_representation == "eswc_passive":
        cfg = cfg.updated(num_factor_types=0)
    if reranker:
        cfg = cfg.updated(model=payload["proposal_config"].get("model", "GIN"))
    return cfg


def inputs(graphs, *, gold):
    result = [graph.clone() for graph in graphs]
    if not gold:
        for graph in result:
            del graph.y
    return Batch.from_data_list(result)


def check_logits(output, model, count):
    logits = output["edit_logits"]
    assert tuple(logits.shape) == (count, 6, model.num_target_ids)
    for slot in range(6):
        allowed = model.predicate_class_ids if slot in (1, 4) else model.entity_class_ids
        valid = torch.zeros(model.num_target_ids, dtype=torch.bool)
        valid[allowed] = True
        assert torch.isfinite(logits[:, slot, valid]).all()
        assert (logits[:, slot, ~valid] == model._mask_fill_value).all()
        assert valid[logits[:, slot].argmax(-1)].all()
    assert model.subject_add_head.out_features == len(model.entity_class_ids)
    assert model.object_del_head.out_features == len(model.entity_class_ids)
    assert model.predicate_add_head.out_features == len(model.predicate_class_ids)
    return list(logits.shape)


def ordinary_forward_smoke(model, graphs):
    model.eval()
    with torch.inference_mode():
        without_gold = model.forward_for_evaluation(inputs(graphs, gold=False))
        shape = check_logits(without_gold, model, len(graphs))
        assert without_gold["factor_logits_post_gold"] is None
        single = model.forward_for_evaluation(inputs(graphs[:1], gold=False))
        torch.testing.assert_close(single["edit_logits"][0], without_gold["edit_logits"][0],
                                   rtol=1e-4, atol=1e-5)
        ordinary = model(inputs(graphs, gold=True))
        torch.testing.assert_close(ordinary["edit_logits"], without_gold["edit_logits"], rtol=1e-4, atol=1e-5)
        post = ordinary["factor_logits_post_gold"]
        if model._constraint_representation == "factorized":
            assert post is not None and torch.isfinite(post).all()
            assert post.numel() == sum(graph.factor_types.numel() for graph in graphs)
            assert model._gold_edit_projection.in_features == 6 * model.head_hidden
        else:
            assert post is None
    return {"output_shape": shape, "entity_head_classes": len(model.entity_class_ids),
            "predicate_head_classes": len(model.predicate_class_ids),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "post_gold_factors": 0 if post is None else post.numel(),
            "batched_single_parity": True, "inference_without_targets": True,
            "output_masks_valid": True, "post_gold_leaves_edit_logits_unchanged": True}


def unexpressible_forward_smoke(model, graph):
    """Real broader evaluation targets must never enter gold embeddings."""
    assert (graph.y < 0).any(), "Expected an actual unexpressible held-out target"
    model.eval()
    with torch.inference_mode():
        with_targets = model.forward_for_evaluation(inputs([graph], gold=True))
        without_targets = model.forward_for_evaluation(inputs([graph], gold=False))
        shape = check_logits(with_targets, model, 1)
        torch.testing.assert_close(with_targets["edit_logits"], without_targets["edit_logits"], rtol=0, atol=0)
        assert with_targets["factor_logits_post_gold"] is None
        assert without_targets["factor_logits_post_gold"] is None
    return {"source_index": int(graph.source_index), "target_slots": graph.y.reshape(-1).tolist(),
            "output_shape": shape, "identical_with_negative_targets_or_no_targets": True,
            "output_masks_valid": True, "post_gold_not_executed": True}


def scoring_smoke(model, graph_embedding, graphs):
    gold0 = graphs[0].y.reshape(-1)
    swapped = torch.cat((gold0[3:], gold0[:3]))
    assert not torch.equal(gold0, swapped)
    candidates = torch.stack((gold0, swapped, graphs[1].y.reshape(-1)))
    graph_ids = torch.tensor([0, 0, 1])
    with torch.inference_mode():
        packed = model.score_candidates_packed(graph_embedding, candidates, graph_ids)
        independent = torch.cat((model.score_candidates(graph_embedding[0], candidates[:2]),
                                 model.score_candidates(graph_embedding[1], candidates[2:])))
        torch.testing.assert_close(packed, independent, rtol=1e-5, atol=1e-6)
        assert torch.isfinite(packed).all()
    return {"packed_independent_score_parity": True, "candidate_rows": len(candidates),
            "scores": packed.tolist(), "candidate_slots": candidates.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="bounded_identity_v2_minocc100")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20260916)
    started = time.monotonic()
    dataset = ROOT / "data/interim" / args.variant
    processed = ROOT / "data/processed" / args.variant
    identity = json.loads((dataset / "identity_contract.json").read_text())
    vocabulary = json.loads((dataset / "target_vocabs.json").read_text())
    assert sha256_file(dataset / "target_vocabs.json") == identity["output_vocabulary_sha256"]
    configs, config_identities = {}, {}
    for name in NAMES:
        configs[name], config_identities[name] = config(args.variant, name)
        assert configs[name]["identity_contract"] == identity
        for key in ("entity_class_ids", "predicate_class_ids"):
            assert configs[name]["model_config"][key] == vocabulary[key]
    graph_paths = {representation: processed / graph_dataset_filename("train", "node_id",
        constraint_representation=representation) for representation in ("eswc_passive", "factorized")}
    broader_paths = {representation: processed / graph_dataset_filename("val_unexpressible", "node_id",
        constraint_representation=representation) for representation in graph_paths}
    graph_provenance = validate_graph_semantics([*graph_paths.values(), *broader_paths.values()])
    assert graph_provenance["identity"] == identity
    graphs = {representation: list(islice(iter(load_graph_dataset(path)), 2))
              for representation, path in graph_paths.items()}
    assert all(len(values) == 2 for values in graphs.values())
    broader = {representation: next(iter(load_graph_dataset(path))) for representation, path in broader_paths.items()}
    assert int(broader["eswc_passive"].source_index) == int(broader["factorized"].source_index)
    assert [int(graph.source_index) for graph in graphs["eswc_passive"]] == [int(graph.source_index) for graph in graphs["factorized"]]
    results = {}
    passive_cfg = resolve_model_config(configs["Direct-Passive"], graphs["eswc_passive"])
    model = build_model(passive_cfg.model, identity["input_features"], passive_cfg)
    results["Direct-Passive"] = ordinary_forward_smoke(model, graphs["eswc_passive"])
    results["Direct-Passive"]["unexpressible_evaluation"] = unexpressible_forward_smoke(model, broader["eswc_passive"])
    del model
    gc.collect()
    factor_cfg = resolve_model_config(configs["Direct-Factor"], graphs["factorized"])
    for other in ("Candidate-C", "Candidate-DP"):
        assert resolve_model_config(configs[other], graphs["factorized"]).to_dict() == factor_cfg.to_dict()
    model = build_model(factor_cfg.model, identity["input_features"], factor_cfg)
    results["Direct-Factor"] = ordinary_forward_smoke(model, graphs["factorized"])
    results["Direct-Factor"]["unexpressible_evaluation"] = unexpressible_forward_smoke(model, broader["factorized"])
    results["Candidate-DP"] = {**results["Direct-Factor"], "same_configured_architecture_as": "Direct-Factor",
                               "scope": "shared forward path; candidate-objective loss covered by unit tests"}
    model.enable_chooser()
    model.eval()
    results["Candidate-C"] = ordinary_forward_smoke(model, graphs["factorized"])
    results["Candidate-C"]["unexpressible_evaluation"] = unexpressible_forward_smoke(model, broader["factorized"])
    with torch.inference_mode():
        embedding = model.forward_for_evaluation(inputs(graphs["factorized"], gold=False))["graph_emb"]
        assert model._chooser_head[0].in_features == 7 * model.head_hidden
        results["Candidate-C"].update(scoring_smoke(model, embedding, graphs["factorized"]))
        targets = graphs["factorized"][0].y.reshape(1, 6)
        swapped = torch.cat((targets[:, 3:], targets[:, :3]), dim=1)
        representations = model._gold_edit_representation(torch.cat((targets, swapped)), torch.tensor([0, 1]))
        assert not torch.equal(representations[0], representations[1])
        results["Candidate-C"]["post_gold_action_swap_max_difference"] = float((representations[0] - representations[1]).abs().max())
    del model, embedding
    gc.collect()
    sr_cfg = resolve_model_config(configs["Candidate-SR"], graphs["factorized"], reranker=True)
    model = build_reranker(num_input_graph_nodes=identity["input_features"], model_cfg=sr_cfg,
        reranker_cfg=RerankerConfig.from_mapping(configs["Candidate-SR"].get("reranker_config")))
    model.eval()
    results["Candidate-SR"] = ordinary_forward_smoke(model.graph_encoder, graphs["factorized"])
    results["Candidate-SR"]["unexpressible_evaluation"] = unexpressible_forward_smoke(model.graph_encoder, broader["factorized"])
    with torch.inference_mode():
        embedding = model.encode_graphs(inputs(graphs["factorized"], gold=False))
        results["Candidate-SR"].update(scoring_smoke(model, embedding, graphs["factorized"]))
        broader_with_targets = model.encode_graphs(inputs([broader["factorized"]], gold=True))
        broader_without_targets = model.encode_graphs(inputs([broader["factorized"]], gold=False))
        torch.testing.assert_close(broader_with_targets, broader_without_targets, rtol=0, atol=0)
        results["Candidate-SR"]["unexpressible_evaluation"]["reranker_embedding_target_independent"] = True
    results["Candidate-SR"]["graph_encoder_parameters"] = results["Candidate-SR"]["parameters"]
    results["Candidate-SR"]["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    results["Candidate-SR"]["trainable_parameters"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    results["Candidate-SR"]["resolved_graph_model_config"] = sr_cfg.to_dict()
    payload = {"status": "passed", "variant": args.variant, "device": "cpu", "seed": 20260916,
        "torch_version": torch.__version__, "script_sha256": sha256_file(Path(__file__)),
        "model_code_sha256": {name: sha256_file(ROOT / name) for name in
            ("src/modules/models.py", "src/modules/reranker.py", "src/modules/config.py")},
        "identity_contract": identity, "configs": config_identities,
        "graph_provenance": graph_provenance, "source_indices": [int(graph.source_index) for graph in graphs["factorized"]],
        "systems": results, "runtime_seconds": time.monotonic() - started,
        "training_performed": False, "optimizer_steps": 0, "checkpoint_writes": 0,
        "scope": "fresh random weights; first two actual core training graphs and first val_unexpressible graph; no quality claims or checkpoint loading"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    lines = ["# Final v2 configuration and real-graph model smoke", "",
        "Status: **passed**. This is a CPU integration check with fresh random weights, not a trained-model experiment.", "",
        f"Generation: `{args.variant}`. Elapsed time: {payload['runtime_seconds']:.2f} seconds.", "",
        "| System | Instantiated parameters | Entity / predicate head classes |",
        "|---|---:|---:|"]
    for name, values in results.items():
        lines.append(f"| {name} | {values['parameters']:,} | {values['entity_head_classes']:,} / {values['predicate_head_classes']:,} |")
    lines.extend(["", "Candidate-DP shares the checked Direct-Factor architecture; its objective has separate unit coverage. "
        "Candidate-SR totals include its own configured graph encoder and scoring modules, but exclude the separate proposal model.", "",
        "The first two actual core training graphs pass single/batch forward parity, legal output-mask checks, "
        "and ordinary post-gold versus target-free edit-logit parity. Candidate-C and Candidate-SR pass "
        "packed versus independent candidate scoring. The ordered post-gold projection distinguishes action swaps.", "",
        "One actual `val_unexpressible` graph contains negative historical-output targets. Each inference backbone "
        "produces identical legal logits with those targets present or removed, without running the post-gold branch. "
        "Candidate-SR's actual graph-encoding path also produces identical embeddings with targets present or absent.", "",
        "No optimizer steps, parameter updates, checkpoint loading, or checkpoint writes occurred. These counts describe "
        "the instantiated final configurations and do not establish parameter matching or model quality.", "",
        f"Full checks, source indices, configuration/model-code hashes and graph provenance: [{args.output.name}]({args.output.name}).", ""])
    args.output.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps({"status": "passed", "runtime_seconds": payload["runtime_seconds"],
                      "parameters": {name: value["parameters"] for name, value in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
