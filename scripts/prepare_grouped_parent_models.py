#!/usr/bin/env python3
"""Freeze fresh matched B0/A1 historical parent runs for the grouped cohort."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


SOURCE_RUNS = {
    "B0": "b0_eswc_reproduction__bounded_identity_v2_minocc100__node_id",
    "A1": "a1_factorized_imitation_compact_grouped__bounded_identity_v2_minocc100__node_id",
}
MATCHED_BACKBONE = {
    "num_layers": 4, "hidden_channels": 400, "head_hidden": 400,
    "num_embedding_size": 128, "role_embedding_dim": 16, "dropout": 0.17,
    "normalization": "batch",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def run(args: argparse.Namespace) -> None:
    repo = Path(args.repository_root).resolve()
    variant = args.variant
    if Path(variant).name != variant or not variant.endswith("_minocc100"):
        raise ValueError("Variant must be a simple minocc100 directory name")
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("Seeds must be distinct nonnegative integers")
    interim = repo / "data/interim" / variant
    processed = repo / "data/processed" / variant
    study = repo / ".runtime/factor-consequence-20260928/grouped_parent_plan_v1"
    if study.exists():
        raise FileExistsError(study)
    sys.path.insert(0, str(repo / "src"))
    from modules.config import ModelConfig, TrainingConfig
    from modules.data_encoders import graph_dataset_filename
    from modules.semantics_provenance import validate_graph_semantics

    row_status = json.loads((interim / "build_status.json").read_text())
    row_summary_path = interim / "build_summary.json"
    if (row_status.get("status") != "complete"
            or row_status.get("summary_sha256") != sha256(row_summary_path)):
        raise ValueError("Grouped row materialization is not complete")
    row_summary = json.loads(row_summary_path.read_text())
    if row_summary["smoke_only"] or row_summary["confirmation_rows_materialized"]:
        raise ValueError("Historical parent runs require full permitted train/selection only")
    graph_status = json.loads((processed / "grouped_generation_status.json").read_text())
    graph_summary_path = processed / "grouped_generation_summary.json"
    if (graph_status.get("status") != "complete"
            or graph_status.get("summary_sha256") != sha256(graph_summary_path)):
        raise ValueError("Grouped graphs are not complete")
    graph_summary = json.loads(graph_summary_path.read_text())
    if graph_summary["row_summary_sha256"] != sha256(row_summary_path):
        raise ValueError("Grouped graphs belong to another row generation")
    identity = json.loads((interim / "identity_contract.json").read_text())
    vocab = json.loads((interim / "target_vocabs.json").read_text())
    if json.loads((processed / "target_vocabs.json").read_text()) != vocab:
        raise ValueError("Processed graph target classes differ")
    dataset = json.loads((interim / "dataset_manifest.json").read_text())
    graph_paths = []
    for system, representation in (("B0", "eswc_passive"), ("A1", "factorized")):
        for split in ("train", "val"):
            base = processed / graph_dataset_filename(
                split, "node_id", constraint_representation=representation
            )
            manifest = json.loads(base.with_suffix(base.suffix + ".manifest.json").read_text())
            if (manifest["graph_count"] != dataset["splits"][split]["rows"]
                    or manifest["validator_provenance"]["identity"] != identity
                    or manifest["constraint_representation"] != representation):
                raise ValueError(f"Grouped graph manifest differs: {system}/{split}")
            ordered = manifest["ordered_shards"]
            if ([item["shard_index"] for item in ordered] != list(range(len(ordered)))
                    or sum(item["graph_count"] for item in ordered) != manifest["graph_count"]):
                raise ValueError(f"Grouped graph shard order/count differs: {system}/{split}")
            for item in ordered:
                shard = repo / item["path"]
                if not shard.is_file() or sha256(shard) != item["sha256"]:
                    raise ValueError(f"Grouped graph shard differs: {shard}")
            graph_paths.append(base)
    semantics = validate_graph_semantics(
        graph_paths, hierarchy_path=repo / "data/static/wikidata-p279-2018-07-01.v2.json"
    )
    if semantics["identity"] != identity:
        raise ValueError("Grouped graph semantic identity differs")

    plans = {}
    outputs = {}
    for system, source_name in SOURCE_RUNS.items():
        source_path = repo / "models" / source_name / "config.json"
        source = json.loads(source_path.read_text())
        for seed in seeds:
            run_name = f"grouped_parent_{system.lower()}_seed{seed}__{variant}__node_id"
            directory = repo / "models" / run_name
            if directory.exists():
                raise FileExistsError(directory)
            model = deepcopy(source["model_config"])
            model.update(MATCHED_BACKBONE)
            model.update(
                dataset_variant=variant,
                entity_class_ids=vocab["entity_class_ids"],
                predicate_class_ids=vocab["predicate_class_ids"],
            )
            expected_repr = "eswc_passive" if system == "B0" else "factorized"
            if model["constraint_representation"] != expected_repr:
                raise ValueError(f"Source graph representation differs: {system}")
            train = deepcopy(source["training_config"])
            train.update(seed=seed, batch_size=256, learning_rate=1e-4,
                         num_epochs=30, early_stopping_rounds=8,
                         scheduler_patience=2, num_workers=0, pin_memory=False,
                         validation_subset_size=None, initialization_checkpoint=None,
                         save_last_checkpoint=True, stream_shuffle_buffer_size=8192)
            payload = {
                "model_config": ModelConfig.from_mapping(model).to_dict(),
                "training_config": TrainingConfig.from_mapping(train).to_dict(),
                "identity_contract": identity,
                "comparison_protocol": {
                    "name": "grouped_conflictwith_type_fresh_historical_parents_v1",
                    "system": system,
                    "seed": seed,
                    "role": "historical_imitation_parent_with_factor_auxiliary" if system == "A1"
                            else "backbone_matched_historical_imitation_baseline",
                    "interpretation_limit": (
                        "A1 has additional factor supervision. This parent comparison does not "
                        "isolate architectural benefit under equal consequence supervision."
                    ),
                    "source_config": str(source_path.relative_to(repo)),
                    "source_config_sha256": sha256(source_path),
                    "row_summary_sha256": sha256(row_summary_path),
                    "graph_summary_sha256": sha256(graph_summary_path),
                    "matched_backbone": MATCHED_BACKBONE,
                    "confirmation_rows_used": 0,
                },
            }
            outputs[(system, seed)] = (directory / "config.json", payload)
    for (system, seed), (path, payload) in outputs.items():
        write_new_json(path, payload)
        plans[f"{system}:{seed}"] = {
            "config": str(path.relative_to(repo)), "sha256": sha256(path),
            "representation": payload["model_config"]["constraint_representation"],
            "host_initial_assignment": "h100" if system == "A1" else "a30",
        }
    study.mkdir(parents=True)
    plan = {
        "stage": "fresh_grouped_historical_parent_training_roster",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "partition_summary_sha256": row_summary["partition_summary_sha256"],
        "row_summary_sha256": sha256(row_summary_path),
        "graph_summary_sha256": sha256(graph_summary_path),
        "identity_contract_sha256": sha256(interim / "identity_contract.json"),
        "target_vocabs_sha256": sha256(interim / "target_vocabs.json"),
        "matched_backbone": MATCHED_BACKBONE,
        "seeds": seeds,
        "runs": plans,
        "confirmation_rows_used": 0,
        "training_started": False,
    }
    with (study / "plan.json").open("x") as stream:
        json.dump(plan, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "prepared", "runs": len(plans),
                      "plan_sha256": sha256(study / "plan.json")}, sort_keys=True), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", required=True)
    result.add_argument("--variant", required=True)
    result.add_argument("--seeds", default="42,43,44")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
