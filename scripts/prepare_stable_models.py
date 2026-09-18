#!/usr/bin/env python3
"""Prepare fresh full-data B0/A1 configurations and a two-VM plan; never train.

The A1 normalization choice is mandatory and must come from the separate pilot
comparison. Both fresh models use the requested common backbone; B0 is a
baseline with the same backbone settings. Canonical configuration files, data and semantics
are preserved.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from two_vm_campaign import digest, read, remote_repository_subdir, safe_path

VARIANT = "bounded_identity_v2_minocc100"
WORKTREE = ".runtime/stability-full-worktree"
SOURCE_RUNS = {
    "B0": f"models/b0_eswc_reproduction__{VARIANT}__node_id",
    "A1": f"models/a1_factorized_imitation_compact_grouped__{VARIANT}__node_id",
}
NEW_RUNS = {system: f"models/stability_full_{system.lower()}__{VARIANT}__node_id"
            for system in SOURCE_RUNS}
SAMPLE_MARKERS = ("integration_sample", "diagnostic_training_study", "source_dataset_manifest_sha256")
MATCHED_BACKBONE = {
    "num_layers": 4,
    "hidden_channels": 400,
    "head_hidden": 400,
    "num_embedding_size": 128,
    "dropout": 0.17,
    "role_embedding_dim": 16,
}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--a1-normalization", required=True, choices=("batch", "layer"))
    result.add_argument("--plan", type=Path, default=Path(".runtime/stability-full/plan.json"))
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--num-epochs", type=int, default=30)
    result.add_argument("--patience", type=int, default=8)
    result.add_argument("--scheduler-patience", type=int, default=2)
    result.add_argument("--shuffle-buffer-size", type=int, default=8192)
    return result


def validate_arguments(args):
    if args.a1_normalization not in ("batch", "layer"):
        raise ValueError("Choose A1 normalization explicitly: batch or layer")
    for name in ("batch_size", "num_epochs", "patience", "shuffle_buffer_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.scheduler_patience < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Scheduler patience must be nonnegative and learning rate finite and positive")


def require_full_scope(manifest, row_report):
    for name, document in (("dataset manifest", manifest), ("row verification", row_report)):
        if document.get("sampling_performed") is not False:
            raise ValueError(f"Full-data {name} must explicitly declare sampling_performed=false")
        if any(key in document for key in SAMPLE_MARKERS):
            raise ValueError(f"Full-data {name} contains sample metadata")
    required = {"train", "val", "test", "val_unexpressible", "test_unexpressible", "val_verified", "test_verified"}
    if not required <= manifest["splits"].keys():
        raise ValueError("Canonical full-data splits are incomplete")
    for split in required:
        item = manifest["splits"][split]
        if item["path"] != f"data/interim/{VARIANT}/df_{split}.parquet" or item["rows"] <= 0:
            raise ValueError(f"Noncanonical or empty full-data split: {split}")
    for split in ("val", "test"):
        if manifest["splits"][split + "_verified"]["rows"] != (
            manifest["splits"][split]["rows"] + manifest["splits"][split + "_unexpressible"]["rows"]
        ):
            raise ValueError(f"Incomplete broader verified cohort: {split}")


def validate_full_inputs(root):
    """Authenticate full files/reports and bind each graph view to its cohort."""
    from modules.data_encoders import graph_dataset_filename
    from modules.paper_suite import validate_input_reports
    from modules.semantics_provenance import validate_graph_semantics

    manifest = validate_input_reports(root, VARIANT, verify_files=True)
    interim = root / "data/interim" / VARIANT
    processed = root / "data/processed" / VARIANT
    require_full_scope(manifest, read(interim / "row_verification.json"))
    vocab = read(interim / "target_vocabs.json")
    if read(processed / "target_vocabs.json") != vocab:
        raise ValueError("Processed training vocabulary differs from the frozen interim vocabulary")
    identity = manifest["contract"]["identity"]
    generation = read(processed / "generation_manifest.json")
    if generation["dataset"] != f"data/interim/{VARIANT}":
        raise ValueError("Graph generation belongs to another dataset")
    shards = {item["path"]: item for item in generation["shards"]}
    if len(shards) != len(generation["shards"]):
        raise ValueError("Duplicate graph shards in the canonical generation")
    labels_hash = digest(interim / "label_manifest.json")
    for representation in ("eswc_passive", "factorized"):
        for split in ("train", "val", "test", "test_verified"):
            base = processed / graph_dataset_filename(split, "node_id", constraint_representation=representation)
            semantics = validate_graph_semantics(
                [base], hierarchy_path=root / "data/static/wikidata-p279-2018-07-01.v2.json",
            )
            view = read(base.with_suffix(base.suffix + ".manifest.json"))
            contract = read(safe_path(view["build_contract"]["path"], root))
            if (view["split"] != split or view["constraint_representation"] != representation
                    or semantics["identity"] != identity
                    or view["validator_provenance"]["labels"]["sha256"] != labels_hash
                    or contract["source_parquet"] != manifest["splits"][split]):
                raise ValueError(f"Graph view differs from the canonical cohort: {split}/{representation}")
            parts = [split] if not split.endswith("_verified") else ["test", "test_unexpressible"]
            expected = []
            for part in parts:
                items = sorted((item for item in shards.values()
                                if item["split"] == part and item["constraint_representation"] == representation),
                               key=lambda item: item["shard_index"])
                if [item["shard_index"] for item in items] != list(range(len(items))):
                    raise ValueError(f"Noncontiguous graph shards: {part}/{representation}")
                expected.extend(items)
            if (view["ordered_shards"] != expected
                    or view["graph_count"] != manifest["splits"][split]["rows"]
                    or sum(item["graph_count"] for item in expected) != view["graph_count"]):
                raise ValueError(f"Graph order/count differs from the full cohort: {split}/{representation}")
    return manifest, vocab


def fresh_configuration(source, args, *, system):
    """Match the requested backbone while preserving graph semantics and losses."""
    from modules.config import ModelConfig, TrainingConfig

    model = deepcopy(source["model_config"])
    training = deepcopy(source["training_config"])
    if (model.get("dataset_variant") != VARIANT or model.get("encoding") != "node_id"
            or any(key in source for key in SAMPLE_MARKERS)):
        raise ValueError(f"{system} source configuration is not canonical full-data node_id")
    if system not in SOURCE_RUNS:
        raise ValueError(f"Unsupported system: {system}")
    for section in (model, training):
        section.pop("initialize_from", None)
        section.pop("training_provenance", None)
    model.update(MATCHED_BACKBONE)
    model["normalization"] = args.a1_normalization if system == "A1" else "batch"
    training.update(
        seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
        num_epochs=args.num_epochs, early_stopping_rounds=args.patience,
        scheduler_patience=args.scheduler_patience, num_workers=0, pin_memory=False,
        validation_subset_size=None, initialization_checkpoint=None, save_last_checkpoint=True,
        stream_shuffle_buffer_size=args.shuffle_buffer_size,
    )
    return {
        "model_config": ModelConfig.from_mapping(model).to_dict(),
        "training_config": TrainingConfig.from_mapping(training).to_dict(),
        "identity_contract": deepcopy(source["identity_contract"]),
        "comparison_protocol": {
            "name": "user_requested_matched_backbone",
            "system": system,
            "role": "backbone_matched_baseline" if system == "B0" else "factorized_model",
            "source_config": SOURCE_RUNS[system] + "/config.json",
            "matched_backbone": dict(MATCHED_BACKBONE),
            "backbone_changes_from_source": {
                key: {"from": source["model_config"].get(key), "to": value}
                for key, value in MATCHED_BACKBONE.items()
                if source["model_config"].get(key) != value
            },
        },
    }


def validate_matched_backbone(configs):
    """Reject drift in either model before any fresh run artifacts are written."""
    if set(configs) != set(SOURCE_RUNS):
        raise ValueError("Matched-backbone preparation requires both B0 and A1")
    for system, config in configs.items():
        actual = {key: config["model_config"].get(key) for key in MATCHED_BACKBONE}
        if actual != MATCHED_BACKBONE:
            raise ValueError(f"{system} differs from the requested matched backbone: {actual}")


def validate_source_config(source, manifest, vocab, system):
    if source.get("identity_contract") != manifest["contract"]["identity"]:
        raise ValueError(f"{system} configuration identity differs from the canonical dataset")
    expected_representation = "eswc_passive" if system == "B0" else "factorized"
    model = source["model_config"]
    if model["constraint_representation"] != expected_representation:
        raise ValueError(f"{system} has a different graph representation")
    for key in ("entity_class_ids", "predicate_class_ids"):
        if model.get(key) != vocab[key]:
            raise ValueError(f"{system} {key} differs from the frozen output vocabulary")


def campaign_plan(template):
    """Adapt the existing reviewed commands, ownership and output contracts."""
    if template["schema_version"] != 1 or template["dataset_variant"] != VARIANT:
        raise ValueError("Campaign template must be the corrected canonical v2 plan")
    selected = {"train:B0", "train:A1", "evaluate:B0:test", "evaluate:B0:test_verified",
                "evaluate:A1:test", "evaluate:A1:test_verified", "h2:A1", "collect:all"}
    def rewrite(value):
        if isinstance(value, str):
            for system, old in SOURCE_RUNS.items():
                if value == old or value.startswith(old + "/"):
                    return NEW_RUNS[system] + value[len(old):]
            return value
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value
    jobs = [rewrite(job) for job in template["jobs"] if job["id"] in selected]
    if {job["id"] for job in jobs} != selected or len(jobs) != len(selected):
        raise ValueError("Campaign template is missing or duplicates required B0/A1 jobs")
    for job in jobs:
        job["depends_on"] = [value for value in job["depends_on"] if value in selected]
        if job["action"] == "train":
            last = job["run_directory"] + "/checkpoint.last.pth"
            if last not in job["outputs"]:
                job["outputs"].append(last)
    plan = {
        "schema_version": 1, "dataset_variant": VARIANT,
        "remote_repository_subdir": WORKTREE,
        "input_paths": deepcopy(template["input_paths"]),
        "config_paths": [directory + "/config.json" for directory in NEW_RUNS.values()],
        "jobs": jobs, "bundles": {"a30": [NEW_RUNS["B0"]], "h100": [NEW_RUNS["A1"]]},
        "assignment_basis": "Full-data B0 baseline with the same backbone settings on A30 and factorized A1 on H100; A30 collects the verified A1 bundle.",
    }
    remote_repository_subdir(plan)
    return plan


def write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def prepare(args, *, root=ROOT):
    validate_arguments(args)
    plan_path = safe_path(args.plan.as_posix(), root)
    destinations = {system: safe_path(relative, root) for system, relative in NEW_RUNS.items()}
    for path in [plan_path, *destinations.values()]:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite full-data preparation: {path}")
    # validate_graph_semantics resolves recorded build contracts against cwd.
    previous = Path.cwd()
    try:
        os.chdir(root)
        manifest, vocab = validate_full_inputs(root)
    finally:
        os.chdir(previous)
    sources = {system: root / directory / "config.json" for system, directory in SOURCE_RUNS.items()}
    configs = {}
    for system, path in sources.items():
        source = read(path)
        validate_source_config(source, manifest, vocab, system)
        configs[system] = fresh_configuration(source, args, system=system)
    validate_matched_backbone(configs)
    template = root / "campaigns/corrected-v2.json"
    plan = campaign_plan(read(template))
    plan["preparation"] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "full_training_data": True, "fresh_initialization": True, "training_started": False,
        "a1_normalization": args.a1_normalization,
        "comparison_protocol": "user_requested_matched_backbone",
        "matched_backbone": dict(MATCHED_BACKBONE),
        "model_roles": {system: config["comparison_protocol"]["role"] for system, config in configs.items()},
        "dataset_manifest": {"path": f"data/interim/{VARIANT}/dataset_manifest.json",
                             "sha256": digest(root / "data/interim" / VARIANT / "dataset_manifest.json")},
        "split_rows": {split: item["rows"] for split, item in manifest["splits"].items()},
        "source_configs": {system: {"path": str(path.relative_to(root)), "sha256": digest(path)}
                           for system, path in sources.items()},
        "template_sha256": digest(template),
    }
    # No outputs are written until every source, dataset and plan gate has passed.
    for system, directory in destinations.items():
        directory.mkdir(parents=True)
        write_new(directory / "config.json", configs[system])
    plan["preparation"]["initial_configs"] = {
        system: {"path": NEW_RUNS[system] + "/config.json", "sha256": digest(directory / "config.json")}
        for system, directory in destinations.items()
    }
    write_new(plan_path, plan)
    return plan_path


def main():
    path = prepare(parser().parse_args())
    print(f"Prepared fresh full-data B0/A1 configs and plan: {path}; no training started.")
    print("Freeze one campaign manifest on A30 and copy that exact manifest to H100 before either queue starts.")


if __name__ == "__main__":
    main()
