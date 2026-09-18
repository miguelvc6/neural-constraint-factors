#!/usr/bin/env python3
"""Prepare isolated A1/B0 stability comparisons; never start training.

Samples preserve the parent's frozen vocabularies, labels and original row order.
The four configurations separate ordering and normalization effects. These are
diagnostic development runs, never paper test results or full-data campaigns.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ARMS = {
    "A1_ordered_bn": ("A1", "batch", False),
    "A1_shuffled_bn": ("A1", "batch", True),
    "A1_shuffled_ln": ("A1", "layer", True),
    "B0_shuffled_bn": ("B0", "batch", True),
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def write_new_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def fresh_configuration(source: dict, args, *, arm: str) -> dict:
    """Whitelist experiment sections so an old run cannot inject initialization."""
    from modules.config import ModelConfig, TrainingConfig

    system, normalization, shuffled = ARMS[arm]
    model = deepcopy(source["model_config"])
    training = deepcopy(source["training_config"])
    for section in (model, training):
        section.pop("initialize_from", None)
        section.pop("training_provenance", None)
    model.update(dataset_variant=args.variant, normalization=normalization)
    training.update(
        seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
        num_epochs=args.num_epochs, early_stopping_rounds=args.patience,
        scheduler_patience=args.scheduler_patience, num_workers=0, pin_memory=False,
        validation_subset_size=None, initialization_checkpoint=None,
        save_last_checkpoint=True,
        stream_shuffle_buffer_size=args.shuffle_buffer_size if shuffled else 0,
    )
    # Parse and serialize exactly as the real training CLI does before writing.
    result = {
        "model_config": ModelConfig.from_mapping(model).to_dict(),
        "training_config": TrainingConfig.from_mapping(training).to_dict(),
        "integration_sample": {"source_variant": args.source_variant, "paper_result": False},
        "diagnostic_study": {
            "arm": arm, "system": system, "fresh_initialization": True,
            "purpose": "training stability and validation-only model development",
            "paper_result": False, "full_training_dataset_changed": False,
        },
    }
    if "identity_contract" in source:
        result["identity_contract"] = deepcopy(source["identity_contract"])
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source-variant", default="bounded_identity_v2_minocc100")
    result.add_argument("--variant", default="cuda_smoke_stability_20260918_minocc100")
    result.add_argument("--output", type=Path, default=Path(".runtime/stability-20260918"))
    result.add_argument("--train-rows", type=int, default=32768)
    result.add_argument("--val-rows", type=int, default=8192)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--num-epochs", type=int, default=12)
    result.add_argument("--patience", type=int, default=5)
    result.add_argument("--scheduler-patience", type=int, default=2)
    result.add_argument("--shuffle-buffer-size", type=int, default=8192)
    result.add_argument("--parquet-row-group-size", type=int, default=512)
    result.add_argument("--row-groups-per-shard", type=int, default=2)
    result.add_argument("--graph-workers", type=int, default=2,
                        help="Workers in the printed graph-build command; this script does not build graphs.")
    return result


def main() -> None:
    args = parser().parse_args()
    for value in (args.source_variant, args.variant):
        if Path(value).name != value or value in ("", ".", ".."):
            raise ValueError("Dataset variants must be simple directory names")
    if not args.variant.startswith("cuda_smoke_") or args.variant == args.source_variant:
        raise ValueError("The study requires a separate cuda_smoke_* dataset variant")
    for field in ("train_rows", "val_rows", "batch_size", "num_epochs", "patience",
                  "shuffle_buffer_size", "graph_workers", "parquet_row_group_size", "row_groups_per_shard"):
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    if args.scheduler_patience < 0 or args.learning_rate <= 0:
        raise ValueError("Scheduler patience must be non-negative and learning rate positive")

    import pyarrow as pa
    import pyarrow.parquet as pq
    from modules.model_store import run_dir_from_config_path
    from modules.paper_suite import dataset_manifest, run_names
    from smoke_paper_suite import sample_rows

    os.chdir(ROOT)
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Study output must remain inside this repository for portable references")
    source = ROOT / "data/interim" / args.source_variant
    destination = ROOT / "data/interim" / args.variant
    processed = ROOT / "data/processed" / args.variant
    registry = ROOT / "data/interim" / f"constraint_registry_{args.variant}.parquet"
    run_dirs = {arm: ROOT / "models" / f"stability_{arm.lower()}__{args.variant}__node_id" for arm in ARMS}
    reserved = [destination, processed, registry, *run_dirs.values(),
                *(output / name for name in ("study_plan.json", "sample_manifest.json", "README.md"))]
    for path in reserved:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite study data, configurations or reports: {path}")

    parent = dataset_manifest(ROOT, args.source_variant)
    parent_manifest_path = source / "dataset_manifest.json"
    parent_manifest_hash = sha256(parent_manifest_path)
    source_names = run_names(args.source_variant)
    source_configs = {system: ROOT / "models" / source_names[system] / "config.json" for system in ("A1", "B0")}
    originals = {system: json.loads(path.read_text()) for system, path in source_configs.items()}
    configs = {arm: fresh_configuration(originals[system], args, arm=arm)
               for arm, (system, _, _) in ARMS.items()}
    for arm, directory in run_dirs.items():
        if run_dir_from_config_path(directory / "config.json") != directory:
            raise ValueError(f"Training output would escape its isolated run: {arm}")
    expected_identity = json.loads((source / "identity_contract.json").read_text())
    for arm, config in configs.items():
        if config.get("identity_contract") != expected_identity:
            raise ValueError(f"Source configuration identity differs from the parent dataset: {arm}")

    # Reuse smoke preparation's seeded, without-replacement sampler. It first
    # includes every family, fills randomly, then restores original source order.
    sizes = {"train": args.train_rows, "val": args.val_rows, "test": 20,
             "val_unexpressible": 10, "test_unexpressible": 10}
    tables, selection = {}, {}
    for split, size in sizes.items():
        path = source / f"df_{split}.parquet"
        checksum = sha256(path)
        if checksum != parent["splits"][split]["sha256"]:
            raise ValueError(f"Parent split does not match its manifest: {split}")
        table = sample_rows(path, size, seed=args.seed, tail_count=0)
        tables[split] = table
        source_indices = table.column("source_index").to_pylist()
        if len(source_indices) != len(set(source_indices)):
            raise ValueError(f"Sample contains duplicate source indices: {split}")
        selection[split] = {
            "requested_rows": size, "selected_rows": len(table),
            "parent": {"path": relative(path), "sha256": checksum,
                       "rows": parent["splits"][split]["rows"]},
            "source_indices_in_order": source_indices,
            "family_counts": dict(Counter(table.column("constraint_type").to_pylist())),
        }
    for split in ("val", "test"):
        tables[split + "_verified"] = pa.concat_tables([tables[split], tables[split + "_unexpressible"]])

    destination.mkdir(parents=True)
    reused = {}
    for filename in ("identity_contract.json", "target_vocabs.json", "globalintencoder.txt"):
        source_path = source / filename
        (destination / filename).symlink_to(os.path.relpath(source_path, destination))
        reused[filename] = {"path": relative(source_path), "sha256": sha256(source_path)}
    original_registry = ROOT / "data/interim" / f"constraint_registry_{args.source_variant}.parquet"
    registry.symlink_to(os.path.relpath(original_registry, registry.parent))
    reused["registry"] = {"path": relative(original_registry), "sha256": sha256(original_registry)}
    label = {
        "contract": parent["contract"], "integration_sample": True,
        "source_dataset_manifest_sha256": parent_manifest_hash,
        "diagnostic_training_study": True, "paper_result": False,
    }
    write_new_json(destination / "label_manifest.json", label)
    splits = {}
    for split, table in tables.items():
        path = destination / f"df_{split}.parquet"
        # Match the full dataset's normal 1024-graph shards by default, so an
        # 8192-graph shuffle buffer has comparable cross-shard mixing in pilots.
        pq.write_table(table, path, compression="zstd", row_group_size=args.parquet_row_group_size)
        splits[split] = {"path": relative(path), "rows": len(table),
                         "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    write_new_json(destination / "dataset_manifest.json", {
        **label, "splits": splits, "sampling_performed": True, "training_performed": False,
    })
    for arm, config in configs.items():
        run_dirs[arm].mkdir(parents=True)
        write_new_json(run_dirs[arm] / "config.json", config)

    graph_command = [".venv/bin/python", "scripts/build_identity_dataset.py", "--stage", "graphs",
                     "--output", relative(destination), "--workers", str(args.graph_workers),
                     "--row-groups-per-shard", str(args.row_groups_per_shard)]
    arms = {}
    for arm, (system, normalization, shuffled) in ARMS.items():
        config_path = run_dirs[arm] / "config.json"
        arms[arm] = {
            "system": system, "normalization": normalization,
            "stream_shuffle_buffer_size": args.shuffle_buffer_size if shuffled else 0,
            "config": {"path": relative(config_path), "sha256": sha256(config_path)},
            "source_config": {"path": relative(source_configs[system]), "sha256": sha256(source_configs[system])},
            "train_command": [".venv/bin/python", "src/07_train.py", "--experiment-config", relative(config_path)],
        }
    sample_manifest = {
        "schema_version": 1, "variant": args.variant, "source_variant": args.source_variant,
        "parent_dataset_manifest": {"path": relative(parent_manifest_path), "sha256": parent_manifest_hash},
        "seed": args.seed, "sampling": "one per available family, then seeded random without replacement",
        "sample_order": "parent row order retained; only opted-in training loaders shuffle",
        "parquet_row_group_size": args.parquet_row_group_size,
        "row_groups_per_graph_shard": args.row_groups_per_shard,
        "density_tail_enrichment": False, "full_training_dataset_changed": False,
        "paper_result": False, "reused_frozen_artifacts": reused,
        "selection": selection, "written_splits": splits,
    }
    write_new_json(output / "sample_manifest.json", sample_manifest)
    plan = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "status": "prepared",
        "purpose": "A1-first training stability; compare ordered BN, shuffled BN and shuffled LN, plus B0 shuffled BN",
        "variant": args.variant, "paper_result": False, "training_started": False,
        "full_training_dataset_changed": False, "fresh_initialization": True,
        "selection_protocol": "Tune on sampled training and validation only; reserve full test evaluations for final selected models.",
        "small_test_samples": "Compatibility artifacts only, excluded from tuning decisions and paper claims.",
        "sample_manifest": {"path": relative(output / "sample_manifest.json"), "sha256": sha256(output / "sample_manifest.json")},
        "graph_command": graph_command, "arms": arms,
        "training_overrides": {key: getattr(args, key) for key in (
            "seed", "batch_size", "learning_rate", "num_epochs", "patience", "scheduler_patience")},
    }
    write_new_json(output / "study_plan.json", plan)
    lines = [
        "# Isolated A1/B0 training stability study", "",
        "These sampled runs are diagnostic development experiments, never paper results. "
        "The full training dataset, vocabulary, semantic IDs and validator labels remain unchanged.", "",
        f"Training: {len(tables['train']):,} rows. Validation: {len(tables['val']):,} rows. "
        f"Sampling seed: {args.seed}; every available family is represented; no density-tail enrichment.", "",
        "All arms start fresh. Canonical B0/A1 widths, depth, dropout, loss settings and weight decay are retained. "
        "The A1 arms isolate stream shuffling and normalization; B0 provides a shuffled reference. "
        "Select using validation behavior, then retrain selected recipes on the full training population "
        "and evaluate the final models separately. Tiny test samples exist only for artifact compatibility.", "",
        "Preparation does not build graphs or launch training. Build graphs first:", "", "```bash",
        shlex.join(graph_command), "```", "",
        "Then assign the following commands to available GPUs, one training process per GPU:", "",
    ]
    for arm, record in arms.items():
        lines += [f"{arm}:", "", "```bash", shlex.join(record["train_command"]), "```", ""]
    lines += ["`study_plan.json` records the comparison and commands; `sample_manifest.json` records "
              "every selected original source index, parent hash and reused frozen artifact.", ""]
    (output / "README.md").write_text("\n".join(lines))
    print(f"Prepared diagnostic study: {relative(output / 'study_plan.json')}")
    print("No graph generation or training was started. Run graph preparation first:")
    print(shlex.join(graph_command))
    for arm, record in arms.items():
        print(f"{arm}: {shlex.join(record['train_command'])}")


if __name__ == "__main__":
    main()
