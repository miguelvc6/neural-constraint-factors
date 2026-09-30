#!/usr/bin/env python3
"""Apply the fixed action-supervision schedule to a pressure-off A1 head.

The pressure-off cache recodes only neural features on the original candidate
pool. All training labels and the schedule come from the frozen pressure-on
action-supervision protocol. No selection or confirmation labels train a head.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
ACTION_TRAINER_SHA256 = "bf2978f8b47867540ef921860bc9aeffc62019772ac540074fa269c61acb7f07"
EVENT_SOURCE_SHA256 = "09bbdb1baaaa37207dd1d4ff293fc3d04718e1741016e174ffa231603a8aa6c8"
SUPPORT_SOURCE_SHA256 = "27b2ab40fa4756a928b55a8a048f258343c94ed13124ead00e7aa418ebfe164b"
RECODER_SHA256 = "4e83b00c10081e7b3ae9a3be61b3f5685c96346b3a51c16b12b1e786c8a80da6"
RUNTIME = Path(".runtime/factor-consequence-20260928")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def load_source(name: str, path: Path, expected_sha256: str):
    if sha256(path) != expected_sha256:
        raise ValueError(f"Frozen source differs: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_derived_cache(repository: Path, seed: int, cache, support: dict,
                         on_seed: Path, off_seed: Path) -> dict:
    derived_root = off_seed / "cache"
    root = read_json(derived_root / "manifest.json")
    details = root.get("derived_cache", {})
    on_train_root = on_seed / "cache_train/manifest.json"
    on_val_root = on_seed / "cache_val/manifest.json"
    source_root_sha = sha256(on_train_root)
    if (sha256(on_val_root) != source_root_sha or
            details.get("kind") != "pressure_off_fixed_candidate_reextraction_v1" or
            details.get("source_root_manifest_sha256") != source_root_sha or
            details.get("recoder_sha256") != RECODER_SHA256 or
            details.get("validators_reexecuted") is not False or
            cache.provenance["train_root_manifest_sha256"] !=
            sha256(derived_root / "manifest.json") or
            cache.provenance["val_root_manifest_sha256"] !=
            sha256(derived_root / "manifest.json")):
        raise ValueError("Pressure-off derived cache is not the fixed candidate pool")
    parent_plan = read_json(repository / RUNTIME /
                            "grouped_pressure_off_parent_plan_v2/plan.json")
    parent_dir = (repository /
                  Path(parent_plan["runs"][str(seed)]["config"])).parent
    if root["parents"]["a1"] != {
            "config_sha256": sha256(parent_dir / "config.json"),
            "checkpoint_sha256": sha256(parent_dir / "checkpoint.pth")}:
        raise ValueError("Pressure-off cache is from a different A1 parent")
    for split in ("train", "val"):
        on_root = on_seed / f"cache_{split}" / split
        off_root = derived_root / split
        manifest = read_json(off_root / "manifest.json")
        summary = read_json(off_root / "summary.json")
        if (manifest.get("derived_from_split_manifest_sha256") !=
                support[f"{split}_manifest_sha256"] or
                summary.get("derived_from_summary_sha256") !=
                sha256(on_root / "summary.json") or
                summary.get("rows") != (10_000 if split == "train" else 15_659)):
            raise ValueError(f"Pressure-off {split} cache source receipt differs")
        for name, expected in support["cache_provenance"]["chunks"][split].items():
            receipt = read_json(off_root / name.replace(".pt", ".json"))
            if (receipt.get("derived_from_chunk_sha256") != expected or
                    len(receipt.get("fixed_fields_sha256", "")) != 64 or
                    receipt.get("sha256") != cache.provenance["chunks"][split][name]):
                raise ValueError(f"Pressure-off fixed-field receipt differs: {name}")
    return {"derived_manifest_sha256": sha256(derived_root / "manifest.json"),
            "on_train_root_manifest_sha256": source_root_sha,
            "pressure_off_parent_config_sha256": sha256(parent_dir / "config.json"),
            "pressure_off_parent_checkpoint_sha256":
            sha256(parent_dir / "checkpoint.pth")}


def run(args: argparse.Namespace) -> None:
    import torch

    if args.seed not in (42, 43, 44) or args.cpu_threads < 1:
        raise ValueError("Unsupported seed or CPU thread count")
    repository = Path(args.repository_root).resolve()
    output = Path(args.output_directory).resolve()
    action_source_path = Path(args.action_trainer_source).resolve()
    event_source_path = Path(args.event_probe_source).resolve()
    if (output.exists() or any(not path.is_relative_to(repository) for path in
            (output, action_source_path, event_source_path))):
        raise ValueError("Expected fresh output and in-repository sources")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repository, text=True).strip()
    if (commit != SOURCE_COMMIT or
            sha256(action_source_path) != ACTION_TRAINER_SHA256 or
            sha256(event_source_path) != EVENT_SOURCE_SHA256 or
            sha256(repository / RUNTIME /
                   "recode_grouped_pressure_off_cache_v1.py") != RECODER_SHA256):
        raise ValueError("Frozen checkout or training sources differ")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok", "seed": args.seed,
                          "variant": args.variant, "source_commit": commit},
                         sort_keys=True), flush=True)
        return
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "preparing",
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        os.chdir(repository)
        sys.path[:0] = [str(repository / "src"), str(repository / "scripts")]
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("Pressure-off action training requires CUDA")
        action = load_source("frozen_action_auxiliary_trainer",
                             action_source_path, ACTION_TRAINER_SHA256)
        event = load_source("frozen_action_auxiliary_event",
                            event_source_path, EVENT_SOURCE_SHA256)
        probe = event.load_probe(repository)
        on_seed = repository / RUNTIME / "grouped_full_consequence_v1" / f"seed{args.seed}"
        off_seed = repository / RUNTIME / "grouped_pressure_off_consequence_v1" / f"seed{args.seed}"
        cache = probe.Cache(train_directory=off_seed / "cache",
                            val_directory=off_seed / "cache")
        support_path = repository / RUNTIME / f"grouped_conditional_repair_support_seed{args.seed}_v1.json"
        support = read_json(support_path)
        if (support.get("status") != "complete" or
                support.get("source_commit") != commit or
                support.get("analysis_source_sha256") != SUPPORT_SOURCE_SHA256 or
                support["cohorts"]["training_conflictWith"]["rows"] != 1000 or
                support["cache_provenance"]["train_root_manifest_sha256"] !=
                sha256(on_seed / "cache_train/manifest.json") or
                support["cache_provenance"]["val_root_manifest_sha256"] !=
                sha256(on_seed / "cache_val/manifest.json")):
            raise ValueError("Frozen pressure-on support audit differs")
        derived_receipt = verify_derived_cache(
            repository, args.seed, cache, support, on_seed, off_seed)
        device = torch.device("cuda")
        model, statistics, initial = event.load_head(
            probe, off_seed / "head_a1", "a1", cache, device)
        preservation_weight = 0.5 if args.variant == "graph_plus_action" else 0.0
        config = {
            "status": "fixed_exploratory_pressure_off_action_supervision",
            "source_commit": commit,
            "training_source_sha256": sha256(Path(__file__).resolve()),
            "frozen_action_trainer_source_sha256": ACTION_TRAINER_SHA256,
            "event_probe_source_sha256": EVENT_SOURCE_SHA256,
            "support_audit_sha256": sha256(support_path),
            "derived_cache_receipt": derived_receipt,
            "cache_provenance": cache.provenance,
            "model": "a1", "pressure_mode": "off", "seed": args.seed,
            "variant": args.variant, "device": "cuda",
            "torch_version": torch.__version__, "initial_head": initial,
            "epochs": 2, "batch_rows": 16, "learning_rate": 1e-4,
            "weight_decay": 1e-4, "auxiliary_weight": 0.5,
            "preservation_weight": preservation_weight,
            "epoch_order": "seed + 1000 * epoch",
            "checkpoint_selection": "fixed final epoch; no selection or confirmation labels used",
            "interpretation_limit": "Development pressure-pathway comparison on the original pressure-on candidate pool; recoded neural features with identical symbolic labels and schedule.",
        }
        write_json(output / "config.json", config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4,
                                       weight_decay=1e-4)
        curves = []
        for epoch in (1, 2):
            record = action.train_epoch(
                model, cache, statistics, probe, optimizer, device,
                epoch_seed=args.seed + 1000 * epoch,
                batch_rows=16, auxiliary_weight=0.5,
                preservation_weight=preservation_weight,
                expected_support=support["cohorts"]["training_conflictWith"])
            record["epoch"] = epoch
            curves.append(record)
            write_json(output / "training_curve.json", {"epochs": curves})
            write_json(output / "status.json", {"status": "running",
                        "completed_epochs": epoch,
                        "updated_at": datetime.now(timezone.utc).isoformat()})
            print(json.dumps({"epoch": epoch,
                              "mean_factor_ce": record["mean_factor_ce"],
                              "mean_auxiliary_bce_on_conflictWith":
                              record["mean_auxiliary_bce_on_conflictWith"],
                              "mean_preservation_bce_on_repair_rows":
                              record["mean_preservation_bce_on_repair_rows"]}),
                  flush=True)
        checkpoint = {"epoch": 2,
                      "model": {key: value.detach().cpu()
                                for key, value in model.state_dict().items()},
                      "config": config}
        temporary = output / "final.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "final.pt")
        write_json(output / "status.json", {
            "status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256(output / "config.json"),
            "training_curve_sha256": sha256(output / "training_curve.json"),
            "final_checkpoint_sha256": sha256(output / "final.pt"),
        })
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "error_type": type(error).__name__,
            "error": str(error),
            "updated_at": datetime.now(timezone.utc).isoformat()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=("graph_only", "graph_plus_action"),
                        required=True)
    parser.add_argument("--action-trainer-source", required=True)
    parser.add_argument("--event-probe-source", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
