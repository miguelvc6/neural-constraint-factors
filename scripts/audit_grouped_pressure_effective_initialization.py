#!/usr/bin/env python3
"""Compare seeded A1 pressure modes at the trainer-effective role dimension.

The trainer expands grouped role embeddings from four planned roles to eight.
This audit binds that expansion to the actual seed-42 trainer config, then
constructs matched on/off starts for all three prepared seeds. Later training
must verify seeds 43/44 resolve to the same effective mapping.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


SOURCE_COMMIT = "85d47d9cba30f148f25554fa17773f61305b456a"
PARENT_PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
PREPARED_AUDIT_SHA256 = "71386e4d3ee5a7d4db27e2595de3ec019b9194d328d0e841113f4dd9511c00ae"
TRAIN_SOURCE_SHA256 = "59273c09a73b03caa711559e54a3ae27c5ddae83bd8e6b10658bd5c2062464d7"
ROLE_SOURCE_SHA256 = "791784a97a54938221448557e26e0075dcd9171435c5f3ace1e1374162473382"
STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
RUNTIME = STUDY.parent
SEEDS = (42, 43, 44)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def state_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)],
                                 separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def audit(repo: Path) -> dict:
    import torch
    from modules.config import ModelConfig
    from modules.models import build_model
    from modules.training_utils import set_seed

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if (commit != SOURCE_COMMIT or
            sha256(repo / STUDY / "plan.json") != PARENT_PLAN_SHA256 or
            sha256(repo / "src/07_train.py") != TRAIN_SOURCE_SHA256 or
            sha256(repo / "src/modules/data_encoders.py") != ROLE_SOURCE_SHA256):
        raise ValueError("Grouped trainer, role inference or parent plan differs")
    prepared_audit_path = repo / RUNTIME / "grouped_pressure_initialization_audit_v1.json"
    if sha256(prepared_audit_path) != PREPARED_AUDIT_SHA256:
        raise ValueError("Prepared-config parity audit differs")
    parent_plan = read_json(repo / STUDY / "plan.json")
    prepared = read_json(repo / STUDY / "prepared_manifest.json")
    if (parent_plan.get("seeds") != list(SEEDS) or
            parent_plan.get("confirmation_rows_used") != 0 or
            prepared.get("plan_sha256") != PARENT_PLAN_SHA256):
        raise ValueError("Grouped parent roster or confirmation boundary differs")
    b0_run = repo / Path(parent_plan["runs"]["B0:42"]["config"]).parent
    b0_receipt = read_json(b0_run / "training_complete.json")
    b0_checkpoint = b0_run / "checkpoint.pth"
    if sha256(b0_checkpoint) != b0_receipt["artifacts"]["checkpoint.pth"]["sha256"]:
        raise ValueError("Reference input vocabulary checkpoint differs")
    checkpoint = torch.load(b0_checkpoint, map_location="cpu", weights_only=False)
    input_nodes = int(checkpoint["model_state"]["node_embeddings.weight"].shape[0])
    if input_nodes != int(checkpoint["num_graph_nodes"]):
        raise ValueError("Reference input vocabulary dimension differs")
    del checkpoint
    gc.collect()

    seed42_prepared_path = repo / prepared["configs"]["A1:42"]["snapshot"]
    seed42_run_path = repo / parent_plan["runs"]["A1:42"]["config"]
    seed42_prepared = read_json(seed42_prepared_path)
    seed42_effective = read_json(seed42_run_path)
    planned_model = seed42_prepared["model_config"]
    actual_model = seed42_effective["model_config"]
    differences = {key for key in set(planned_model) | set(actual_model)
                   if planned_model.get(key) != actual_model.get(key)}
    if (differences != {"num_role_types"} or
            planned_model["num_role_types"] != 4 or
            actual_model["num_role_types"] != 8 or
            seed42_effective["training_config"] != seed42_prepared["training_config"]):
        raise ValueError("Observed seed-42 trainer-effective role expansion differs")
    torch.set_num_threads(1)
    per_seed = {}
    for seed in SEEDS:
        key = f"A1:{seed}"
        snapshot = prepared["configs"][key]
        path = repo / snapshot["snapshot"]
        if (sha256(path) != snapshot["sha256"] or
                snapshot["sha256"] != parent_plan["runs"][key]["sha256"]):
            raise ValueError(f"Grouped seed {seed} prepared config differs")
        config = read_json(path)
        if (config["training_config"].get("seed") != seed or
                config["comparison_protocol"].get("confirmation_rows_used") != 0 or
                config["model_config"].get("pressure_enabled") is not True or
                config["model_config"].get("num_role_types") != 4):
            raise ValueError(f"Grouped seed {seed} prepared scope differs")
        on_mapping = {**config["model_config"], "num_role_types": 8}
        off_mapping = {**on_mapping, "pressure_enabled": False}
        if seed == 42 and on_mapping != actual_model:
            raise ValueError("Derived effective seed-42 model differs from actual trainer config")
        models, states = {}, {}
        for mode, mapping in (("on", on_mapping), ("off", off_mapping)):
            set_seed(seed)
            cfg = ModelConfig.from_mapping(mapping)
            models[mode] = build_model(cfg.model, input_nodes, cfg)
            states[mode] = models[mode].state_dict()
        if (getattr(models["on"], "_pressure_enabled") is not True or
                getattr(models["off"], "_pressure_enabled") is not False or
                set(states["on"]) != set(states["off"]) or
                any(not torch.equal(states["on"][name], states["off"][name])
                    for name in states["on"])):
            raise ValueError(f"Seed {seed} trainer-effective pressure starts differ")
        counts = [sum(p.numel() for p in model.parameters()) for model in models.values()]
        if counts[0] != counts[1] or counts[0] != 32601689:
            raise ValueError(f"Seed {seed} trainer-effective parameter count differs")
        per_seed[str(seed)] = {
            "prepared_config_sha256": snapshot["sha256"],
            "expected_effective_on_model_config_sha256": digest_json(on_mapping),
            "expected_effective_off_model_config_sha256": digest_json(off_mapping),
            "initial_state_sha256": state_digest(states["on"]),
            "state_tensors": len(states["on"]),
            "parameters_each": counts[0],
            "differing_initial_tensors": 0,
            "actual_on_config_verified": seed == 42,
        }
        del models, states
        gc.collect()
    return {
        "status": "verified", "stage": "grouped_trainer_effective_pressure_initialization_audit",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT, "source_sha256": sha256(Path(__file__).resolve()),
        "parent_plan_sha256": PARENT_PLAN_SHA256,
        "prepared_config_audit_sha256": PREPARED_AUDIT_SHA256,
        "trainer_source_sha256": TRAIN_SOURCE_SHA256,
        "role_inference_source_sha256": ROLE_SOURCE_SHA256,
        "actual_seed42_effective_config_sha256": sha256(seed42_run_path),
        "input_graph_nodes": input_nodes,
        "role_expansion": {"planned": 4, "trainer_effective": 8,
                           "observed_seed": 42},
        "seeds": per_seed,
        "scope": "Exact construction parity at the trainer-effective shape; seeds 43/44 must be checked against their eventual actual effective configs before off training. No trained off arm or outcome claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo = Path(args.repository_root).resolve()
    output = Path(args.output).resolve()
    if not output.is_relative_to(repo) or output.exists():
        raise ValueError("Audit output must be new and inside the grouped checkout")
    sys.path.insert(0, str(repo / "src"))
    result = audit(repo)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    with temporary.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)
    print(json.dumps({"status": result["status"],
                      "parameters_each": {seed: item["parameters_each"]
                                          for seed, item in result["seeds"].items()},
                      "output_sha256": sha256(output)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
