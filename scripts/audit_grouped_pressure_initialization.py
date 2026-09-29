#!/usr/bin/env python3
"""Verify paired A1 pressure modes have exactly the same seeded initial state.

This audits model construction only. It does not train either arm or imply that
turning pressure off preserves factor inputs during a forward pass.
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
PLAN_SHA256 = "e8124b9e80ee98511688fb4847ec1814c194a0e5a9f939d837edf73637406199"
STUDY = Path(".runtime/factor-consequence-20260928/grouped_parent_plan_v1")
SEEDS = (42, 43, 44)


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


def state_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)],
                                 separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def audit(repo: Path) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(repo / STUDY / "plan.json") != PLAN_SHA256:
        raise ValueError("Grouped checkout or frozen parent plan differs")
    plan = read_json(repo / STUDY / "plan.json")
    prepared = read_json(repo / STUDY / "prepared_manifest.json")
    if (plan.get("seeds") != list(SEEDS) or
            plan.get("confirmation_rows_used") != 0 or
            prepared.get("plan_sha256") != PLAN_SHA256):
        raise ValueError("Grouped parent or confirmation scope differs")

    # The completed B0 seed-42 parent proves the input vocabulary dimension
    # used by both arms. Its own checkpoint receipt is verified before loading.
    import torch
    from modules.config import ModelConfig
    from modules.models import build_model
    from modules.training_utils import set_seed

    b0_run = repo / Path(plan["runs"]["B0:42"]["config"]).parent
    completion = read_json(b0_run / "training_complete.json")
    reference = b0_run / "checkpoint.pth"
    if (completion.get("status") != "complete" or
            sha256(reference) != completion["artifacts"]["checkpoint.pth"]["sha256"]):
        raise ValueError("Reference input-vocabulary checkpoint differs")
    checkpoint = torch.load(reference, map_location="cpu", weights_only=False)
    input_nodes = int(checkpoint["model_state"]["node_embeddings.weight"].shape[0])
    if input_nodes != int(checkpoint["num_graph_nodes"]):
        raise ValueError("Reference input-vocabulary dimensions differ")
    del checkpoint
    gc.collect()
    torch.set_num_threads(1)

    per_seed = {}
    for seed in SEEDS:
        key = f"A1:{seed}"
        snapshot = prepared["configs"][key]
        config_path = repo / snapshot["snapshot"]
        if (sha256(config_path) != snapshot["sha256"] or
                snapshot["sha256"] != plan["runs"][key]["sha256"]):
            raise ValueError(f"Grouped prepared A1 configuration differs: {key}")
        config = read_json(config_path)
        protocol = config["comparison_protocol"]
        if (protocol.get("system") != "A1" or protocol.get("seed") != seed or
                protocol.get("confirmation_rows_used") != 0 or
                config["training_config"].get("seed") != seed):
            raise ValueError(f"Grouped A1 seed or confirmation scope differs: {key}")
        on_mapping = config["model_config"]
        if (on_mapping.get("constraint_representation") != "factorized" or
                on_mapping.get("pressure_enabled") is not True):
            raise ValueError(f"Grouped A1 pressure-on parent differs: {key}")
        off_mapping = {**on_mapping, "pressure_enabled": False}
        if {name for name in on_mapping if on_mapping[name] != off_mapping[name]} != {
                "pressure_enabled"}:
            raise ValueError("Pressure-off variant changed more than the intended switch")

        models = {}
        states = {}
        for mode, mapping in (("on", on_mapping), ("off", off_mapping)):
            set_seed(seed)
            cfg = ModelConfig.from_mapping(mapping)
            models[mode] = build_model(cfg.model, input_nodes, cfg)
            states[mode] = models[mode].state_dict()
        if (getattr(models["on"], "_pressure_enabled") is not True or
                getattr(models["off"], "_pressure_enabled") is not False or
                set(states["on"]) != set(states["off"])):
            raise ValueError(f"Pressure mode or model state keys differ: {key}")
        changed = [name for name in states["on"]
                   if not torch.equal(states["on"][name], states["off"][name])]
        if changed:
            raise ValueError(f"Seeded pressure initial states differ: {key}: {changed[:8]}")
        counts = {mode: sum(parameter.numel() for parameter in models[mode].parameters())
                  for mode in models}
        if counts["on"] != counts["off"]:
            raise ValueError(f"Pressure parameter counts differ: {key}")
        per_seed[str(seed)] = {
            "prepared_config_sha256": snapshot["sha256"],
            "initial_state_sha256": state_digest(states["on"]),
            "state_tensors": len(states["on"]),
            "parameters_each": counts["on"],
            "differing_initial_tensors": 0,
        }
        del models, states
        gc.collect()
    return {
        "status": "verified", "stage": "grouped_pressure_initialization_audit",
        "source_commit": SOURCE_COMMIT, "parent_plan_sha256": PLAN_SHA256,
        "source_sha256": sha256(Path(__file__).resolve()),
        "reference_b0_checkpoint_sha256": sha256(reference),
        "input_graph_nodes": input_nodes, "seeds": per_seed,
        "scope": "Construction-only pressure on/off parity; no trained pressure-off parent, fixed-pool comparison, message-only intervention, or confirmation claim.",
        "completed_at": datetime.now(timezone.utc).isoformat(),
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
                      "parameters_each": {seed: value["parameters_each"]
                                          for seed, value in result["seeds"].items()},
                      "output_sha256": sha256(output)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
