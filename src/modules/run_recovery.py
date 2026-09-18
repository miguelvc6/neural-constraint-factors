"""Portable run provenance and atomic, epoch-boundary training recovery.

This module changes artifact persistence only. It is deliberately separate from
the hash-bound dataset/validator implementation.
"""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from modules.evaluation_artifacts import atomic_write_json, repository_relative_path, sha256_file
from modules.model_store import atomic_torch_save

ROOT = Path(__file__).resolve().parents[2]
RECOVERY_FILENAME = "checkpoint.recovery.pth"


def portable_provenance(value):
    """Relocate repository-owned paths without changing any content identities."""
    if isinstance(value, dict):
        return {key: portable_provenance(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_provenance(item) for item in value]
    if isinstance(value, str) and value.startswith(str(ROOT) + "/"):
        return repository_relative_path(Path(value))
    return value


def recovery_contract(config_path, provenance, trainer_path):
    config = json.loads(Path(config_path).read_text())
    return {
        "config": config,
        "provenance": portable_provenance(provenance),
        "code": {repository_relative_path(path): sha256_file(path) for path in (
            Path(trainer_path), Path(__file__), ROOT / "src/modules/models.py",
            ROOT / "src/modules/training_utils.py", ROOT / "src/modules/reranker.py",
            ROOT / "src/modules/data_encoders.py", ROOT / "src/modules/config.py",
        )},
        "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "environment": {key: os.environ.get(key) for key in (
                        "TRAIN_DISABLE_AMP", "TRAIN_CUDA_PREFETCH", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
    }


class TrainingInterrupted(RuntimeError):
    """A requested epoch boundary stop; never a completed scientific run."""


class EpochRecovery:
    def __init__(self, directory, contract, *, resume=False, stop_after_epoch=None):
        self.path = Path(directory) / RECOVERY_FILENAME
        self.contract = contract
        self.resume = resume
        self.stop_after_epoch = stop_after_epoch
        if stop_after_epoch is not None and stop_after_epoch < 1:
            raise ValueError("stop_after_epoch must be positive")
        if resume and not self.path.is_file():
            raise FileNotFoundError(f"No epoch recovery checkpoint: {self.path}")
        if not resume and self.path.exists():
            raise ValueError(f"Recovery checkpoint exists; use --resume or a new run: {self.path}")

    def restore(self, model, optimizer, scheduler):
        if not self.resume:
            return None
        saved = torch.load(self.path, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != 1 or saved.get("contract") != self.contract:
            raise ValueError("Recovery contract differs: code, config, data/proposal or runtime changed")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        rng = saved["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA recovery requires CUDA")
            torch.cuda.set_rng_state_all(rng["cuda"])
        return saved["progress"]

    def save(self, model, optimizer, scheduler, progress):
        payload = {
            "schema_version": 1, "contract": self.contract,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "progress": copy.deepcopy(progress),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        atomic_torch_save(payload, self.path)
        atomic_write_json(self.path.with_suffix(".json"), {
            "schema_version": 1, "completed_epochs": progress["completed_epochs"],
            "best_epoch": progress["best_epoch"] + 1,
            "stopped_early": progress["stopped_early"],
            "checkpoint": {"path": repository_relative_path(self.path), "sha256": sha256_file(self.path)},
        })
        # Readable epoch history for monitoring; never marks a run complete.
        if "history" in progress:
            atomic_write_json(self.path.parent / "training_progress.json", {
                "status": "stopped_early" if progress["stopped_early"] else "in_progress",
                "completed_epochs": progress["completed_epochs"],
                "best_epoch": progress["best_epoch"] + 1,
                "history": progress["history"],
            })
        if self.stop_after_epoch is not None and progress["completed_epochs"] >= self.stop_after_epoch:
            raise TrainingInterrupted(f"Stopped after epoch {progress['completed_epochs']}; resume with --resume")


def write_training_completion(directory):
    directory = Path(directory)
    artifacts = {}
    for name in ("config.json", "checkpoint.pth", "training_history.json"):
        path = directory / name
        artifacts[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    history = json.loads((directory / "training_history.json").read_text())
    atomic_write_json(directory / "training_complete.json", {
        "schema_version": 1, "status": "complete", "artifacts": artifacts,
        "completed_epochs": len(history["train_loss"]), "best_epoch": history["best_epoch"],
    })
