"""Explicit inference arithmetic and provenance for comparable evaluations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess

import torch


def candidate_decoder_enabled(decoder: str, trained_with_safety: bool) -> bool:
    if decoder not in {"auto", "argmax", "candidates"}:
        raise ValueError("Unknown decoder")
    return trained_with_safety if decoder == "auto" else decoder == "candidates"


@dataclass(frozen=True)
class InferencePolicy:
    precision: str = "fp32"
    deterministic: bool = False

    def __post_init__(self):
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("Inference precision must be fp32 or bf16")

    def prepare_environment(self):
        """Call before CUDA initialization; never silently relax determinism."""
        if self.deterministic:
            if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
                raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    def configure(self, device: torch.device):
        if self.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("BF16 evaluation requires a CUDA device with BF16 support")
        if self.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    def autocast(self, device: torch.device):
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16")

    def provenance(self, device: torch.device, batch_size: int) -> dict:
        root = Path(__file__).resolve().parents[2]
        source_names = ("src/09_eval.py", "src/modules/inference_policy.py",
                        "src/modules/h2_eval.py", "src/modules/evaluation_artifacts.py",
                        "src/modules/models.py", "src/modules/factor_dispatch.py")
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            dirty = bool(subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True).strip())
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = None, None
        return {
            "precision": self.precision, "autocast": self.precision == "bf16",
            "deterministic_requested": self.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "batch_size": batch_size,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(), "python_version": platform.python_version(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "source_commit": commit, "source_tracked_dirty": dirty,
            "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_names},
        }


def tagged_evaluation_directory(base: Path, tag: str | None, split: str) -> Path:
    if tag is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
            raise ValueError("Evaluation tag must be a single alphanumeric path component")
        base = base / "protocols" / tag
    return base if split == "test" else base / "splits" / split


def validate_h2_replay_inference(manifest: dict, expected: dict, *, require_record: bool,
                                 checkpoint_path: Path, config_path: Path):
    recorded = manifest.get("inference")
    if recorded is None:
        if require_record:
            raise ValueError("H2 normal replay lacks inference provenance")
    elif recorded != expected:
        # H2 must compare masks under exactly the same batch grouping, backend,
        # source, precision and device policy as its normal prediction replay.
        differences = sorted(key for key in recorded.keys() | expected.keys() if recorded.get(key) != expected.get(key))
        raise ValueError(f"H2 normal replay inference mismatch: {differences}")
    for key, path in (("checkpoint", checkpoint_path), ("config", config_path)):
        if (manifest.get(key) or {}).get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"H2 normal replay {key} differs from the loaded model")
