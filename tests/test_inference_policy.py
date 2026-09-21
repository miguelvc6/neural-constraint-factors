import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from torch_geometric.data import Data

from modules.inference_policy import (InferencePolicy, tagged_evaluation_directory,
                                      validate_h2_replay_inference)
from modules.h2_eval import collect_h2_variant_outputs


def test_bf16_does_not_fall_back_to_cpu():
    with pytest.raises(RuntimeError, match="requires a CUDA"):
        InferencePolicy("bf16", True).configure(torch.device("cpu"))


@pytest.mark.parametrize("tag", ["../old", ".", "..", "/tmp/results", "a/b", ""])
def test_output_tag_cannot_escape_protocol_directory(tag):
    with pytest.raises(ValueError):
        tagged_evaluation_directory(Path("evaluations"), tag, "test")


def test_output_protocol_and_split_are_separate():
    base = Path("evaluations")
    assert tagged_evaluation_directory(base, None, "test") == base
    assert tagged_evaluation_directory(base, "bf16-det", "test_verified") == base / "protocols/bf16-det/splits/test_verified"


def test_h2_rejects_different_numerics_and_weights(tmp_path):
    checkpoint, config = tmp_path / "checkpoint", tmp_path / "config"
    checkpoint.write_bytes(b"weights")
    config.write_bytes(b"config")
    expected = {"precision": "bf16", "batch_size": 32, "deterministic_algorithms": True}
    manifest = {"inference": dict(expected), **{
        k: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for k, p in (("checkpoint", checkpoint), ("config", config))}}
    kwargs = dict(require_record=True, checkpoint_path=checkpoint, config_path=config)
    validate_h2_replay_inference(manifest, expected, **kwargs)
    for key, replacement in (("precision", "fp32"), ("batch_size", 256), ("deterministic_algorithms", False)):
        with pytest.raises(ValueError, match="inference mismatch"):
            validate_h2_replay_inference(manifest, {**expected, key: replacement}, **kwargs)
    checkpoint.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checkpoint differs"):
        validate_h2_replay_inference(manifest, expected, **kwargs)
    with pytest.raises(ValueError, match="lacks inference provenance"):
        validate_h2_replay_inference({**manifest, "inference": None}, expected, **kwargs)


def test_h2_deterministic_replay_checks_predictions():
    class Model:
        def eval(self):
            return self

        def forward_for_evaluation(self, batch):
            return {"edit_logits": torch.tensor([[[1., 0.]] * 6])}

    kwargs = dict(model=Model(), dataset=[Data(x=torch.ones(1, 1),
                  edge_index=torch.empty((2, 0), dtype=torch.long), y=torch.zeros(1, 6, dtype=torch.long))],
                  device=torch.device("cpu"), variant_name="normal", exposure_counts={},
                  family_lookup=lambda *args: "single", batch_size=1, collect_factor_records=False,
                  require_replay_match=True)
    matched = collect_h2_variant_outputs(**kwargs, precomputed_predictions=torch.zeros(1, 6, dtype=torch.long))
    assert matched["normal_replay_rows_verified"] == 1
    with pytest.raises(RuntimeError, match="normal replay changed"):
        collect_h2_variant_outputs(**kwargs, precomputed_predictions=torch.ones(1, 6, dtype=torch.long))


def test_cli_requires_separate_output_for_bf16(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "src/09_eval.py"
    spec = importlib.util.spec_from_file_location("eval_precision_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(path), "--inference-precision", "bf16"])
    with pytest.raises(ValueError, match="requires --evaluation-tag"):
        module.parse_args()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA smoke check")
def test_cuda_bf16_policy_is_repeatable():
    policy = InferencePolicy("bf16", True)
    policy.prepare_environment()
    device = torch.device("cuda")
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    try:
        policy.configure(device)
        layer = torch.nn.Linear(64, 32).to(device).eval()
        x = torch.arange(128, device=device, dtype=torch.float32).reshape(2, 64)
        with torch.no_grad(), policy.autocast(device):
            a, b = layer(x), layer(x)
        assert a.dtype == torch.bfloat16 and torch.equal(a, b)
        provenance = policy.provenance(device, 2)
        assert provenance["deterministic_algorithms"] and not provenance["cuda_matmul_allow_tf32"]
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous[2:4]
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = previous[4:]
