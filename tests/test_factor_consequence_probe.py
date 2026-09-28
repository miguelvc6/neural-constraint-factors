"""Scientific-contract tests for the frozen candidate-consequence pilot."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_factor_consequence_probe.py"
spec = importlib.util.spec_from_file_location("factor_consequence_probe", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def row(split="train", key="train-0"):
    return {
        "identity": {"split": split, "source_key": key, "split_row_index": 0, "constraint_type": "single"},
        "candidate_outcome": torch.tensor([[1, 1], [0, 1], [1, 2]], dtype=torch.long),
        "pre_outcome": torch.tensor([0, 1]), "primary_factor_index": 0,
        "factor_type": torch.tensor([7, 11]), "factor_ids": torch.tensor([100, 101]),
        "a1_factor_states": torch.tensor([[1., 2., 3., 4.], [2., 4., 6., 8.]]),
        "b0_graph": torch.tensor([1., 2., 3., 4.]),
        "b0_scope_features": torch.tensor([[1., 2., 3., 4., 5., 6.], [2., 3., 4., 5., 6., 7.]]),
        "factor_metadata": torch.tensor([[0., 1., 2.], [2., 3., 4.]]),
        "candidate_edit": torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.], [0., 2., 0., 2.]]),
        "a1_existing_post_logits": torch.tensor([[1., 2.], [-1., 2.], [1., -2.]]),
        "a1_scores": torch.tensor([-1., -2., 0.]), "b0_scores": torch.tensor([-2., 0., -1.]),
        "base_preserved": torch.tensor([True, True, False]),
        "candidates": torch.zeros(3, 6, dtype=torch.long),
    }


class MemoryCache:
    def __init__(self):
        self.train = [row()]
        self.val = [row("val", "val-0")]

    def rows(self, split, seed=None):
        if split not in {"train", "val"}:
            raise ValueError("test forbidden")
        yield from getattr(self, split)


def test_training_statistics_never_fit_validation_features_or_labels():
    cache = MemoryCache()
    first = probe.collect_training_statistics(cache)
    cache.val[0]["a1_factor_states"] += 1000
    cache.val[0]["candidate_outcome"][:] = 2
    second = probe.collect_training_statistics(cache)
    for key in probe.FEATURES:
        assert torch.equal(first["normalizers"][key]["mean"], second["normalizers"][key]["mean"])
    assert torch.equal(first["weights"], second["weights"])
    assert torch.equal(first["priors"], second["priors"])


def test_balancing_reduces_candidates_and_factors_before_graph_average():
    cache = MemoryCache()
    statistics = probe.collect_training_statistics(cache)
    label_counts = torch.tensor(list(statistics["weighted_label_counts"].values()))
    assert torch.allclose(label_counts.sum(), torch.tensor(1.))
    contributions = label_counts * statistics["weights"]
    assert torch.allclose(contributions.sum(1), torch.tensor([0.5, 0.5]))
    assert torch.allclose(contributions[0, :2], torch.tensor([0.25, 0.25]))


def test_split_overlap_is_rejected():
    cache = MemoryCache()
    cache.val[0]["identity"]["source_key"] = "train-0"
    with pytest.raises(ValueError, match="overlap"):
        probe.collect_training_statistics(cache)


def test_invalid_cache_rows_and_nonfinite_predictions_fail():
    sample = row()
    with pytest.raises(ValueError, match="matching train/val"):
        probe.validate_row(sample, "test")
    sample["candidate_edit"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        probe.validate_row(sample, "train")
    with pytest.raises(FloatingPointError):
        probe.probabilities_checked(torch.tensor([[float("inf"), 0., 1.]]))


@pytest.mark.parametrize("kind", ["a1", "b0"])
def test_head_gradients_finite_and_budget_matched(kind):
    cache = MemoryCache()
    statistics = probe.collect_training_statistics(cache)
    dimensions = {k: len(v["mean"]) for k, v in statistics["normalizers"].items()}
    head = probe.ConsequenceHead(kind, dimensions, statistics["types"], budget=10000)
    parameters = sum(p.numel() for p in head.parameters())
    assert 9800 < parameters <= 10000
    x, types, labels = probe.prepare_row(cache.train[0], kind, statistics, torch.device("cpu"))
    logits = head(x, types)
    assert logits.shape == (6, 3)
    torch.nn.functional.cross_entropy(logits, labels).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_unknown_is_loss_of_proven_satisfaction_not_a_secondary_regression():
    sample = row()
    truth = torch.nn.functional.one_hot(sample["candidate_outcome"], 3).float()
    assert torch.allclose(probe.candidate_risks(truth, sample), torch.tensor([0., 1., 1.5]))
    # Force selection of the unknown secondary outcome by a shared B0 prior.
    sample["b0_scores"] = torch.tensor([-100., -100., 0.])
    selected = probe.selection_metrics(truth, sample, (1.0,))["1.0"]
    assert selected["candidate_index"] == 2
    assert selected["secondary_regressions"] == 0
    assert selected["lost_checkable"] == 1
    assert selected["normalized_regret"] == 1.0


def test_exact_symbolic_control_and_constant_prior_contrast():
    sample = row()
    truth = torch.nn.functional.one_hot(sample["candidate_outcome"], 3).float()
    assert probe.known_contrast_accuracy(truth, sample["candidate_outcome"]) == 1.0
    constant = torch.full_like(truth, 1 / 3)
    assert probe.known_contrast_accuracy(constant, sample["candidate_outcome"]) == 0.5
    selected = probe.selection_metrics(truth, sample, (0.0,))["0.0"]
    assert selected["regret"] == 0
    assert selected["candidate_index"] == 0
    metrics = probe.ClassificationMetrics()
    metrics.add(truth, sample["candidate_outcome"], sample["factor_type"])
    summary = metrics.summary()["macro_family"]
    assert summary["brier"] == 0
    assert summary["balanced_accuracy"] == 1


def test_weighted_ce_posterior_is_prior_corrected_and_absent_classes_explicit():
    true = torch.tensor([[0.2, 0.5, 0.3]])
    weights = torch.tensor([[4., 0.5, 2.]])
    weighted = true * weights
    weighted /= weighted.sum(-1, keepdim=True)
    corrected = probe.probabilities_checked(weighted.log(), weights, torch.tensor([0]))
    assert torch.allclose(corrected, true, atol=1e-6)
    absent = probe.probabilities_checked(torch.zeros(1, 3), torch.tensor([[1., 2., 0.]]), torch.tensor([0]))
    assert absent[0, 2] == 0
    assert torch.allclose(absent.sum(-1), torch.ones(1))


def test_binary_baseline_reports_known_only_calibration():
    sample = row()
    p = torch.nn.functional.one_hot(sample["candidate_outcome"], 3).float()
    metrics = probe.ClassificationMetrics()
    metrics.add(p, sample["candidate_outcome"], sample["factor_type"], known_only=True)
    result = metrics.summary()
    assert sum(value["count"] for value in result["per_family"].values()) == 5
    assert all(2 not in value["supported_classes"] for value in result["per_family"].values())


def write_cache(root, split):
    folder = root / split
    folder.mkdir(parents=True)
    contract = {"schema_version": 1}
    manifest = {"schema_version": 1, "split": split, "cache_contract_sha256": probe.digest_json(contract)}
    (root / "manifest.json").write_text(json.dumps(contract))
    (folder / "manifest.json").write_text(json.dumps(manifest))
    rows = [row(split, f"{split}-0")]
    chunk = folder / "chunk-000.pt"
    torch.save({"schema_version": 1, "rows": rows}, chunk)
    (folder / "chunk-000.json").write_text(json.dumps({"schema_version": 1,
        "split_manifest_sha256": probe.digest_json(manifest), "begin": 0, "end": 1,
        "row_identities_sha256": probe.digest_json([r["identity"] for r in rows]),
        "sha256": probe.sha256(chunk), "bytes": chunk.stat().st_size}))
    (folder / "summary.json").write_text(json.dumps({"status": "complete", "schema_version": 1,
        "split": split, "rows": 1, "manifest_sha256": probe.sha256(folder / "manifest.json"),
        "chunks": [{"path": chunk.name, "rows": 1, "sha256": probe.sha256(chunk)}]}))


def test_cpu_smoke_training_controls_and_canonical_evaluation(tmp_path):
    train_root, val_root = tmp_path / "traincache", tmp_path / "valcache"
    write_cache(train_root, "train")
    write_cache(val_root, "val")
    output = tmp_path / "run"
    args = probe.parser().parse_args(["--train-cache", str(train_root), "--val-cache", str(val_root),
        "--output-dir", str(output), "--model", "a1", "--device", "cpu", "--epochs", "2",
        "--parameter-budget", "10000", "--batch-rows", "1"])
    probe.run(args)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert set(summary["metrics"]) == {"learned", "train_family_class_prior", "a1_existing_binary_head",
                                       "exact_symbolic_pool", "original_b0_proposal", "original_a1_proposal"}
    checkpoint = torch.load(output / "last.pt", weights_only=False)
    assert "optimizer" in checkpoint and "rng" in checkpoint
    canonical = tmp_path / "canonical"
    evaluate = probe.parser().parse_args(["--val-cache", str(val_root), "--evaluate-only", str(output / "best.pt"),
                                         "--output-dir", str(canonical), "--device", "cpu"])
    probe.run(evaluate)
    final = json.loads((canonical / "summary.json").read_text())
    assert final["evaluation_only"] and final["metrics"] == summary["metrics"]
    # A changed canonical input is rejected rather than silently reevaluated.
    chunk = val_root / "val" / "chunk-000.pt"
    payload = torch.load(chunk, weights_only=False)
    payload["rows"][0]["candidate_edit"] += 1
    torch.save(payload, chunk)
    evaluate.output_dir = str(tmp_path / "wrong-cache")
    with pytest.raises(ValueError, match="receipt integrity"):
        probe.run(evaluate)
