"""Callable guard-only comparison on a caller-supplied authentic CPU PyG batch.

No model forward, optimizer, dataset mutation or output files. Run in an isolated
checkout; see docs-technical/17_training_stability.md for an invocation.
"""
import importlib.util
from pathlib import Path
import statistics
import sys
import time

import torch


def benchmark_factor_validation(cpu_batch, num_factor_types, *, device="cuda", repeats=10, warmup=2):
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive and warmup nonnegative")
    if any(value.device.type != "cpu" for _, value in cpu_batch if torch.is_tensor(value)):
        raise ValueError("supply the original CPU batch, before device transfer")
    path = Path(__file__).resolve().parents[1] / "src/07_train.py"
    spec = importlib.util.spec_from_file_location("factor_guard_benchmark_trainer", path)
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    device = torch.device(device)
    validation = trainer._prepare_factor_batch_validation(
        cpu_batch, num_factor_types=num_factor_types, validate_factor_labels=True,
    )
    device_batch = cpu_batch.clone().to(device)
    logits = torch.zeros(validation.graph_index.numel(), device=device)
    graph_index = validation.graph_index.to(device)

    def legacy():
        trainer._assert_factor_type_ids_supported(device_batch, num_factor_types)
        trainer._assert_factor_labels_batch(device_batch)
        trainer._assert_factor_logit_alignment(device_batch, logits, graph_index)

    def prepared():
        expectations = trainer._prepare_factor_batch_validation(
            cpu_batch, num_factor_types=num_factor_types, validate_factor_labels=True,
        )
        trainer._assert_factor_logit_alignment(
            device_batch, logits, graph_index, validation=expectations,
        )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    samples = {"legacy": [], "prepared": []}
    for iteration in range(warmup + repeats):
        order = (("legacy", legacy), ("prepared", prepared))
        if iteration % 2:
            order = order[::-1]
        for name, run in order:
            synchronize()
            start = time.perf_counter()
            run()
            synchronize()
            if iteration >= warmup:
                samples[name].append(time.perf_counter() - start)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {
        "device": str(device), "graphs": getattr(cpu_batch, "num_graphs", 1),
        "factors": logits.numel(), "repeats": repeats,
        "median_seconds": medians, "samples_seconds": samples,
        "guard_speedup": medians["legacy"] / medians["prepared"],
    }
