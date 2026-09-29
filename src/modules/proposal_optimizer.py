"""Optimizer selection for proposal-model training."""

from collections.abc import Iterable

import torch

from modules.config import TrainingConfig


def make_proposal_optimizer(
    parameters: Iterable[torch.nn.Parameter], config: TrainingConfig
) -> torch.optim.Optimizer:
    """Preserve historical Adam runs while allowing explicit decoupled decay."""
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[config.optimizer]
    return optimizer_class(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
