from __future__ import annotations

import pytest
import torch

from modules.config import TrainingConfig
from modules.proposal_optimizer import make_proposal_optimizer


def test_optimizer_choice_round_trips_and_rejects_invalid_value() -> None:
    assert TrainingConfig.from_mapping({}).optimizer == "adam"
    adamw = TrainingConfig.from_mapping({"optimizer": "AdamW"})
    assert adamw.optimizer == "adamw"
    assert TrainingConfig.from_mapping(adamw.to_dict()).optimizer == "adamw"
    with pytest.raises(ValueError, match="optimizer"):
        TrainingConfig.from_mapping({"optimizer": "sgd"})


def test_zero_task_gradient_separates_coupled_and_decoupled_decay() -> None:
    # The saved A1 parent has nearly zero gold-edit weights. A no-task-gradient
    # parameter exposes the two update rules without relying on a large model.
    outcomes = {}
    for name in ("adam", "adamw"):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        config = TrainingConfig.from_mapping(
            {"optimizer": name, "learning_rate": 0.1, "weight_decay": 0.01}
        )
        optimizer = make_proposal_optimizer([parameter], config)
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        outcomes[name] = (type(optimizer), parameter.item())

    assert outcomes["adam"][0] is torch.optim.Adam
    assert outcomes["adamw"][0] is torch.optim.AdamW
    assert outcomes["adam"][1] == pytest.approx(0.9)
    assert outcomes["adamw"][1] == pytest.approx(0.999)
