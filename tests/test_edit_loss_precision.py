import pytest
import torch
import torch.nn.functional as F

from modules.training_utils import edit_cross_entropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_edit_loss_and_reductions_stay_float32(dtype):
    logits = torch.tensor([[.125, 1.5, -1e4], [4.0, -2.5, .75]], dtype=dtype, requires_grad=True)
    targets = torch.tensor([0, 2])
    loss = edit_cross_entropy(logits, targets)
    reference = F.cross_entropy(logits.detach().float(), targets, reduction="none")
    assert loss.dtype == torch.float32
    assert loss.mean().dtype == torch.float32
    assert torch.equal(loss.detach(), reference)
    loss.mean().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_masked_large_logits_do_not_change_supported_class_loss():
    logits = torch.tensor([[1.0, -998244352.0, 2.0]], dtype=torch.bfloat16, requires_grad=True)
    loss = edit_cross_entropy(logits, torch.tensor([2]))
    expected = F.cross_entropy(logits.detach()[:, [0, 2]].float(), torch.tensor([1]), reduction="none")
    assert torch.equal(loss.detach(), expected)
    loss.sum().backward()
    assert logits.grad[0, 1] == 0
    assert torch.isfinite(logits.grad).all()
