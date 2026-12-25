"""Unit tests for PatchEmbed, SSMBlock, and FullMambaClassifier."""

import pytest
import torch
import torch.nn.functional as F

from src.baselines.mamba_baseline import FullMambaClassifier
from src.models.patch_embed import PatchEmbed


def test_patch_embed_shape() -> None:
    model = PatchEmbed(in_chans=1, embed_dim=64, patch_size=16)
    x = torch.randn(2, 1, 131072)
    out = model(x)
    assert out.shape == (2, 8192, 64), f"Unexpected shape: {out.shape}"
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B3 test")
def test_full_mamba_forward_and_backward_cuda() -> None:
    device = torch.device("cuda")
    model = FullMambaClassifier(
        embed_dim=64, patch_size=16, n_layers=3, d_state=16, num_classes=2, dropout=0.1
    ).to(device)
    model.train()

    x = torch.randn(1, 1, 131072, device=device)
    y = torch.tensor([1], dtype=torch.long, device=device)

    logits = model(x)
    assert logits.shape == (1, 2), f"Unexpected logits shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Logits contain NaN/Inf"

    loss = F.cross_entropy(logits, y)
    loss.backward()

    has_nonzero_grad = False
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"NaN/Inf gradient in {name}"
        if param.grad.abs().sum().item() > 0.0:
            has_nonzero_grad = True
    assert has_nonzero_grad, "All gradients are zero"
