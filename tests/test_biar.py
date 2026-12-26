"""Unit tests for BIAR grouping, scorer, router, and BIARMambaClassifier."""

import pytest
import torch
import torch.nn.functional as F

from src.models.biar_mamba import BIARMambaClassifier
from src.models.grouping import Grouping
from src.models.router import BudgetRouter
from src.models.scorer import ImportanceScorer


def test_grouping_shape() -> None:
    grp = Grouping(group_size=8)
    x = torch.randn(2, 8192, 64)
    out = grp(x)
    assert out.shape == (2, 1024, 8, 64)

    with pytest.raises(ValueError):
        grp(torch.randn(2, 8193, 64))


def test_importance_scorer_shape_and_range() -> None:
    scorer = ImportanceScorer(embed_dim=64, hidden_dim=32)
    x = torch.randn(2, 1024, 8, 64)
    scores = scorer(x)
    assert scores.shape == (2, 1024)
    assert torch.isfinite(scores).all()
    assert (scores >= 0.0).all() and (scores <= 1.0).all()


def test_budget_router_shape_and_mask() -> None:
    router = BudgetRouter(embed_dim=64, group_size=8, budget_r=0.25)
    grouped = torch.randn(2, 1024, 8, 64)
    scores = torch.rand(2, 1024)
    tokens, fine_mask = router(grouped, scores)

    assert tokens.shape == (2, 256 * 8 + 768, 64)  # 2816
    assert fine_mask.shape == (2, 1024)
    assert torch.all(fine_mask.sum(dim=1) == 256)
    assert torch.isfinite(tokens).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BIAR-Mamba test")
def test_biar_mamba_forward_and_backward_cuda() -> None:
    device = torch.device("cuda")
    model = BIARMambaClassifier(
        embed_dim=64,
        patch_size=16,
        group_size=8,
        budget_r=0.25,
        n_layers=3,
        d_state=16,
        num_classes=2,
        dropout=0.1,
    ).to(device)
    model.train()

    x = torch.randn(1, 1, 131072, device=device)
    y = torch.tensor([1], dtype=torch.long, device=device)

    logits, scores, fine_mask = model(x, return_aux=True)
    assert logits.shape == (1, 2)
    assert scores.shape == (1, 1024)
    assert fine_mask.shape == (1, 1024)
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(logits, y)
    loss.backward()

    scorer_nonzero = False
    backbone_nonzero = False
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"NaN/Inf grad for {name}"
        grad_sum = param.grad.abs().sum().item()
        if name.startswith("scorer.") and grad_sum > 0.0:
            scorer_nonzero = True
        if name.startswith("blocks.") and grad_sum > 0.0:
            backbone_nonzero = True

    assert scorer_nonzero, "Scorer received zero gradients!"
    assert backbone_nonzero, "Backbone received zero gradients!"
