"""Baseline B4: Uniform-stride group selection + coarse merge (equal budget r)."""

from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn as nn

from src.models.biar_mamba import BIARMambaClassifier


class UniformReductionClassifier(nn.Module):
    """Reuses BIAR-Mamba backbone and BudgetRouter, replacing scorer with uniform stride."""

    def __init__(
        self,
        embed_dim: int = 64,
        patch_size: int = 16,
        group_size: int = 8,
        budget_r: float = 0.25,
        n_layers: int = 3,
        d_state: int = 16,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.core = BIARMambaClassifier(
            embed_dim=embed_dim,
            patch_size=patch_size,
            group_size=group_size,
            budget_r=budget_r,
            n_layers=n_layers,
            d_state=d_state,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.budget_r = float(budget_r)

    def load_backbone_from_biar(self, state_dict: dict) -> None:
        """Load trained BIAR-Mamba weights into the shared backbone and router."""
        self.core.load_state_dict(state_dict, strict=True)

    def _uniform_scores(self, bsz: int, n_groups: int, device: torch.device) -> torch.Tensor:
        k = max(1, min(math.ceil(self.budget_r * n_groups), n_groups))
        idx = torch.linspace(0, n_groups - 1, steps=k, device=device).round().long()
        # Ensure exactly k unique indices even if rounding collides
        if idx.unique().numel() < k:
            stride = max(1, n_groups // k)
            idx = (torch.arange(k, device=device) * stride) % n_groups
        scores = torch.zeros((bsz, n_groups), device=device, dtype=torch.float32)
        scores[:, idx] = 1.0
        return scores

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        patches = self.core.patch_embed(x)
        grouped = self.core.grouping(patches)
        bsz, n_groups = grouped.shape[:2]
        scores = self._uniform_scores(bsz, n_groups, grouped.device)
        tokens, fine_mask = self.core.router(grouped, scores)

        h = tokens
        for blk in self.core.blocks:
            h = blk(h)
        h = self.core.norm(h)
        h = h.mean(dim=1)
        h = self.core.dropout(h)
        logits = self.core.head(h)

        if return_aux:
            return logits, scores, fine_mask
        return logits
