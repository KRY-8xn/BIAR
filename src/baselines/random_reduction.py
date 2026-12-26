"""Baseline B5: Seeded random group selection + coarse merge (equal budget r)."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from src.models.biar_mamba import BIARMambaClassifier


class RandomReductionClassifier(nn.Module):
    """Reuses BIAR-Mamba backbone and BudgetRouter, replacing scorer with seeded random scores."""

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
        seed: int = 42,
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
        self.seed = int(seed)
        self._gen = torch.Generator()
        self._gen.manual_seed(self.seed)

    def reset_seed(self, seed: int | None = None) -> None:
        self._gen.manual_seed(self.seed if seed is None else int(seed))

    def load_backbone_from_biar(self, state_dict: dict) -> None:
        """Load trained BIAR-Mamba weights into the shared backbone and router."""
        self.core.load_state_dict(state_dict, strict=True)

    def _random_scores(self, bsz: int, n_groups: int, device: torch.device) -> torch.Tensor:
        return torch.rand((bsz, n_groups), generator=self._gen, dtype=torch.float32).to(device)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        patches = self.core.patch_embed(x)
        grouped = self.core.grouping(patches)
        bsz, n_groups = grouped.shape[:2]
        scores = self._random_scores(bsz, n_groups, grouped.device)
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
