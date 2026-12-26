"""Baseline B6: Heuristic local signal-energy scorer + coarse merge (equal budget r)."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from src.models.biar_mamba import BIARMambaClassifier


class HeuristicEnergyClassifier(nn.Module):
    """Reuses BIAR-Mamba backbone and BudgetRouter, replacing scorer with local raw-signal energy.

    No learned scorer weights are used: each 1-second group (patch_size * group_size samples)
    is scored by its mean squared amplitude, min-max normalized per sample to [0, 1].
    """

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
        self.group_raw_len = patch_size * group_size

    def load_backbone_from_biar(self, state_dict: dict) -> None:
        """Load trained BIAR-Mamba weights into the shared backbone and router."""
        self.core.load_state_dict(state_dict, strict=True)

    def _energy_scores(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L) -> (B, G) in [0, 1]
        bsz, _, sig_len = x.shape
        n_groups = sig_len // self.group_raw_len
        xg = x[:, 0, : n_groups * self.group_raw_len].float().view(bsz, n_groups, self.group_raw_len)
        energy = (xg ** 2).mean(dim=-1)  # (B, G)
        e_min = energy.amin(dim=1, keepdim=True)
        e_max = energy.amax(dim=1, keepdim=True)
        return (energy - e_min) / (e_max - e_min + 1e-6)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        patches = self.core.patch_embed(x)
        grouped = self.core.grouping(patches)
        scores = self._energy_scores(x)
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
