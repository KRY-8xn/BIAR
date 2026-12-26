"""BIAR-Transformer: Budgeted Importance-Aware Adaptive Resolution Transformer Classifier."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from src.models.grouping import Grouping
from src.models.patch_embed import PatchEmbed
from src.models.router import BudgetRouter
from src.models.scorer import ImportanceScorer


class BIARTransformerClassifier(nn.Module):
    """PatchEmbed -> Grouping -> ImportanceScorer -> BudgetRouter -> TransformerEncoder -> Head."""

    def __init__(
        self,
        embed_dim: int = 64,
        patch_size: int = 16,
        group_size: int = 8,
        budget_r: float = 0.25,
        n_layers: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.group_size = group_size
        self.budget_r = float(budget_r)

        self.patch_embed = PatchEmbed(
            in_chans=1, embed_dim=embed_dim, patch_size=patch_size
        )
        self.grouping = Grouping(group_size=group_size)
        self.scorer = ImportanceScorer(embed_dim=embed_dim, hidden_dim=32)
        self.router = BudgetRouter(
            embed_dim=embed_dim, group_size=group_size, budget_r=budget_r
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        patches = self.patch_embed(x)
        grouped = self.grouping(patches)
        scores = self.scorer(grouped)
        tokens, fine_mask = self.router(grouped, scores)  # (B, L_red, D), (B, G)

        h = self.encoder(tokens)
        h = self.norm(h)
        h = h.mean(dim=1)
        h = self.dropout(h)
        logits = self.head(h)

        if return_aux:
            return logits, scores, fine_mask
        return logits
