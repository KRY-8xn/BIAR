"""Signal-only importance scorer for BIAR groups."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImportanceScorer(nn.Module):
    """Compute a scalar importance score in [0, 1] for each token group.

    Operates strictly on signal patch embeddings (never sees labels):
      depthwise Conv1d(k=3, pad=1) -> GELU -> LayerNorm -> mean pool
      -> Linear(D, hidden_dim) -> GELU -> Linear(hidden_dim, 1) -> Sigmoid

    Input:  (B, G, group_size, D)
    Output: (B, G) in [0, 1]
    """

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=3,
            padding=1,
            groups=embed_dim,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, G, group_size, D)
        bsz, n_groups, group_size, dim = x.shape
        h = x.view(bsz * n_groups, group_size, dim)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        h = self.norm(h)
        h = h.mean(dim=1)  # (B * G, D)
        scores = torch.sigmoid(self.mlp(h)).view(bsz, n_groups)
        return scores
