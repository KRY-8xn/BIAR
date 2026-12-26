"""Baseline B2: Full-resolution Transformer encoder on 8,192 ECG patches (L=131072)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.patch_embed import PatchEmbed


class FullTransformerBaseline(nn.Module):
    """PatchEmbed -> Sinusoidal PE -> n_layers x TransformerEncoderLayer -> MeanPool -> Head."""

    def __init__(
        self,
        embed_dim: int = 64,
        patch_size: int = 16,
        n_layers: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 256,
        max_len: int = 8192,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            in_chans=1, embed_dim=embed_dim, patch_size=patch_size
        )

        # Fixed sinusoidal positional encoding (no extra params, supports up to max_len)
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, N)
        h = self.patch_embed(x)  # (B, P, D)
        h = h + self.pe[:, : h.shape[1]].to(h.dtype)
        h = self.encoder(h)
        h = self.norm(h)
        h = h.mean(dim=1)
        h = self.dropout(h)
        return self.head(h)
