"""Baseline B1: Compact parameter-matched 1D CNN classifier for 131K ECG windows."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNN1DBaseline(nn.Module):
    """Multi-scale strided 1D CNN -> AdaptiveAvgPool -> Dropout -> Linear(2)."""

    def __init__(
        self,
        in_chans: int = 1,
        base_dim: int = 32,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_chans, base_dim, kernel_size=16, stride=8, padding=4, bias=False),
            nn.BatchNorm1d(base_dim),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv1d(base_dim, base_dim * 2, kernel_size=9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(base_dim * 2),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv1d(base_dim * 2, base_dim * 2, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(base_dim * 2),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv1d(base_dim * 2, base_dim * 4, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(base_dim * 4),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(base_dim * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.pool(h).squeeze(-1)
        h = self.dropout(h)
        return self.head(h)
