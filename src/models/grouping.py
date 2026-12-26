"""Token grouping module for BIAR adaptive resolution."""

from __future__ import annotations

import torch
import torch.nn as nn


class Grouping(nn.Module):
    """Group consecutive patch tokens into non-overlapping blocks of size group_size.

    Input:  (B, P, D)
    Output: (B, P // group_size, group_size, D)
    """

    def __init__(self, group_size: int = 8) -> None:
        super().__init__()
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, P, D), got shape {tuple(x.shape)}")
        bsz, n_patches, dim = x.shape
        if n_patches % self.group_size != 0:
            raise ValueError(
                f"Number of patches P={n_patches} is not divisible by group_size={self.group_size}"
            )
        n_groups = n_patches // self.group_size
        return x.view(bsz, n_groups, self.group_size, dim)
