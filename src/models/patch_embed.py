"""1D ECG Patch Embedding module."""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Split a 1D ECG signal into non-overlapping patches and project to embed_dim.

    Input:  (B, in_chans, N)
    Output: (B, N // patch_size, embed_dim)
    """

    def __init__(
        self,
        in_chans: int = 1,
        embed_dim: int = 64,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.proj = nn.Conv1d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)        # (B, embed_dim, N // patch_size)
        x = x.transpose(1, 2)   # (B, N // patch_size, embed_dim)
        x = self.norm(x)
        return x
