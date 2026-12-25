"""Baseline B3: Full-resolution pure-PyTorch Mamba classifier."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.evaluation.efficiency import profile_model
from src.models.patch_embed import PatchEmbed
from src.models.ssm_block import SSMBlock


class FullMambaClassifier(nn.Module):
    """PatchEmbed -> n_layers x SSMBlock -> LayerNorm -> MeanPool -> Dropout -> Linear."""

    def __init__(
        self,
        embed_dim: int = 64,
        patch_size: int = 16,
        n_layers: int = 3,
        d_state: int = 16,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            in_chans=1, embed_dim=embed_dim, patch_size=patch_size
        )
        self.blocks = nn.ModuleList(
            [SSMBlock(d_model=embed_dim, d_state=d_state) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, N)
        h = self.patch_embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        h = h.mean(dim=1)
        h = self.dropout(h)
        return self.head(h)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FullMambaClassifier(
        embed_dim=64, patch_size=16, n_layers=3, d_state=16, num_classes=2, dropout=0.1
    ).to(device)
    x = torch.randn(1, 1, 131072, device=device)

    stats = profile_model(model, x, n_warmup=5, n_runs=20)
    n_params = sum(p.numel() for p in model.parameters())
    print("B3 FullMambaClassifier Smoke Profile (untrained, input=(1, 1, 131072))")
    print("=" * 68)
    print(f"Device:   {device}")
    print(f"Params:   {n_params:,}")
    print(f"Latency:  {stats['latency']['mean_ms']:.2f} +/- {stats['latency']['std_ms']:.2f} ms")
    print(f"Peak VRAM:{stats['peak_mb']:.2f} MB")
    print(f"Energy:   {stats['energy']}")


if __name__ == "__main__":
    main()
