"""BIAR-Mamba: Budgeted Importance-Aware Adaptive Resolution Mamba Classifier."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from src.evaluation.efficiency import profile_model
from src.models.grouping import Grouping
from src.models.patch_embed import PatchEmbed
from src.models.router import BudgetRouter
from src.models.scorer import ImportanceScorer
from src.models.ssm_block import SSMBlock


class BIARMambaClassifier(nn.Module):
    """PatchEmbed -> Grouping -> ImportanceScorer -> BudgetRouter -> SSMBlocks -> Head."""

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
        self.blocks = nn.ModuleList(
            [SSMBlock(d_model=embed_dim, d_state=d_state) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # x: (B, 1, N)
        patches = self.patch_embed(x)            # (B, P, D)
        grouped = self.grouping(patches)         # (B, G, group_size, D)
        scores = self.scorer(grouped)            # (B, G)
        tokens, fine_mask = self.router(grouped, scores)  # (B, L_red, D), (B, G)

        h = tokens
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        h = h.mean(dim=1)
        h = self.dropout(h)
        logits = self.head(h)

        if return_aux:
            return logits, scores, fine_mask
        return logits


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BIARMambaClassifier(
        embed_dim=64,
        patch_size=16,
        group_size=8,
        budget_r=0.25,
        n_layers=3,
        d_state=16,
        num_classes=2,
        dropout=0.1,
    ).to(device)
    x = torch.randn(1, 1, 131072, device=device)

    with torch.no_grad():
        patches = model.patch_embed(x)
        grouped = model.grouping(patches)
        scores = model.scorer(grouped)
        tokens, _ = model.router(grouped, scores)
        p_full = patches.shape[1]
        l_red = tokens.shape[1]

    stats = profile_model(model, x, n_warmup=5, n_runs=20)
    n_params = sum(p.numel() for p in model.parameters())
    print("BIAR-Mamba Smoke Profile (untrained, input=(1, 1, 131072), r=0.25)")
    print("=" * 68)
    print(f"Device:    {device}")
    print(f"Tokens:    {p_full} -> {l_red} ({100.0 * (1.0 - l_red / p_full):.1f}% reduction)")
    print(f"Params:    {n_params:,}")
    print(f"Latency:   {stats['latency']['mean_ms']:.2f} +/- {stats['latency']['std_ms']:.2f} ms")
    print(f"Peak VRAM: {stats['peak_mb']:.2f} MB")
    print(f"Energy:    {stats['energy']}")


if __name__ == "__main__":
    main()
