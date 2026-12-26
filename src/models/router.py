"""Budgeted straight-through top-k router for BIAR adaptive resolution."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class BudgetRouter(nn.Module):
    """Select top-k groups at fine resolution and merge remaining groups into coarse tokens.

    Preserves strict temporal order per sample and outputs a dense tensor of fixed
    reduced length L_red = k * group_size + (G - k), where k = ceil(budget_r * G).
    """

    def __init__(
        self,
        embed_dim: int = 64,
        group_size: int = 8,
        budget_r: float = 0.25,
    ) -> None:
        super().__init__()
        if not (0.0 < budget_r <= 1.0):
            raise ValueError(f"budget_r must be in (0, 1], got {budget_r}")
        self.embed_dim = embed_dim
        self.group_size = group_size
        self.budget_r = float(budget_r)

        # Coarse merge: concat(mean_pool, max_pool) -> Linear(2D, D) -> LayerNorm(D)
        self.coarse_proj = nn.Linear(2 * embed_dim, embed_dim)
        self.coarse_norm = nn.LayerNorm(embed_dim)

        # 3-part positional encoding: (start_idx / G, span_norm, is_fine_flag)
        self.pos_proj = nn.Linear(3, embed_dim)

    def _coarse_merge(self, grouped_x: torch.Tensor) -> torch.Tensor:
        # grouped_x: (B, G, group_size, D) -> (B, G, D)
        mean_pool = grouped_x.mean(dim=2)
        max_pool = grouped_x.amax(dim=2)
        merged = torch.cat([mean_pool, max_pool], dim=-1)
        return self.coarse_norm(self.coarse_proj(merged))

    def forward(
        self,
        grouped_x: torch.Tensor,
        scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route groups under budget constraint.

        Args:
            grouped_x: (B, G, group_size, D)
            scores:    (B, G) in [0, 1]
        Returns:
            tokens:    (B, L_red, D) temporally ordered mixed-resolution sequence
            fine_mask: (B, G) binary float tensor in {0, 1}
        """
        bsz, n_groups, gsz, dim = grouped_x.shape
        device = grouped_x.device
        dtype = grouped_x.dtype

        k = math.ceil(self.budget_r * n_groups)
        k = max(1, min(k, n_groups))
        n_coarse = n_groups - k

        # Hard top-k mask in forward, straight-through score gradient in backward
        topk_idx = torch.topk(scores, k=k, dim=1, sorted=False).indices
        fine_mask = torch.zeros_like(scores, dtype=dtype)
        fine_mask.scatter_(1, topk_idx, 1.0)
        st_gate = fine_mask + (scores.to(dtype) - scores.detach().to(dtype))  # fwd == fine_mask

        # Compute coarse representation for all groups
        coarse_all = self._coarse_merge(grouped_x)  # (B, G, D)

        # Apply straight-through gate multipliers so scorer receives gradients
        fine_gated = grouped_x * st_gate.unsqueeze(-1).unsqueeze(-1)       # (B, G, gsz, D)
        coarse_gated = coarse_all * (1.0 - st_gate).unsqueeze(-1)            # (B, G, D)

        # Gather fine group indices in strict ascending temporal order: (B, k)
        mask_bool = fine_mask.bool()
        fine_g_idx = torch.where(mask_bool)[1].view(bsz, k)
        fine_gather = fine_g_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, k, gsz, dim)
        fine_toks = torch.gather(fine_gated, dim=1, index=fine_gather)  # (B, k, gsz, D)

        # 3-part positional encoding for fine tokens
        sub_idx = torch.arange(gsz, device=device, dtype=dtype).view(1, 1, gsz)
        fine_start = (fine_g_idx.to(dtype) / float(n_groups)).unsqueeze(-1).expand(bsz, k, gsz)
        fine_span = torch.full((bsz, k, gsz), 1.0 / float(gsz), device=device, dtype=dtype)
        fine_flag = torch.ones((bsz, k, gsz), device=device, dtype=dtype)
        fine_pe = self.pos_proj(torch.stack([fine_start, fine_span, fine_flag], dim=-1))
        fine_toks = (fine_toks + fine_pe).reshape(bsz, k * gsz, dim)

        if n_coarse == 0:
            return fine_toks, fine_mask.float()

        # Gather coarse group indices in strict ascending temporal order: (B, G - k)
        coarse_g_idx = torch.where(~mask_bool)[1].view(bsz, n_coarse)
        coarse_gather = coarse_g_idx.unsqueeze(-1).expand(bsz, n_coarse, dim)
        coarse_toks = torch.gather(coarse_gated, dim=1, index=coarse_gather)  # (B, n_coarse, D)

        # 3-part positional encoding for coarse tokens
        coarse_start = coarse_g_idx.to(dtype) / float(n_groups)
        coarse_span = torch.ones((bsz, n_coarse), device=device, dtype=dtype)
        coarse_flag = torch.zeros((bsz, n_coarse), device=device, dtype=dtype)
        coarse_pe = self.pos_proj(torch.stack([coarse_start, coarse_span, coarse_flag], dim=-1))
        coarse_toks = coarse_toks + coarse_pe

        # Merge fine and coarse tokens while preserving strict temporal order
        all_toks = torch.cat([fine_toks, coarse_toks], dim=1)  # (B, L_red, D)
        fine_keys = (fine_g_idx.unsqueeze(-1) * gsz + sub_idx.long()).reshape(bsz, k * gsz)
        coarse_keys = coarse_g_idx * gsz
        all_keys = torch.cat([fine_keys, coarse_keys], dim=1)  # (B, L_red)

        order = torch.argsort(all_keys, dim=1)
        order_exp = order.unsqueeze(-1).expand(-1, -1, dim)
        tokens = torch.gather(all_toks, dim=1, index=order_exp)

        return tokens, fine_mask.float()
