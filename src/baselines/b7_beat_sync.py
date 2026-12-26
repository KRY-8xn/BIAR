"""Baseline B7: Beat-synchronous / R-peak-aligned group selection at equal budget r=0.25."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import find_peaks

from src.models.biar_mamba import BIARMambaClassifier


class BeatSyncReductionClassifier(nn.Module):
    """Reuses BIAR-Mamba backbone and BudgetRouter, replacing scorer with R-peak alignment.

    Each 1-second group (patch_size * group_size raw samples) is scored by the presence
    and amplitude of detected R-peaks (scipy.signal.find_peaks on |x|). No learned scorer
    weights are used.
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
        fs: int = 128,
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
        self.min_dist = int(0.25 * fs)

    def load_backbone_from_biar(self, state_dict: dict) -> None:
        """Load trained BIAR-Mamba weights into the shared backbone and router."""
        self.core.load_state_dict(state_dict, strict=True)

    def _beat_sync_scores(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L) -> (B, G) in [0, 1]
        bsz, _, sig_len = x.shape
        n_groups = sig_len // self.group_raw_len
        x_np = x[:, 0, : n_groups * self.group_raw_len].detach().float().cpu().numpy()

        scores_np = np.zeros((bsz, n_groups), dtype=np.float32)
        for b in range(bsz):
            sig = np.abs(x_np[b])
            peaks, props = find_peaks(sig, distance=self.min_dist, prominence=1.5)
            if peaks.size == 0:
                # Fallback: use per-group max absolute amplitude
                scores_np[b] = sig.reshape(n_groups, self.group_raw_len).max(axis=1)
            else:
                g_idx = np.clip(peaks // self.group_raw_len, 0, n_groups - 1)
                proms = props.get("prominences", sig[peaks])
                for gi, pval in zip(g_idx, proms):
                    scores_np[b, gi] += float(pval)
            s_min = scores_np[b].min()
            s_max = scores_np[b].max()
            scores_np[b] = (scores_np[b] - s_min) / (s_max - s_min + 1e-6)

        return torch.from_numpy(scores_np).to(device=x.device, dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        patches = self.core.patch_embed(x)
        grouped = self.core.grouping(patches)
        scores = self._beat_sync_scores(x)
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
