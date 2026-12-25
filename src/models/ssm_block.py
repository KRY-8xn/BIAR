"""Windows-native pure-PyTorch Mamba-style Selective SSM block.

Uses a two-level chunked parallel associative scan (chunk_size=64 by default)
for exact selective recurrence h_t = a_t * h_{t-1} + u_t without Python loops
over the full sequence length.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _hillis_steele_scan(a: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact parallel prefix scan for h_t = a_t * h_{t-1} + u_t along dim=1.

    Args:
        a: multiplicative decay tensor of shape (..., T, ...)
        u: additive input tensor of same shape
    Returns:
        (cum_a, h) of same shape as input.
    """
    seq_len = a.shape[1]
    offset = 1
    while offset < seq_len:
        a_right = a[:, offset:]
        a_left = a[:, :-offset]
        u_left = u[:, :-offset]
        u_right = u[:, offset:]
        u = torch.cat([u[:, :offset], a_right * u_left + u_right], dim=1)
        a = torch.cat([a[:, :offset], a_right * a_left], dim=1)
        offset <<= 1
    return a, u


def chunked_selective_scan(
    a: torch.Tensor,
    u: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Two-level chunked parallel scan for h_t = a_t * h_{t-1} + u_t along dim=1.

    Args:
        a: (B, L, D, N) multiplicative factors in (0, 1].
        u: (B, L, D, N) additive inputs.
        chunk_size: intra-chunk parallel scan length (power of 2 recommended).
    Returns:
        h: (B, L, D, N) hidden states.
    """
    bsz, seq_len, d_in, d_state = a.shape
    if seq_len <= chunk_size:
        _, h = _hillis_steele_scan(a, u)
        return h

    rem = seq_len % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    if pad > 0:
        a_pad = torch.ones((bsz, pad, d_in, d_state), device=a.device, dtype=a.dtype)
        u_pad = torch.zeros((bsz, pad, d_in, d_state), device=u.device, dtype=u.dtype)
        a = torch.cat([a, a_pad], dim=1)
        u = torch.cat([u, u_pad], dim=1)

    total_len = a.shape[1]
    n_chunks = total_len // chunk_size

    # Level 1: parallel scan inside each chunk
    a_blk = a.view(bsz * n_chunks, chunk_size, d_in, d_state)
    u_blk = u.view(bsz * n_chunks, chunk_size, d_in, d_state)
    cum_a, local_h = _hillis_steele_scan(a_blk, u_blk)

    cum_a = cum_a.view(bsz, n_chunks, chunk_size, d_in, d_state)
    local_h = local_h.view(bsz, n_chunks, chunk_size, d_in, d_state)

    # Level 2: parallel scan over chunk summaries (length = n_chunks)
    chunk_a = cum_a[:, :, -1]     # (B, n_chunks, D, N)
    chunk_u = local_h[:, :, -1]   # (B, n_chunks, D, N)
    _, chunk_h = _hillis_steele_scan(chunk_a, chunk_u)

    # Combine carry-in state from previous chunk into each chunk's local states
    zero_init = torch.zeros((bsz, 1, d_in, d_state), device=a.device, dtype=a.dtype)
    carry_in = torch.cat([zero_init, chunk_h[:, :-1]], dim=1)  # (B, n_chunks, D, N)
    h = local_h + cum_a * carry_in.unsqueeze(2)

    h = h.view(bsz, total_len, d_in, d_state)
    if pad > 0:
        h = h[:, :seq_len]
    return h


def _selective_ssm_fn(
    x_ssm: torch.Tensor,
    dt: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    d_inner = x_ssm.shape[-1]
    d_state = A.shape[-1]
    dt_a = torch.clamp(dt.unsqueeze(-1) * A.view(1, 1, d_inner, d_state), min=-20.0)
    a_bar = torch.exp(dt_a)  # (B, L, d_inner, d_state)
    u_bar = dt.unsqueeze(-1) * B.unsqueeze(2) * x_ssm.unsqueeze(-1)  # (B, L, d_inner, d_state)
    scan_dtype = torch.bfloat16 if x_ssm.is_cuda else x_ssm.dtype
    h = chunked_selective_scan(
        a_bar.to(scan_dtype), u_bar.to(scan_dtype), chunk_size=chunk_size
    )
    y = (h * C.unsqueeze(2).to(scan_dtype)).sum(dim=-1).float()
    return y + x_ssm * D.view(1, 1, -1)


class SSMBlock(nn.Module):
    """Mamba-style Selective State Space block with Pre-LayerNorm and residual."""

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        self.chunk_size = chunk_size
        self.dt_rank = max(math.ceil(d_model / 16), 8)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Causal depthwise 1D convolution
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )

        # Input-dependent projections for dt, B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize dt_proj bias so softplus(dt) starts in a sensible range [0.001, 0.1]
        dt_init = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D-style diagonal A parameter (stored in log space, always negative after -exp)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        residual = x
        seq_len = x.shape[1]
        orig_dtype = x.dtype

        u = self.norm(x)
        xz = self.in_proj(u)
        x_branch, z_branch = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # Causal depthwise Conv1d + SiLU
        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Selective parameters (dt, B, C) computed in float32 for scan stability
        x_ssm = x_conv.float()
        x_dbl = self.x_proj(x_conv).float()
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt.to(orig_dtype)).float())  # (B, L, d_inner)

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state), strictly negative
        D = self.D.float()
        if self.training and torch.is_grad_enabled():
            y = checkpoint(
                _selective_ssm_fn,
                x_ssm,
                dt,
                B,
                C,
                A,
                D,
                self.chunk_size,
                use_reentrant=False,
            )
        else:
            y = _selective_ssm_fn(x_ssm, dt, B, C, A, D, self.chunk_size)
        y = y.to(orig_dtype)

        # Gated output projection + residual
        y = y * F.silu(z_branch)
        out = self.out_proj(y)
        return residual + out
