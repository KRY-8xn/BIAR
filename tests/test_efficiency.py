"""Tests for GPU efficiency profiling harness."""

import pytest
import torch
import torch.nn as nn

from src.evaluation.efficiency import profile_model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for GPU profiling test")
def test_profile_model_dummy_linear() -> None:
    device = torch.device("cuda")
    model = nn.Linear(128, 128).to(device)
    x = torch.randn(32, 128, device=device)

    stats = profile_model(model, x, n_warmup=5, n_runs=20)

    assert "latency" in stats and "peak_mb" in stats and "energy" in stats
    assert stats["latency"]["mean_ms"] > 0.0
    assert stats["latency"]["std_ms"] >= 0.0
    assert stats["peak_mb"] > 0.0
    print(
        f"\nLatency: {stats['latency']['mean_ms']:.4f} +/- {stats['latency']['std_ms']:.4f} ms | "
        f"VRAM: {stats['peak_mb']:.2f} MB | Energy: {stats['energy']}"
    )
