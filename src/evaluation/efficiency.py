"""GPU latency, peak VRAM, and NVML energy profiling utilities."""

from __future__ import annotations

import statistics
import threading
import time
from typing import Any, Dict, List

import torch


def _sync_if_cuda(x: torch.Tensor) -> None:
    if x.is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize(x.device)


def measure_latency(
    model: torch.nn.Module,
    x: torch.Tensor,
    n_warmup: int = 5,
    n_runs: int = 20,
) -> Dict[str, float]:
    """Measure forward-pass latency (ms) with warm-up and CUDA synchronization."""
    model.eval()
    times_ms: List[float] = []

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
        _sync_if_cuda(x)

        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            _sync_if_cuda(x)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    mean_ms = statistics.fmean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    return {"mean_ms": float(mean_ms), "std_ms": float(std_ms)}


def measure_vram(model: torch.nn.Module, x: torch.Tensor) -> float:
    """Measure peak CUDA memory allocated (MB) during a single forward pass."""
    model.eval()
    if not (x.is_cuda and torch.cuda.is_available()):
        return 0.0

    device = x.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize(device)

    peak_bytes = torch.cuda.max_memory_allocated(device)
    return float(peak_bytes / (1024.0 ** 2))


def measure_energy(
    model: torch.nn.Module,
    x: torch.Tensor,
    min_duration_s: float = 1.0,
    sample_interval_s: float = 0.05,
) -> Dict[str, Any]:
    """Sample GPU power via NVML while running forward passes to estimate mJ/inference."""
    try:
        import pynvml

        pynvml.nvmlInit()
        device_idx = x.device.index if x.is_cuda and x.device.index is not None else 0
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        # Probe once to verify power reading is supported
        _ = pynvml.nvmlDeviceGetPowerUsage(handle)
    except Exception:
        return {"mj_per_inference": None, "note": "NVML unavailable"}

    model.eval()
    power_samples_w: List[float] = []
    stop_event = threading.Event()

    def _sampler() -> None:
        while not stop_event.is_set():
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                power_samples_w.append(mw / 1000.0)
            except Exception:
                pass
            time.sleep(sample_interval_s)

    try:
        with torch.no_grad():
            for _ in range(3):
                _ = model(x)
            _sync_if_cuda(x)

        sampler_thread = threading.Thread(target=_sampler, daemon=True)
        sampler_thread.start()

        n_iters = 0
        t_start = time.perf_counter()
        with torch.no_grad():
            while True:
                _ = model(x)
                _sync_if_cuda(x)
                n_iters += 1
                if (time.perf_counter() - t_start) >= min_duration_s:
                    break
        elapsed_s = time.perf_counter() - t_start
        stop_event.set()
        sampler_thread.join(timeout=1.0)

        if not power_samples_w or n_iters == 0:
            return {"mj_per_inference": None, "note": "NVML unavailable"}

        avg_watts = statistics.fmean(power_samples_w)
        total_j = avg_watts * elapsed_s
        mj_per_inf = (total_j * 1000.0) / n_iters
        return {
            "mj_per_inference": float(mj_per_inf),
            "avg_watts": float(avg_watts),
            "n_iters": int(n_iters),
        }
    except Exception:
        stop_event.set()
        return {"mj_per_inference": None, "note": "NVML unavailable"}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def profile_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    n_warmup: int = 5,
    n_runs: int = 20,
) -> Dict[str, Any]:
    """Run latency, peak VRAM, and energy profiling and return combined results."""
    latency = measure_latency(model, x, n_warmup=n_warmup, n_runs=n_runs)
    peak_mb = measure_vram(model, x)
    energy = measure_energy(model, x)
    return {
        "latency": latency,
        "peak_mb": peak_mb,
        "energy": energy,
    }
