import importlib
import os
import sys
from pathlib import Path


def check_env():
    print(f"Python: {sys.version.split()[0]}")

    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"CUDA available: {cuda_avail}")
        if cuda_avail:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"GPU: {gpu_name}")
            print(f"Total VRAM: {vram_gb:.2f} GB")
        else:
            print("GPU: N/A")
            print("Total VRAM: N/A")
    except Exception as e:
        print(f"PyTorch: NOT INSTALLED ({e})")
        print("CUDA available: False")
        print("GPU: N/A")
        print("Total VRAM: N/A")

    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        print(f"NVML Power: {power_mw / 1000.0:.2f} W")
        pynvml.nvmlShutdown()
    except Exception:
        print("NVML Power: N/A")

    packages = ["wfdb", "scipy", "sklearn", "yaml", "tqdm"]
    print("Packages:")
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  {pkg}: {ver}")
        except ImportError:
            print(f"  {pkg}: MISSING")

    data_root = Path("data")
    print("Data folder layout:")
    if not data_root.exists():
        print("  data/ does not exist")
        return

    exts = (".dat", ".hea", ".atr")
    totals = {ext: 0 for ext in exts}
    for root, dirs, files in os.walk(data_root):
        dirs.sort()
        counts = {ext: sum(1 for f in files if f.lower().endswith(ext)) for ext in exts}
        for ext in exts:
            totals[ext] += counts[ext]
        rel = Path(root).as_posix()
        print(
            f"  {rel}/ -> .dat: {counts['.dat']}, .hea: {counts['.hea']}, .atr: {counts['.atr']}"
        )
    print(
        f"Total in data/ -> .dat: {totals['.dat']}, .hea: {totals['.hea']}, .atr: {totals['.atr']}"
    )


if __name__ == "__main__":
    check_env()
