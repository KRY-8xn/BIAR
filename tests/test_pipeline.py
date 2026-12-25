"""Leakage and sanity tests for the LTAFDB data pipeline and DataLoader."""

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import ECGWindowDataset
from src.data.pipeline import leakage_test

SPLITS_PATH = Path("data/processed/splits.json")
WIN_LEN = 131072


def test_splits_leakage_free() -> None:
    assert SPLITS_PATH.exists(), f"Missing {SPLITS_PATH}"
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)


def test_splits_non_empty_and_complete() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    for key in ("train", "val", "test"):
        assert key in splits, f"Missing split key: {key}"
        assert len(splits[key]) > 0, f"Split '{key}' is empty"
    total = sum(len(splits[k]) for k in ("train", "val", "test"))
    assert total == 84, f"Expected 84 total records, got {total}"


def test_dataset_batch_load_and_sanity() -> None:
    ds = ECGWindowDataset("val", win_len=WIN_LEN, processed_dir="data/processed")
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    t0 = time.perf_counter()
    x, y = next(iter(loader))
    elapsed = time.perf_counter() - t0

    assert x.shape == (4, 1, WIN_LEN), f"Unexpected shape: {x.shape}"
    assert x.dtype == torch.float32, f"Unexpected dtype: {x.dtype}"
    assert y.dtype == torch.long, f"Unexpected label dtype: {y.dtype}"
    assert torch.isfinite(x).all(), "Batch contains NaN or Inf values"
    assert elapsed < 1.0, f"Batch load took {elapsed:.3f}s (>= 1.0s)"
    print(f"\nBatch load time: {elapsed:.4f}s")
