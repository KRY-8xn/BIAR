"""PyTorch Dataset and DataLoader factory for processed BIAR ECG windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


class ECGWindowDataset(Dataset):
    """Loads pre-extracted ECG windows and binary AF labels for a given split."""

    def __init__(
        self,
        split: str,
        win_len: int,
        processed_dir: str | Path = "data/processed",
    ) -> None:
        super().__init__()
        split_dir = Path(processed_dir) / f"windows_{int(win_len)}"
        self.X = torch.load(split_dir / f"{split}_X.pt", weights_only=True)
        self.y = torch.load(split_dir / f"{split}_y.pt", weights_only=True).to(torch.long)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = self.X[idx].to(torch.float32).unsqueeze(0)  # shape: [1, L]
        label = self.y[idx]
        return sig, label


def get_dataloaders(
    win_len: int,
    batch_size: int = 4,
    num_workers: int = 0,
    processed_dir: str | Path = "data/processed",
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """Return (train_loader, val_loader, test_loader, meta_dict)."""
    base_dir = Path(processed_dir)
    meta_path = base_dir / f"windows_{int(win_len)}" / "meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    train_ds = ECGWindowDataset("train", win_len=win_len, processed_dir=base_dir)
    val_ds = ECGWindowDataset("val", win_len=win_len, processed_dir=base_dir)
    test_ds = ECGWindowDataset("test", win_len=win_len, processed_dir=base_dir)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, meta
