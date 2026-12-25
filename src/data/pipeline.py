"""Leakage-free LTAFDB window extraction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import wfdb
import yaml
from tqdm import tqdm


def load_record(record_path: str | Path, lead: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Load a single ECG lead and sample-level rhythm labels from a WFDB record.

    Label encoding:
      - 1: (AFIB
      - 0: any other valid rhythm label starting with '('
      - -1: unlabeled leading/trailing region
    """
    rec_path = str(record_path)
    sig, _fields = wfdb.rdsamp(rec_path, channels=[lead])
    signal = sig[:, 0].astype(np.float32, copy=False)
    sig_len = signal.shape[0]

    ann = wfdb.rdann(rec_path, "atr")
    rhythm_events: List[Tuple[int, str]] = []
    for sample_idx, aux in zip(ann.sample, ann.aux_note):
        note = (aux or "").replace("\x00", "").strip()
        if not note or not note.startswith("("):
            continue
        idx = max(0, min(int(sample_idx), sig_len))
        rhythm_events.append((idx, note))

    labels = np.full(sig_len, -1, dtype=np.int8)
    for i, (start, note) in enumerate(rhythm_events):
        end = rhythm_events[i + 1][0] if i + 1 < len(rhythm_events) else sig_len
        if end <= start:
            continue
        labels[start:end] = 1 if note == "(AFIB" else 0

    return signal, labels


def record_level_split(
    record_ids: List[str],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    splits_path: str | Path = "data/processed/splits.json",
) -> Dict[str, List[str]]:
    """Deterministically split record IDs into train/val/test, or load existing splits.json."""
    path = Path(splits_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    ids = sorted(record_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    shuffled = [ids[int(i)] for i in perm]

    n_total = len(shuffled)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    if n_train + n_val >= n_total:
        n_val = max(1, n_total - n_train - 1)

    splits = {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    return splits


def leakage_test(splits: Dict[str, List[str]]) -> None:
    """Assert that no record ID appears in more than one split."""
    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])

    tv = train & val
    tt = train & test
    vt = val & test
    if tv or tt or vt:
        raise AssertionError(
            f"Record leakage detected! train&val={sorted(tv)}, "
            f"train&test={sorted(tt)}, val&test={sorted(vt)}"
        )


def normalise(window: np.ndarray) -> np.ndarray:
    """Per-window robust normalization: (x - median) / (IQR + 1e-6), clipped to [-10, 10]."""
    x = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    median = float(np.median(x))
    q75, q25 = np.percentile(x, [75.0, 25.0])
    iqr = float(q75 - q25)
    normed = (x - median) / (iqr + 1e-6)
    return np.clip(normed, -10.0, 10.0).astype(np.float32, copy=False)


def extract_windows(
    signal: np.ndarray,
    labels: np.ndarray,
    win_len: int,
    purity: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice non-overlapping windows, filter by rhythm purity, and normalise each window."""
    sig_len = min(signal.shape[0], labels.shape[0])
    n_windows = sig_len // win_len
    if n_windows == 0:
        return (
            np.empty((0, win_len), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    kept_x: List[np.ndarray] = []
    kept_y: List[int] = []

    lbl_view = labels[: n_windows * win_len].reshape(n_windows, win_len)
    af_frac = (lbl_view == 1).mean(axis=1)
    non_af_frac = (lbl_view == 0).mean(axis=1)

    for i in range(n_windows):
        if af_frac[i] >= purity:
            lbl = 1
        elif non_af_frac[i] >= purity:
            lbl = 0
        else:
            continue
        start = i * win_len
        end = start + win_len
        kept_x.append(normalise(signal[start:end]))
        kept_y.append(lbl)

    if not kept_x:
        return (
            np.empty((0, win_len), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return np.stack(kept_x, axis=0), np.asarray(kept_y, dtype=np.int64)


def build_processed_dataset(
    cfg_path: str | Path = "configs/data.yaml",
    win_len: Optional[int] = None,
) -> Dict:
    """Split records, verify zero leakage, extract normalized windows, and save tensors + meta."""
    with Path(cfg_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ltafdb_dir = Path(cfg["ltafdb_dir"])
    processed_dir = Path(cfg["processed_dir"])
    splits_path = Path(cfg["splits_path"])
    purity = float(cfg["purity_threshold"])
    seed = int(cfg["seed"])
    target_len = int(win_len) if win_len is not None else int(cfg["headline_len"])

    record_ids = sorted(p.stem for p in ltafdb_dir.glob("*.hea"))
    splits = record_level_split(
        record_ids,
        seed=seed,
        train_ratio=0.70,
        val_ratio=0.15,
        splits_path=splits_path,
    )
    leakage_test(splits)

    out_dir = processed_dir / f"windows_{target_len}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: Dict = {
        "win_len": target_len,
        "sampling_rate": int(cfg["sampling_rate"]),
        "purity_threshold": purity,
        "seed": seed,
        "splits_path": splits_path.as_posix(),
        "record_counts": {k: len(v) for k, v in splits.items()},
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        rec_list = splits[split_name]
        x_chunks: List[np.ndarray] = []
        y_chunks: List[np.ndarray] = []

        for rec_id in tqdm(rec_list, desc=f"Extracting {split_name} (L={target_len})"):
            signal, labels = load_record(ltafdb_dir / rec_id, lead=0)
            wx, wy = extract_windows(signal, labels, win_len=target_len, purity=purity)
            if wx.shape[0] > 0:
                x_chunks.append(wx.astype(np.float16))
                y_chunks.append(wy)

        if x_chunks:
            X = torch.from_numpy(np.concatenate(x_chunks, axis=0)).to(torch.float16)
            y = torch.from_numpy(np.concatenate(y_chunks, axis=0)).to(torch.int64)
        else:
            X = torch.empty((0, target_len), dtype=torch.float16)
            y = torch.empty((0,), dtype=torch.int64)

        torch.save(X, out_dir / f"{split_name}_X.pt")
        torch.save(y, out_dir / f"{split_name}_y.pt")

        n_total = int(y.shape[0])
        n_af = int((y == 1).sum().item())
        n_non_af = int((y == 0).sum().item())
        af_ratio = (n_af / n_total) if n_total > 0 else 0.0

        meta["splits"][split_name] = {
            "n_records": len(rec_list),
            "n_windows": n_total,
            "n_af": n_af,
            "n_non_af": n_non_af,
            "af_ratio": round(af_ratio, 6),
        }

    # Class weights computed strictly on the training split
    tr = meta["splits"]["train"]
    n_tr = tr["n_windows"]
    w0 = n_tr / (2.0 * tr["n_non_af"]) if tr["n_non_af"] > 0 else 1.0
    w1 = n_tr / (2.0 * tr["n_af"]) if tr["n_af"] > 0 else 1.0
    meta["class_weights"] = [round(w0, 6), round(w1, 6)]

    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved processed dataset to {out_dir.as_posix()}")
    for split_name in ("train", "val", "test"):
        st = meta["splits"][split_name]
        print(
            f"  {split_name:<5}: {st['n_records']:>2} records | "
            f"{st['n_windows']:>5} windows | AF={st['n_af']} ({st['af_ratio'] * 100:.1f}%) | "
            f"Non-AF={st['n_non_af']}"
        )
    print(f"  class_weights (train): {meta['class_weights']}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free LTAFDB window dataset.")
    parser.add_argument("--cfg", default="configs/data.yaml", help="Path to data config YAML.")
    parser.add_argument(
        "--win-len", type=int, default=None, help="Window length (defaults to headline_len)."
    )
    args = parser.parse_args()
    build_processed_dataset(cfg_path=args.cfg, win_len=args.win_len)


if __name__ == "__main__":
    main()
