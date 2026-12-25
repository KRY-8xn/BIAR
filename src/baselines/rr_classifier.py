"""Baseline B0: Classical RR-interval Random Forest classifier on LTAFDB."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test

FS = 128
WIN_LEN = 131072
SPLITS_PATH = Path("data/processed/splits.json")
OUT_PATH = Path("experiments/results/b0_rr_metrics.json")

FEATURE_NAMES = [
    "mean_rr",
    "std_rr",
    "cv_rr",
    "rmssd",
    "pnn50",
    "median_rr",
    "iqr_rr",
    "min_rr",
    "max_rr",
    "hr_bpm",
    "n_peaks",
]


def extract_rr_features(sig: np.ndarray, fs: int = FS) -> np.ndarray:
    """Extract 11 RR-interval summary features from a 1D normalized ECG window."""
    min_dist = int(0.25 * fs)
    peaks, _ = find_peaks(sig, distance=min_dist, prominence=1.5)
    if peaks.size < 3:
        peaks_inv, _ = find_peaks(-sig, distance=min_dist, prominence=1.5)
        if peaks_inv.size > peaks.size:
            peaks = peaks_inv

    n_peaks = float(peaks.size)
    if peaks.size < 3:
        return np.array([0.0] * 10 + [n_peaks], dtype=np.float32)

    rr = np.diff(peaks).astype(np.float64) / float(fs)  # seconds
    mean_rr = float(np.mean(rr))
    std_rr = float(np.std(rr))
    cv_rr = float(std_rr / (mean_rr + 1e-6))

    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diff_rr ** 2))) if diff_rr.size > 0 else 0.0
    pnn50 = float(np.mean(np.abs(diff_rr) > 0.05)) if diff_rr.size > 0 else 0.0

    median_rr = float(np.median(rr))
    q75, q25 = np.percentile(rr, [75.0, 25.0])
    iqr_rr = float(q75 - q25)
    min_rr = float(np.min(rr))
    max_rr = float(np.max(rr))
    hr_bpm = float(60.0 / (mean_rr + 1e-6))

    return np.array(
        [mean_rr, std_rr, cv_rr, rmssd, pnn50, median_rr, iqr_rr, min_rr, max_rr, hr_bpm, n_peaks],
        dtype=np.float32,
    )


def extract_split_features(
    loader: DataLoader, split_name: str
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract RR features for all windows in a DataLoader and return (X, y, sec_per_window)."""
    feats: List[np.ndarray] = []
    labels: List[int] = []
    t0 = time.perf_counter()

    for bx, by in tqdm(loader, desc=f"B0 RR features ({split_name})"):
        arr = bx.numpy()  # (B, 1, L)
        lbls = by.numpy()
        for i in range(arr.shape[0]):
            feats.append(extract_rr_features(arr[i, 0], fs=FS))
            labels.append(int(lbls[i]))

    elapsed = time.perf_counter() - t0
    X = np.stack(feats, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    sec_per_win = elapsed / max(len(y), 1)
    return X, y, sec_per_win


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    auroc = float(roc_auc_score(y_true, y_prob))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "macro_f1": round(macro_f1, 6),
        "auroc": round(auroc, 6),
        "sensitivity": round(sensitivity, 6),
        "specificity": round(specificity, 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        win_len=WIN_LEN, batch_size=16, num_workers=0
    )

    X_train, y_train, train_feat_s = extract_split_features(train_loader, "train")
    X_val, y_val, val_feat_s = extract_split_features(val_loader, "val")
    X_test, y_test, test_feat_s = extract_split_features(test_loader, "test")

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    t_fit = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_s = time.perf_counter() - t_fit

    t_val_pred = time.perf_counter()
    val_prob = clf.predict_proba(X_val)[:, 1]
    val_pred = (val_prob >= 0.5).astype(np.int64)
    val_pred_s = (time.perf_counter() - t_val_pred) / max(len(y_val), 1)

    t_test_pred = time.perf_counter()
    test_prob = clf.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(np.int64)
    test_pred_s = (time.perf_counter() - t_test_pred) / max(len(y_test), 1)

    val_metrics = compute_metrics(y_val, val_prob, val_pred)
    test_metrics = compute_metrics(y_test, test_prob, test_pred)

    results = {
        "model": "B0_RR_RandomForest",
        "win_len": WIN_LEN,
        "sampling_rate": FS,
        "features": FEATURE_NAMES,
        "n_estimators": 200,
        "random_state": 42,
        "train_windows": int(len(y_train)),
        "val_windows": int(len(y_val)),
        "test_windows": int(len(y_test)),
        "fit_time_s": round(fit_s, 4),
        "val_inference_ms_per_window": round((val_feat_s + val_pred_s) * 1000.0, 4),
        "test_inference_ms_per_window": round((test_feat_s + test_pred_s) * 1000.0, 4),
        "val": val_metrics,
        "test": test_metrics,
        "feature_importances": {
            name: round(float(imp), 6)
            for name, imp in zip(FEATURE_NAMES, clf.feature_importances_)
        },
        "splits_path": meta.get("splits_path", str(SPLITS_PATH.as_posix())),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nB0 RR-Interval RandomForest Results")
    print("=" * 60)
    print(
        f"Val  | Macro-F1: {val_metrics['macro_f1']:.4f} | AUROC: {val_metrics['auroc']:.4f} | "
        f"Sens: {val_metrics['sensitivity']:.4f} | Spec: {val_metrics['specificity']:.4f} | "
        f"Infer: {results['val_inference_ms_per_window']:.2f} ms/win"
    )
    print(
        f"Test | Macro-F1: {test_metrics['macro_f1']:.4f} | AUROC: {test_metrics['auroc']:.4f} | "
        f"Sens: {test_metrics['sensitivity']:.4f} | Spec: {test_metrics['specificity']:.4f} | "
        f"Infer: {results['test_inference_ms_per_window']:.2f} ms/win"
    )
    print(f"Saved metrics to {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
