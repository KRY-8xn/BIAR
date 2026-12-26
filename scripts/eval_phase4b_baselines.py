"""Phase 4B evaluation: B7 (beat-sync r=0.25), B1 (1D CNN), and B2 (Full Transformer 131K)."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.baselines.b1_cnn import CNN1DBaseline
from src.baselines.b2_transformer import FullTransformerBaseline
from src.baselines.b7_beat_sync import BeatSyncReductionClassifier
from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test

SPLITS_PATH = REPO_ROOT / "data/processed/splits.json"
CFG_PATH = REPO_ROOT / "configs/biar_mamba_r025.yaml"
BIAR_CKPT_PATH = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_best.pt"
OUT_PATH = REPO_ROOT / "experiments/results/phase4b_baselines_131k.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    auroc = float(roc_auc_score(y_true, y_prob))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "macro_f1": round(macro_f1, 6),
        "auroc": round(auroc, 6),
        "sensitivity": round(sens, 6),
        "specificity": round(spec, 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, desc: str) -> Dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    probs_all, preds_all, labels_all = [], [], []
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        preds = logits.argmax(dim=-1)
        probs_all.append(probs.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
        labels_all.append(y.numpy())
    return compute_metrics(
        np.concatenate(labels_all),
        np.concatenate(probs_all),
        np.concatenate(preds_all),
    )


def train_and_eval(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    name: str,
) -> Dict:
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"

    best_f1 = -1.0
    best_ep = 0
    best_state = None
    best_val = None
    t0 = time.perf_counter()

    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item()) * y.shape[0]
            n += y.shape[0]
        scheduler.step()
        val_m = evaluate(model, val_loader, device, desc=f"{name} val ep{ep}")
        print(
            f"  [{name}] Ep {ep}/{epochs} | tr_loss={tr_loss/max(n,1):.4f} | "
            f"val F1={val_m['macro_f1']:.4f} | AUC={val_m['auroc']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_ep = ep
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate(model, test_loader, device, desc=f"{name} test")
    return {
        "n_params": int(n_params),
        "epochs": int(epochs),
        "best_epoch": int(best_ep),
        "train_time_s": round(train_s, 2),
        "peak_train_vram_mb": round(peak_mb, 2),
        "best_val": best_val,
        "test": test_m,
    }


def probe_transformer_oom(model: nn.Module, win_len: int, device: torch.device) -> Dict:
    """Safely probe full-resolution Transformer fwd+bwd VRAM/OOM at B=4 and B=1."""
    if device.type != "cuda":
        return {"status": "cpu_only"}
    model = model.to(device)
    model.train()
    probe: Dict = {"n_params": int(sum(p.numel() for p in model.parameters()))}
    for bsz in (4, 1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            x = torch.randn(bsz, 1, win_len, device=device)
            y = torch.randint(0, 2, (bsz,), device=device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            torch.cuda.synchronize(device)
            step_s = time.perf_counter() - t0
            peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            probe[f"batch_{bsz}"] = {
                "oom": False,
                "peak_vram_mb": round(peak_mb, 2),
                "fwd_bwd_s": round(step_s, 4),
            }
            del x, y, logits, loss
            model.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError as exc:
            probe[f"batch_{bsz}"] = {"oom": True, "error": str(exc).splitlines()[0]}
            torch.cuda.empty_cache()
    return probe


def main() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    with CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    win_len = int(cfg["win_len"])
    batch_size = int(cfg["batch_size"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        win_len=win_len, batch_size=batch_size, num_workers=0
    )
    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)

    results: Dict = {
        "win_len": win_len,
        "seed": seed,
        "splits_path": str(SPLITS_PATH.relative_to(REPO_ROOT).as_posix()),
        "test_windows": int(meta["splits"]["test"]["n_windows"]),
        "baselines": {},
    }

    # 1. B7 Beat-Synchronous / R-peak-aligned selection (r=0.25 scorer swap on BIAR-Mamba ckpt)
    print("\n=== B7: Beat-Synchronous Reduction (r=0.25) ===", flush=True)
    b7 = BeatSyncReductionClassifier(
        embed_dim=int(cfg["embed_dim"]),
        patch_size=int(cfg["patch_size"]),
        group_size=int(cfg["group_size"]),
        budget_r=float(cfg["budget_r"]),
        n_layers=int(cfg["n_layers"]),
        d_state=int(cfg["d_state"]),
        num_classes=2,
        dropout=float(cfg["dropout"]),
        fs=128,
    )
    b7.load_backbone_from_biar(torch.load(BIAR_CKPT_PATH, weights_only=True, map_location=device))
    b7.to(device)
    b7_test = evaluate(b7, test_loader, device, desc="Evaluating B7 beat-sync")
    results["baselines"]["b7_beat_sync"] = {
        "protocol": "equal_budget_r025_scorer_swap_on_trained_biar_mamba_ckpt",
        "budget_r": float(cfg["budget_r"]),
        "test": b7_test,
    }
    print(
        f"  [B7] test | F1={b7_test['macro_f1']:.4f} | AUC={b7_test['auroc']:.4f} | "
        f"Sens={b7_test['sensitivity']:.4f} | Spec={b7_test['specificity']:.4f}",
        flush=True,
    )
    del b7
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # 2. B1 Compact 1D CNN (trained 5 epochs from scratch on exact same splits)
    print("\n=== B1: 1D CNN Baseline (5 epochs) ===", flush=True)
    set_seed(seed)
    b1 = CNN1DBaseline(in_chans=1, base_dim=32, num_classes=2, dropout=0.1)
    b1_res = train_and_eval(
        b1, train_loader, val_loader, test_loader, class_weights, device,
        epochs=5, lr=0.002, name="B1_CNN",
    )
    results["baselines"]["b1_cnn"] = b1_res
    print(
        f"  [B1] test | F1={b1_res['test']['macro_f1']:.4f} | AUC={b1_res['test']['auroc']:.4f} | "
        f"Sens={b1_res['test']['sensitivity']:.4f} | Spec={b1_res['test']['specificity']:.4f} | "
        f"train={b1_res['train_time_s']}s | VRAM={b1_res['peak_train_vram_mb']}MB",
        flush=True,
    )
    del b1
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # 3. B2 Full-Resolution Transformer (8,192 tokens) — OOM probe + train if feasible
    print("\n=== B2: Full Transformer Baseline (L=131072, 8192 tok) ===", flush=True)
    set_seed(seed)
    b2 = FullTransformerBaseline(
        embed_dim=64, patch_size=16, n_layers=3, nhead=4, dim_feedforward=256, max_len=8192
    )
    probe = probe_transformer_oom(b2, win_len=win_len, device=device)
    print(f"  [B2 OOM probe] {probe}", flush=True)
    b2_entry: Dict = {"probe": probe}

    b4_ok = probe.get("batch_4", {}).get("oom") is False
    if b4_ok:
        try:
            b2_res = train_and_eval(
                b2, train_loader, val_loader, test_loader, class_weights, device,
                epochs=5, lr=0.002, name="B2_Transformer",
            )
            b2_entry.update(b2_res)
            b2_entry["status"] = "trained"
            print(
                f"  [B2] test | F1={b2_res['test']['macro_f1']:.4f} | AUC={b2_res['test']['auroc']:.4f} | "
                f"Sens={b2_res['test']['sensitivity']:.4f} | Spec={b2_res['test']['specificity']:.4f}",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            b2_entry["status"] = "OOM_during_training"
            b2_entry["error"] = str(exc).splitlines()[0]
            torch.cuda.empty_cache()
    else:
        b2_entry["status"] = "OOM_at_batch_4"
        b2_entry["note"] = "Full-resolution 8192-token Transformer exceeded 8GB VRAM at B=4"

    results["baselines"]["b2_transformer"] = b2_entry

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH.relative_to(REPO_ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
