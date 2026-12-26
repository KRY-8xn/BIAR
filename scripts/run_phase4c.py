"""Phase 4C: BIAR-Transformer (r=0.25) and BIAR-Mamba budget sweep (r in {0.10, 0.25, 0.50, 1.0})."""

from __future__ import annotations

import json
import math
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
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test
from src.models.biar_mamba import BIARMambaClassifier
from src.models.biar_transformer import BIARTransformerClassifier

SPLITS_PATH = REPO_ROOT / "data/processed/splits.json"
R025_JSON_PATH = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_test.json"
OUT_PATH = REPO_ROOT / "experiments/results/phase4c_biar_transformer_and_sweep.json"

WIN_LEN = 131072
PATCH_SIZE = 16
GROUP_SIZE = 8
N_GROUPS = (WIN_LEN // PATCH_SIZE) // GROUP_SIZE  # 1024
EMBED_DIM = 64
N_LAYERS = 3
D_STATE = 16
DROPOUT = 0.1
BATCH_SIZE = 4
EPOCHS = 5
LR = 0.002
WEIGHT_DECAY = 0.01
LAMBDA_BUDGET = 0.1
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_tokens(budget_r: float) -> int:
    k = max(1, min(math.ceil(budget_r * N_GROUPS), N_GROUPS))
    return k * GROUP_SIZE + (N_GROUPS - k)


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
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    probs_all, preds_all, labels_all = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x, return_aux=False)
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


def train_biar(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    budget_r: float,
    tag: str,
) -> Dict:
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_f1 = -1.0
    best_ep = 0
    best_val = None
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, scores, _ = model(x, return_aux=True)
                ce = criterion(logits, y)
                loss = ce + LAMBDA_BUDGET * (scores.mean() - budget_r) ** 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item()) * y.shape[0]
            n += y.shape[0]
        scheduler.step()
        val_m = evaluate(model, val_loader, device)
        ep_s = time.perf_counter() - t_ep
        star = ""
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_ep = ep
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *"
        print(
            f"  [{tag}] Ep {ep}/{EPOCHS} | tr_loss={tr_loss/max(n,1):.4f} | "
            f"val F1={val_m['macro_f1']:.4f} | AUC={val_m['auroc']:.4f} | {ep_s:.1f}s{star}",
            flush=True,
        )

    train_s = time.perf_counter() - t_start
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate(model, test_loader, device)
    print(
        f"  [{tag}] TEST | F1={test_m['macro_f1']:.4f} | AUC={test_m['auroc']:.4f} | "
        f"Sens={test_m['sensitivity']:.4f} | Spec={test_m['specificity']:.4f} | "
        f"train={train_s:.1f}s | peak_VRAM={peak_mb:.1f}MB",
        flush=True,
    )
    return {
        "n_params": int(n_params),
        "budget_r": float(budget_r),
        "tokens": int(compute_tokens(budget_r)),
        "epochs": EPOCHS,
        "best_epoch": int(best_ep),
        "train_time_s": round(train_s, 2),
        "avg_epoch_time_s": round(train_s / EPOCHS, 2),
        "peak_train_vram_mb": round(peak_mb, 2),
        "best_val": best_val,
        "test": test_m,
    }


def save_json(results: Dict) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        win_len=WIN_LEN, batch_size=BATCH_SIZE, num_workers=0
    )
    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)

    results: Dict = {
        "win_len": WIN_LEN,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "lambda_budget": LAMBDA_BUDGET,
        "splits_path": str(SPLITS_PATH.relative_to(REPO_ROOT).as_posix()),
        "test_windows": int(meta["splits"]["test"]["n_windows"]),
        "biar_transformer_r025": None,
        "biar_mamba_sweep": {},
    }

    # Reuse existing r=0.25 BIAR-Mamba result
    with R025_JSON_PATH.open("r", encoding="utf-8") as f:
        r025 = json.load(f)
    results["biar_mamba_sweep"]["r_0.25"] = {
        "source": str(R025_JSON_PATH.relative_to(REPO_ROOT).as_posix()),
        "n_params": int(r025["n_params"]),
        "budget_r": 0.25,
        "tokens": int(compute_tokens(0.25)),
        "epochs": int(r025["config"]["epochs"]),
        "best_epoch": int(r025["best_epoch"]),
        "train_time_s": float(r025["total_train_time_s"]),
        "avg_epoch_time_s": float(r025["avg_epoch_time_s"]),
        "peak_train_vram_mb": None,
        "best_val": r025["best_val"],
        "test": r025["test"],
    }
    save_json(results)

    # 1. BIAR-Transformer (r=0.25)
    print("\n=== BIAR-Transformer (r=0.25, 2816 tok, 5 epochs) ===", flush=True)
    set_seed(SEED)
    bt = BIARTransformerClassifier(
        embed_dim=EMBED_DIM,
        patch_size=PATCH_SIZE,
        group_size=GROUP_SIZE,
        budget_r=0.25,
        n_layers=N_LAYERS,
        nhead=4,
        dim_feedforward=256,
        num_classes=2,
        dropout=DROPOUT,
    )
    results["biar_transformer_r025"] = train_biar(
        bt, train_loader, val_loader, test_loader, class_weights, device,
        budget_r=0.25, tag="BIAR-Transformer r=0.25",
    )
    save_json(results)
    del bt

    # 2. BIAR-Mamba budget sweep: r in {0.10, 0.50, 1.00}
    for r_val in (0.10, 0.50, 1.00):
        key = f"r_{r_val:.2f}"
        toks = compute_tokens(r_val)
        print(f"\n=== BIAR-Mamba Sweep (r={r_val:.2f}, {toks} tok, 5 epochs) ===", flush=True)
        set_seed(SEED)
        bm = BIARMambaClassifier(
            embed_dim=EMBED_DIM,
            patch_size=PATCH_SIZE,
            group_size=GROUP_SIZE,
            budget_r=r_val,
            n_layers=N_LAYERS,
            d_state=D_STATE,
            num_classes=2,
            dropout=DROPOUT,
        )
        results["biar_mamba_sweep"][key] = train_biar(
            bm, train_loader, val_loader, test_loader, class_weights, device,
            budget_r=r_val, tag=f"BIAR-Mamba r={r_val:.2f}",
        )
        save_json(results)
        del bm

    print(f"\nALL DONE! Saved: {OUT_PATH.relative_to(REPO_ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
