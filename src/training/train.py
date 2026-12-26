"""Config-driven training loop for BIAR baselines and models."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.baselines.mamba_baseline import FullMambaClassifier
from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test
from src.models.biar_mamba import BIARMambaClassifier

RESULTS_DIR = Path("experiments/results")
SPLITS_PATH = Path("data/processed/splits.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    model_type = cfg["model_type"]
    if model_type == "mamba_baseline":
        return FullMambaClassifier(
            embed_dim=int(cfg["embed_dim"]),
            patch_size=int(cfg["patch_size"]),
            n_layers=int(cfg["n_layers"]),
            d_state=int(cfg["d_state"]),
            num_classes=2,
            dropout=float(cfg["dropout"]),
        )
    if model_type == "biar_mamba":
        return BIARMambaClassifier(
            embed_dim=int(cfg["embed_dim"]),
            patch_size=int(cfg["patch_size"]),
            group_size=int(cfg.get("group_size", 8)),
            budget_r=float(cfg.get("budget_r", 0.25)),
            n_layers=int(cfg["n_layers"]),
            d_state=int(cfg["d_state"]),
            num_classes=2,
            dropout=float(cfg["dropout"]),
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = 0.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "macro_f1": macro_f1,
        "auroc": auroc,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_probs = []
    all_preds = []
    all_labels = []

    use_amp = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        bsz = y.shape[0]
        total_loss += float(loss.item()) * bsz
        n_samples += bsz

        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        preds = logits.argmax(dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    metrics = compute_classification_metrics(y_true, y_prob, y_pred)
    metrics["loss"] = total_loss / max(n_samples, 1)
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_biar: bool = False,
    budget_r: float = 0.25,
    lambda_budget: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_samples = 0
    use_amp = device.type == "cuda"

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_biar:
                logits, scores, _fine_mask = model(x, return_aux=True)
                ce_loss = criterion(logits, y)
                budget_loss = (scores.mean() - budget_r) ** 2
                loss = ce_loss + lambda_budget * budget_loss
            else:
                logits = model(x)
                loss = criterion(logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bsz = y.shape[0]
        total_loss += float(loss.item()) * bsz
        n_samples += bsz

    return total_loss / max(n_samples, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BIAR baseline or adaptive model.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seed"]))

    # Enforce leakage test before loading data or training
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    run_name = str(cfg["run_name"])
    win_len = int(cfg["win_len"])
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        win_len=win_len, batch_size=batch_size, num_workers=0
    )

    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"{run_name}_log.csv"
    ckpt_path = RESULTS_DIR / f"{run_name}_best.pt"
    test_json_path = RESULTS_DIR / f"{run_name}_test.json"

    print(
        f"Run: {run_name} | Model: {cfg['model_type']} ({n_params:,} params) | "
        f"Device: {device} | L={win_len} | B={batch_size} | Epochs={epochs}"
    )

    is_biar = cfg["model_type"] == "biar_mamba"
    budget_r = float(cfg.get("budget_r", 0.25))
    lambda_budget = float(cfg.get("lambda_budget", 0.0))

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    t_train_start = time.perf_counter()

    with log_path.open("w", newline="", encoding="utf-8") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(
            [
                "epoch",
                "lr",
                "train_loss",
                "val_loss",
                "val_macro_f1",
                "val_auroc",
                "val_sensitivity",
                "val_specificity",
                "epoch_s",
            ]
        )

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            cur_lr = float(optimizer.param_groups[0]["lr"])
            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                is_biar=is_biar,
                budget_r=budget_r,
                lambda_budget=lambda_budget,
            )
            val_m = evaluate(model, val_loader, criterion, device)
            scheduler.step()
            ep_s = time.perf_counter() - t_ep

            is_best = val_m["macro_f1"] > best_val_f1
            if is_best:
                best_val_f1 = val_m["macro_f1"]
                best_epoch = epoch
                best_val_metrics = {k: round(float(v), 6) for k, v in val_m.items()}
                torch.save(model.state_dict(), ckpt_path)

            writer.writerow(
                [
                    epoch,
                    f"{cur_lr:.6g}",
                    f"{train_loss:.6f}",
                    f"{val_m['loss']:.6f}",
                    f"{val_m['macro_f1']:.6f}",
                    f"{val_m['auroc']:.6f}",
                    f"{val_m['sensitivity']:.6f}",
                    f"{val_m['specificity']:.6f}",
                    f"{ep_s:.2f}",
                ]
            )
            csv_f.flush()

            star = " *" if is_best else ""
            print(
                f"Ep {epoch:>2}/{epochs} | tr_loss={train_loss:.4f} | "
                f"val_loss={val_m['loss']:.4f} | F1={val_m['macro_f1']:.4f} | "
                f"AUC={val_m['auroc']:.4f} | Sens={val_m['sensitivity']:.4f} | "
                f"Spec={val_m['specificity']:.4f} | {ep_s:.1f}s{star}",
                flush=True,
            )

    total_train_s = time.perf_counter() - t_train_start

    # Load best checkpoint and evaluate on test set
    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    test_m = evaluate(model, test_loader, criterion, device)
    test_m_rounded = {k: round(float(v), 6) for k, v in test_m.items()}

    summary = {
        "run_name": run_name,
        "config": cfg,
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "total_train_time_s": round(total_train_s, 2),
        "avg_epoch_time_s": round(total_train_s / max(epochs, 1), 2),
        "best_val": best_val_metrics,
        "test": test_m_rounded,
    }
    with test_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDONE ({total_train_s:.1f}s, avg {total_train_s / max(epochs, 1):.1f}s/ep) | "
        f"Best Ep {best_epoch} Val F1={best_val_metrics['macro_f1']:.4f} AUC={best_val_metrics['auroc']:.4f}"
    )
    print(
        f"TEST | F1={test_m_rounded['macro_f1']:.4f} | AUC={test_m_rounded['auroc']:.4f} | "
        f"Sens={test_m_rounded['sensitivity']:.4f} | Spec={test_m_rounded['specificity']:.4f}"
    )
    print(f"Saved: {test_json_path.as_posix()}")


if __name__ == "__main__":
    main()
