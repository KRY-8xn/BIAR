"""Evaluate equal-budget baselines B4 (Uniform), B5 (Random), and B6 (Heuristic Energy) at r=0.25."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.baselines.heuristic_scorer import HeuristicEnergyClassifier
from src.baselines.random_reduction import RandomReductionClassifier
from src.baselines.uniform_reduction import UniformReductionClassifier
from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test

SPLITS_PATH = REPO_ROOT / "data/processed/splits.json"
CFG_PATH = REPO_ROOT / "configs/biar_mamba_r025.yaml"
CKPT_PATH = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_best.pt"
OUT_PATH = REPO_ROOT / "experiments/results/b4_b6_r025_131k.json"


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str,
) -> Dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    all_probs = []
    all_preds = []
    all_labels = []

    for x, y in tqdm(loader, desc=desc):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        preds = logits.argmax(dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)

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


def main() -> None:
    # Enforce leakage test FIRST
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    with CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win_len = int(cfg["win_len"])
    batch_size = int(cfg["batch_size"])
    seed = int(cfg["seed"])

    _, _, test_loader, meta = get_dataloaders(
        win_len=win_len, batch_size=batch_size, num_workers=0
    )

    state_dict = torch.load(CKPT_PATH, weights_only=True, map_location=device)

    common_kwargs = dict(
        embed_dim=int(cfg["embed_dim"]),
        patch_size=int(cfg["patch_size"]),
        group_size=int(cfg["group_size"]),
        budget_r=float(cfg["budget_r"]),
        n_layers=int(cfg["n_layers"]),
        d_state=int(cfg["d_state"]),
        num_classes=2,
        dropout=float(cfg["dropout"]),
    )

    models = {
        "b4_uniform": UniformReductionClassifier(**common_kwargs),
        "b5_random": RandomReductionClassifier(**common_kwargs, seed=seed),
        "b6_heuristic_energy": HeuristicEnergyClassifier(**common_kwargs),
    }

    results: Dict = {
        "protocol": "equal_budget_r025_scorer_swap_on_trained_biar_mamba_ckpt",
        "backbone_ckpt": str(CKPT_PATH.relative_to(REPO_ROOT).as_posix()),
        "win_len": win_len,
        "budget_r": float(cfg["budget_r"]),
        "seed": seed,
        "test_windows": int(meta["splits"]["test"]["n_windows"]),
        "baselines": {},
    }

    print("\nEqual-Budget Baselines (r=0.25, L=131072, Test Split)")
    print("=" * 72)
    for name, model in models.items():
        model.load_backbone_from_biar(state_dict)
        model.to(device)
        m = evaluate_model(model, test_loader, device, desc=f"Evaluating {name}")
        results["baselines"][name] = m
        print(
            f"{name:<20} | F1={m['macro_f1']:.4f} | AUC={m['auroc']:.4f} | "
            f"Sens={m['sensitivity']:.4f} | Spec={m['specificity']:.4f}"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {OUT_PATH.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
