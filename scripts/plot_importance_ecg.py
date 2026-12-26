"""Generate a 2-panel ECG waveform + BIAR importance overlay plot for Review 2 slides."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path when invoked as `python scripts/plot_importance_ecg.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test
from src.models.biar_mamba import BIARMambaClassifier

SPLITS_PATH = REPO_ROOT / "data/processed/splits.json"
CFG_PATH = REPO_ROOT / "configs/biar_mamba_r025.yaml"
CKPT_PATH = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_best.pt"
OUT_PLOT_PATH = REPO_ROOT / "experiments/results/ecg_importance_example.png"
FS = 128


@torch.no_grad()
def main() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    with CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    win_len = int(cfg["win_len"])
    patch_size = int(cfg["patch_size"])
    group_size = int(cfg["group_size"])
    budget_r = float(cfg["budget_r"])
    group_raw_len = patch_size * group_size  # 128 samples = 1.0 s at 128 Hz

    model = BIARMambaClassifier(
        embed_dim=int(cfg["embed_dim"]),
        patch_size=patch_size,
        group_size=group_size,
        budget_r=budget_r,
        n_layers=int(cfg["n_layers"]),
        d_state=int(cfg["d_state"]),
        num_classes=2,
        dropout=float(cfg["dropout"]),
    ).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True, map_location=device))
    model.eval()

    _, _, test_loader, _ = get_dataloaders(win_len=win_len, batch_size=1, num_workers=0)

    chosen = None
    for idx, (x, y) in enumerate(test_loader):
        true_lbl = int(y.item())
        if true_lbl != 1:
            continue
        x_dev = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, scores, fine_mask = model(x_dev, return_aux=True)
        probs = torch.softmax(logits.float(), dim=-1)[0]
        pred_lbl = int(probs.argmax().item())
        af_prob = float(probs[1].item())
        if pred_lbl == 1 and af_prob >= 0.90:
            chosen = (
                idx,
                true_lbl,
                pred_lbl,
                af_prob,
                x[0, 0].numpy(),
                scores[0].float().cpu().numpy(),
                fine_mask[0].float().cpu().numpy(),
            )
            break

    if chosen is None:
        raise RuntimeError("No correctly classified AF test window found.")

    idx, true_lbl, pred_lbl, af_prob, sig, scores_np, mask_np = chosen
    n_groups = len(scores_np)  # 1024
    pct_fine = 100.0 * float(mask_np.mean())

    # Pick a 60-second slice (60 groups) with a clear mix (~25-35% fine groups)
    zoom_secs = 60
    best_start_g = 0
    best_dist = 1e9
    for g0 in range(0, n_groups - zoom_secs + 1, 10):
        frac = float(mask_np[g0 : g0 + zoom_secs].mean())
        dist = abs(frac - 0.30)
        if dist < best_dist:
            best_dist = dist
            best_start_g = g0

    s0 = best_start_g * group_raw_len
    s1 = (best_start_g + zoom_secs) * group_raw_len
    t_zoom = np.arange(s0, s1) / float(FS)
    sig_zoom = sig[s0:s1]

    # Top-25% threshold value
    fine_scores = scores_np[mask_np > 0.5]
    thresh = float(fine_scores.min()) if fine_scores.size > 0 else float(np.quantile(scores_np, 1.0 - budget_r))

    # Plot 2-panel figure
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.2), dpi=200, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # Top panel: 60-second zoomed ECG with shaded fine groups
    ax1.plot(t_zoom, sig_zoom, color="#1f2937", linewidth=0.9, label="Normalized ECG (128 Hz)")
    first_shade = True
    for g in range(best_start_g, best_start_g + zoom_secs):
        if mask_np[g] > 0.5:
            ax1.axvspan(
                g,
                g + 1,
                color="#ef4444",
                alpha=0.24,
                label="BIAR Fine Group (kept at full resolution)" if first_shade else None,
            )
            first_shade = False

    ax1.set_xlim(best_start_g, best_start_g + zoom_secs)
    ax1.set_xlabel("Time (seconds)", fontsize=10.5)
    ax1.set_ylabel("Normalized Amplitude", fontsize=10.5)
    ax1.set_title(
        f"BIAR-Mamba (r={budget_r:.2f}) Adaptive Resolution on Test AF Window #{idx} "
        f"| True: AF | Pred: AF (P(AF) = {af_prob:.4f}) | Kept Fine: {pct_fine:.1f}%",
        fontsize=11.5,
        pad=10,
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9.5, frameon=True)

    # Bottom panel: Full 17-minute (1,024-group) importance score curve
    t_groups = np.arange(n_groups)  # 1 group = 1 second
    ax2.plot(t_groups, scores_np, color="#2563eb", linewidth=0.95, label="Learned Importance Score")
    ax2.axhline(
        thresh,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Top-{int(round(budget_r * 100))}% Threshold ({thresh:.3f})",
    )
    ax2.axvspan(
        best_start_g,
        best_start_g + zoom_secs,
        color="#f59e0b",
        alpha=0.18,
        label=f"Zoomed 60s Window ({best_start_g}s-{best_start_g + zoom_secs}s)",
    )
    ax2.set_xlim(0, n_groups)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Time across Full 17.07-min Window (seconds / 1s group index)", fontsize=10.5)
    ax2.set_ylabel("Importance Score [0, 1]", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=9.2, frameon=True, ncol=3)

    fig.tight_layout()
    OUT_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT_PATH, dpi=200)
    plt.close(fig)

    print(
        f"Sample #{idx} | True: AF ({true_lbl}) | Pred: AF ({pred_lbl}) | "
        f"P(AF)={af_prob:.4f} | Kept fine: {pct_fine:.2f}% | Threshold: {thresh:.4f}"
    )
    print(f"Saved plot to {OUT_PLOT_PATH.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
