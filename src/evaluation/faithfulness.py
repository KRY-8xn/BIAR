"""Faithfulness Deletion Test for BIAR-Mamba importance scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.data.pipeline import leakage_test
from src.models.biar_mamba import BIARMambaClassifier

SPLITS_PATH = Path("data/processed/splits.json")
DEFAULT_CFG_PATH = Path("configs/biar_mamba_r025.yaml")
DEFAULT_CKPT_PATH = Path("experiments/results/biar_mamba_r025_131k_best.pt")
OUT_JSON_PATH = Path("experiments/results/biar_mamba_r025_deletion.json")
OUT_PLOT_PATH = Path("experiments/results/deletion_curve.png")

FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def mask_groups(
    x: torch.Tensor,
    group_indices: torch.Tensor,
    group_raw_len: int,
    mode: str,
) -> torch.Tensor:
    """Return a copy of x (1, 1, L) with selected groups masked."""
    if group_indices.numel() == 0:
        return x
    bsz, chans, sig_len = x.shape
    n_groups = sig_len // group_raw_len
    xv = x.clone().view(bsz, chans, n_groups, group_raw_len)
    if mode == "zero":
        xv[:, :, group_indices, :] = 0.0
    elif mode == "local_mean":
        g_means = xv[:, :, group_indices, :].mean(dim=-1, keepdim=True)
        xv[:, :, group_indices, :] = g_means
    else:
        raise ValueError(f"Unknown masking mode: {mode}")
    return xv.view(bsz, chans, sig_len)


def insert_groups(
    x: torch.Tensor,
    group_indices: torch.Tensor,
    group_raw_len: int,
    mode: str,
) -> torch.Tensor:
    """Start from a fully masked baseline and restore only the selected top-ranked groups."""
    bsz, chans, sig_len = x.shape
    n_groups = sig_len // group_raw_len
    xv = x.view(bsz, chans, n_groups, group_raw_len)
    if mode == "zero":
        base = torch.zeros_like(xv)
    elif mode == "local_mean":
        base = xv.mean(dim=-1, keepdim=True).expand_as(xv).clone()
    else:
        raise ValueError(f"Unknown masking mode: {mode}")
    if group_indices.numel() > 0:
        base[:, :, group_indices, :] = xv[:, :, group_indices, :]
    return base.view(bsz, chans, sig_len)


@torch.no_grad()
def run_insertion_test(
    model: torch.nn.Module,
    test_ds,
    device: torch.device,
    group_raw_len: int = 128,
    n_groups: int = 1024,
    max_samples: int = 200,
    seed: int = 42,
    fractions: List[float] | None = None,
) -> Dict:
    """Evaluate Insertion AUC (higher = more faithful; Learned > Random)."""
    fracs = fractions if fractions is not None else FRACTIONS
    fracs_arr = np.asarray(fracs, dtype=np.float64)
    use_amp = device.type == "cuda"

    model.eval()
    n_total = len(test_ds)
    rng = np.random.default_rng(seed)
    chosen_idx = rng.permutation(n_total)[: min(max_samples, n_total)]

    modes = ("zero", "local_mean")
    strategies = ("learned", "random")
    curves: Dict[str, Dict[str, List[List[float]]]] = {
        mode: {strat: [[] for _ in fracs] for strat in strategies}
        for mode in modes
    }

    for sample_i in tqdm(chosen_idx, desc=f"Insertion test (N={len(chosen_idx)})"):
        sig, lbl = test_ds[int(sample_i)]
        x = sig.unsqueeze(0).to(device)
        true_cls = int(lbl.item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _logits, scores, _ = model(x, return_aux=True)

        learned_order = torch.argsort(scores[0].float(), descending=True)
        rand_perm = torch.tensor(rng.permutation(n_groups), dtype=torch.long, device=device)
        orders = {"learned": learned_order, "random": rand_perm}

        for mode in modes:
            for strat in strategies:
                order = orders[strat]
                for fi, frac in enumerate(fracs):
                    k_ins = int(round(frac * n_groups))
                    x_ins = insert_groups(x, order[:k_ins], group_raw_len, mode=mode)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits_i = model(x_ins, return_aux=False)
                    prob_i = float(torch.softmax(logits_i.float(), dim=-1)[0, true_cls].item())
                    curves[mode][strat][fi].append(prob_i)

    out: Dict = {
        "max_samples": int(len(chosen_idx)),
        "seed": int(seed),
        "fractions": fracs,
        "results": {},
    }
    for mode in modes:
        out["results"][mode] = {}
        for strat in strategies:
            means = np.array([float(np.mean(vals)) for vals in curves[mode][strat]])
            auc_norm = _trapz(means, fracs_arr) / float(fracs_arr[-1])
            out["results"][mode][strat] = {
                "mean_true_class_prob": [round(float(v), 6) for v in means],
                "insertion_auc": round(float(auc_norm), 6),
            }
        l_auc = out["results"][mode]["learned"]["insertion_auc"]
        r_auc = out["results"][mode]["random"]["insertion_auc"]
        out["results"][mode]["sanity_pass"] = bool(l_auc > r_auc)
    return out


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run Faithfulness Deletion Test on BIAR-Mamba.")
    parser.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Enforce leakage check FIRST
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    patch_size = int(cfg["patch_size"])
    group_size = int(cfg["group_size"])
    win_len = int(cfg["win_len"])
    group_raw_len = patch_size * group_size  # 128 raw samples per group
    n_groups = win_len // group_raw_len      # 1024 groups

    model = BIARMambaClassifier(
        embed_dim=int(cfg["embed_dim"]),
        patch_size=patch_size,
        group_size=group_size,
        budget_r=float(cfg["budget_r"]),
        n_layers=int(cfg["n_layers"]),
        d_state=int(cfg["d_state"]),
        num_classes=2,
        dropout=float(cfg["dropout"]),
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, weights_only=True, map_location=device))
    model.eval()

    _, _, test_loader, _ = get_dataloaders(win_len=win_len, batch_size=1, num_workers=0)
    test_ds = test_loader.dataset
    n_total = len(test_ds)
    rng = np.random.default_rng(args.seed)
    chosen_idx = rng.permutation(n_total)[: min(args.max_samples, n_total)]

    modes = ("zero", "local_mean")
    strategies = ("learned", "random")
    curves: Dict[str, Dict[str, List[List[float]]]] = {
        mode: {strat: [[] for _ in FRACTIONS] for strat in strategies}
        for mode in modes
    }

    for sample_i in tqdm(chosen_idx, desc=f"Deletion test (N={len(chosen_idx)})"):
        sig, lbl = test_ds[int(sample_i)]
        x = sig.unsqueeze(0).to(device)  # (1, 1, L)
        true_cls = int(lbl.item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, scores, _ = model(x, return_aux=True)
        base_prob = float(torch.softmax(logits.float(), dim=-1)[0, true_cls].item())

        learned_order = torch.argsort(scores[0].float(), descending=True)
        rand_perm = torch.tensor(
            rng.permutation(n_groups), dtype=torch.long, device=device
        )
        orders = {"learned": learned_order, "random": rand_perm}

        for mode in modes:
            for strat in strategies:
                order = orders[strat]
                for fi, frac in enumerate(FRACTIONS):
                    if frac == 0.0:
                        curves[mode][strat][fi].append(base_prob)
                        continue
                    k_mask = int(round(frac * n_groups))
                    x_masked = mask_groups(x, order[:k_mask], group_raw_len, mode=mode)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits_m = model(x_masked, return_aux=False)
                    prob_m = float(torch.softmax(logits_m.float(), dim=-1)[0, true_cls].item())
                    curves[mode][strat][fi].append(prob_m)

    fracs_arr = np.asarray(FRACTIONS, dtype=np.float64)
    results: Dict = {
        "model": cfg["run_name"],
        "ckpt": str(Path(args.ckpt).as_posix()),
        "max_samples": int(len(chosen_idx)),
        "seed": int(args.seed),
        "fractions": FRACTIONS,
        "group_raw_samples": group_raw_len,
        "n_groups": n_groups,
        "results": {},
    }

    for mode in modes:
        results["results"][mode] = {}
        for strat in strategies:
            means = np.array([float(np.mean(vals)) for vals in curves[mode][strat]])
            auc_norm = _trapz(means, fracs_arr) / float(fracs_arr[-1])  # normalized to [0, 1]
            results["results"][mode][strat] = {
                "mean_true_class_prob": [round(float(v), 6) for v in means],
                "deletion_auc": round(float(auc_norm), 6),
            }
        l_auc = results["results"][mode]["learned"]["deletion_auc"]
        r_auc = results["results"][mode]["random"]["deletion_auc"]
        results["results"][mode]["sanity_pass"] = bool(l_auc < r_auc)

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot deletion curves
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=180)
    pct_x = fracs_arr * 100.0
    styles = {
        ("zero", "learned"): ("#1f77b4", "-", "o", "Learned (zero)"),
        ("zero", "random"): ("#1f77b4", "--", "s", "Random (zero)"),
        ("local_mean", "learned"): ("#d62728", "-", "^", "Learned (local mean)"),
        ("local_mean", "random"): ("#d62728", "--", "v", "Random (local mean)"),
    }
    for (mode, strat), (color, ls, marker, label_base) in styles.items():
        y = results["results"][mode][strat]["mean_true_class_prob"]
        auc = results["results"][mode][strat]["deletion_auc"]
        ax.plot(
            pct_x,
            y,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=f"{label_base} | AUC={auc:.3f}",
        )

    ax.set_xlabel("Top-Ranked Groups Masked (%)", fontsize=11)
    ax.set_ylabel("Mean Predicted Probability (True Class)", fontsize=11)
    ax.set_title(
        f"BIAR-Mamba (r={cfg['budget_r']}) Faithfulness Deletion Curve (N={len(chosen_idx)} Test Windows)",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlim(0, 50)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_PLOT_PATH, dpi=180)
    plt.close(fig)

    print("\nBIAR-Mamba Faithfulness Deletion Test Results")
    print("=" * 60)
    for mode in modes:
        l_auc = results["results"][mode]["learned"]["deletion_auc"]
        r_auc = results["results"][mode]["random"]["deletion_auc"]
        verdict = "PASS" if l_auc < r_auc else "FAIL"
        print(f"{mode:<10} | Learned AUC={l_auc:.4f} vs Random AUC={r_auc:.4f} | {verdict}")
    print(f"Saved JSON: {OUT_JSON_PATH.as_posix()}")
    print(f"Saved Plot: {OUT_PLOT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
