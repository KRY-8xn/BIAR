"""Phase 5 runner: Insertion AUC, AFDB zero-shot sanity check, and multi-seed BIAR-Mamba stats."""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import wfdb
import yaml
from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.data.pipeline import extract_windows, leakage_test
from src.evaluation.faithfulness import run_insertion_test
from src.models.biar_mamba import BIARMambaClassifier

SPLITS_PATH = REPO_ROOT / "data/processed/splits.json"
DATA_CFG_PATH = REPO_ROOT / "configs/data.yaml"
BIAR_CFG_PATH = REPO_ROOT / "configs/biar_mamba_r025.yaml"
BIAR_R025_CKPT = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_best.pt"
BIAR_R025_JSON = REPO_ROOT / "experiments/results/biar_mamba_r025_131k_test.json"
B3_JSON = REPO_ROOT / "experiments/results/b3_full_mamba_131k_test.json"
PHASE4C_JSON = REPO_ROOT / "experiments/results/phase4c_biar_transformer_and_sweep.json"
OUT_PATH = REPO_ROOT / "experiments/results/phase5_faithfulness_and_multiseed.json"

WIN_LEN = 131072
TARGET_FS = 128
PURITY = 0.90
SEEDS = [42, 100, 202]
EPOCHS = 5
BATCH_SIZE = 4
LR = 0.002
WEIGHT_DECAY = 0.01
LAMBDA_BUDGET = 0.1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = 0.0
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


def save_json(data: Dict) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


@torch.no_grad()
def eval_afdb_zero_shot(model: nn.Module, afdb_dir: Path, device: torch.device) -> Dict:
    """Zero-shot sanity evaluation on AFDB (resampled to 128 Hz, L=131072, purity=0.90)."""
    if not afdb_dir.exists():
        return {"status": "N/A", "reason": f"Directory not found: {afdb_dir.as_posix()}"}

    dat_files = sorted(afdb_dir.glob("*.dat"))
    rec_ids = [p.stem for p in dat_files]
    if not rec_ids:
        return {"status": "N/A", "reason": "No .dat signal files in AFDB directory"}

    all_probs, all_preds, all_labels = [], [], []
    parsed_recs = 0
    failed_recs: List[str] = []
    use_amp = device.type == "cuda"
    model.eval()

    for rec_id in tqdm(rec_ids, desc="AFDB zero-shot eval"):
        rec_path = str(afdb_dir / rec_id)
        try:
            sig, fields = wfdb.rdsamp(rec_path, channels=[0])
            fs = float(fields["fs"])
            ann = wfdb.rdann(rec_path, "atr")
        except Exception as exc:
            failed_recs.append(f"{rec_id}: {exc}")
            continue

        x_raw = sig[:, 0].astype(np.float32)
        scale = TARGET_FS / fs
        if abs(fs - TARGET_FS) > 1e-3:
            # Exact rational resampling (e.g. 250 -> 128 via 64 / 125)
            from math import gcd
            g = gcd(int(TARGET_FS), int(round(fs)))
            up, down = int(TARGET_FS) // g, int(round(fs)) // g
            x_128 = resample_poly(x_raw, up, down).astype(np.float32)
        else:
            x_128 = x_raw

        sig_len = x_128.shape[0]
        rhythm_events = []
        for s_idx, aux in zip(ann.sample, ann.aux_note):
            note = (aux or "").replace("\x00", "").strip()
            if not note or not note.startswith("("):
                continue
            idx = max(0, min(int(round(int(s_idx) * scale)), sig_len))
            rhythm_events.append((idx, note))

        labels = np.full(sig_len, -1, dtype=np.int8)
        for i, (start, note) in enumerate(rhythm_events):
            end = rhythm_events[i + 1][0] if i + 1 < len(rhythm_events) else sig_len
            if end <= start:
                continue
            labels[start:end] = 1 if note == "(AFIB" else 0

        wx, wy = extract_windows(x_128, labels, win_len=WIN_LEN, purity=PURITY)
        if wx.shape[0] == 0:
            parsed_recs += 1
            continue

        for i in range(0, wx.shape[0], BATCH_SIZE):
            bx = torch.from_numpy(wx[i : i + BATCH_SIZE]).unsqueeze(1).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(bx, return_aux=False)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(preds)
        all_labels.append(wy)
        parsed_recs += 1

    if not all_labels:
        return {
            "status": "N/A",
            "reason": "No pure L=131072 windows extracted from AFDB",
            "records_parsed": parsed_recs,
            "failed_records": failed_recs,
        }

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    m = compute_metrics(y_true, y_prob, y_pred)
    return {
        "status": "ok",
        "records_with_dat": len(rec_ids),
        "records_parsed": parsed_recs,
        "failed_records": failed_recs,
        "n_windows": int(len(y_true)),
        "n_af": int((y_true == 1).sum()),
        "n_non_af": int((y_true == 0).sum()),
        "af_ratio": round(float((y_true == 1).mean()), 6),
        "metrics": m,
    }


def train_one_seed(
    budget_r: float,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    model = BIARMambaClassifier(
        embed_dim=64,
        patch_size=16,
        group_size=8,
        budget_r=budget_r,
        n_layers=3,
        d_state=16,
        num_classes=2,
        dropout=0.1,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    use_amp = device.type == "cuda"

    best_f1 = -1.0
    best_ep = 0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, scores, _ = model(x, return_aux=True)
                loss = criterion(logits, y) + LAMBDA_BUDGET * (scores.mean() - budget_r) ** 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        val_m = evaluate(model, val_loader, device)
        star = ""
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *"
        print(
            f"  [r={budget_r:.2f} seed={seed}] Ep {ep}/{EPOCHS} | "
            f"val F1={val_m['macro_f1']:.4f} | AUC={val_m['auroc']:.4f}{star}",
            flush=True,
        )

    train_s = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate(model, test_loader, device)
    print(
        f"  [r={budget_r:.2f} seed={seed}] TEST | F1={test_m['macro_f1']:.4f} | "
        f"AUC={test_m['auroc']:.4f} | {train_s:.1f}s",
        flush=True,
    )
    return {
        "seed": seed,
        "best_epoch": int(best_ep),
        "train_time_s": round(train_s, 2),
        "test": test_m,
    }


def summarize_seeds(runs: List[Dict]) -> Dict:
    f1s = [r["test"]["macro_f1"] for r in runs]
    aucs = [r["test"]["auroc"] for r in runs]
    return {
        "macro_f1_mean": round(float(statistics.fmean(f1s)), 6),
        "macro_f1_std": round(float(statistics.stdev(f1s)) if len(f1s) > 1 else 0.0, 6),
        "auroc_mean": round(float(statistics.fmean(aucs)), 6),
        "auroc_std": round(float(statistics.stdev(aucs)) if len(aucs) > 1 else 0.0, 6),
        "n_seeds": len(runs),
    }


def main() -> None:
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    leakage_test(splits)

    with DATA_CFG_PATH.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        win_len=WIN_LEN, batch_size=BATCH_SIZE, num_workers=0
    )
    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)

    with B3_JSON.open("r", encoding="utf-8") as f:
        b3_ref = json.load(f)
    with BIAR_R025_JSON.open("r", encoding="utf-8") as f:
        r025_ref = json.load(f)
    with PHASE4C_JSON.open("r", encoding="utf-8") as f:
        p4c_ref = json.load(f)

    results: Dict = {
        "protocol": "locked_59_13_12_split_multiseed_no_resplit",
        "note_3fold_cv": "3-fold record CV requires generating alternate splits outside locked data/processed/splits.json; kept splits.json untouched per standing rules.",
        "seeds": SEEDS,
        "b3_full_mamba_ref_seed42": b3_ref["test"],
        "insertion_auc": None,
        "afdb_zero_shot": None,
        "multiseed": {
            "biar_mamba_r025": {
                "runs": [
                    {
                        "seed": 42,
                        "best_epoch": r025_ref["best_epoch"],
                        "train_time_s": r025_ref["total_train_time_s"],
                        "test": r025_ref["test"],
                        "source": "experiments/results/biar_mamba_r025_131k_test.json",
                    }
                ],
                "summary": {},
            },
            "biar_mamba_r010": {
                "runs": [
                    {
                        "seed": 42,
                        "best_epoch": p4c_ref["biar_mamba_sweep"]["r_0.10"]["best_epoch"],
                        "train_time_s": p4c_ref["biar_mamba_sweep"]["r_0.10"]["train_time_s"],
                        "test": p4c_ref["biar_mamba_sweep"]["r_0.10"]["test"],
                        "source": "experiments/results/phase4c_biar_transformer_and_sweep.json",
                    }
                ],
                "summary": {},
            },
        },
    }

    # 1. Insertion AUC on trained BIAR-Mamba r=0.25 checkpoint
    print("\n=== Step 1: Insertion AUC (N=200 test windows) ===", flush=True)
    model_r025 = BIARMambaClassifier(
        embed_dim=64, patch_size=16, group_size=8, budget_r=0.25, n_layers=3, d_state=16
    ).to(device)
    model_r025.load_state_dict(torch.load(BIAR_R025_CKPT, weights_only=True, map_location=device))
    ins_res = run_insertion_test(
        model_r025, test_loader.dataset, device=device, max_samples=200, seed=42
    )
    results["insertion_auc"] = ins_res
    save_json(results)
    for mode in ("zero", "local_mean"):
        la = ins_res["results"][mode]["learned"]["insertion_auc"]
        ra = ins_res["results"][mode]["random"]["insertion_auc"]
        print(f"  [Insertion {mode}] Learned={la:.4f} vs Random={ra:.4f} | PASS={la > ra}", flush=True)

    # 2. AFDB Zero-Shot Sanity Check
    print("\n=== Step 2: AFDB Zero-Shot Sanity Check ===", flush=True)
    afdb_res = eval_afdb_zero_shot(model_r025, REPO_ROOT / data_cfg["afdb_dir"], device)
    results["afdb_zero_shot"] = afdb_res
    save_json(results)
    print(f"  [AFDB] {afdb_res}", flush=True)
    del model_r025

    # 3. Multi-seed runs for r=0.10 and r=0.25 (seeds 100 and 202; seed 42 reused)
    for seed in (100, 202):
        print(f"\n=== Multi-seed BIAR-Mamba r=0.10 (seed={seed}) ===", flush=True)
        run = train_one_seed(0.10, seed, train_loader, val_loader, test_loader, class_weights, device)
        results["multiseed"]["biar_mamba_r010"]["runs"].append(run)
        results["multiseed"]["biar_mamba_r010"]["summary"] = summarize_seeds(
            results["multiseed"]["biar_mamba_r010"]["runs"]
        )
        save_json(results)

    for seed in (100, 202):
        print(f"\n=== Multi-seed BIAR-Mamba r=0.25 (seed={seed}) ===", flush=True)
        run = train_one_seed(0.25, seed, train_loader, val_loader, test_loader, class_weights, device)
        results["multiseed"]["biar_mamba_r025"]["runs"].append(run)
        results["multiseed"]["biar_mamba_r025"]["summary"] = summarize_seeds(
            results["multiseed"]["biar_mamba_r025"]["runs"]
        )
        save_json(results)

    print(f"\nALL DONE! Saved: {OUT_PATH.relative_to(REPO_ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
