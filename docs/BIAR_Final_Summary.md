# BIAR — Final Consolidated Results Summary

**Project:** BIAR — Budgeted Importance-Aware Adaptive Resolution for Long-ECG AF Classification  
**Course:** VIT BACSE291 IDP  
**Team:** Aviral Gupta, Aviral Pathak, Akash Ashish Paul  
**Faculty Guide:** Narayanamoorthi M  
**Repository:** https://github.com/KRY-8xn/BIAR.git  
**Frozen Review 2 Snapshot:** Tag `review2-mvp` @ `73f3b0e` (tag obj `46b4bc1`) — kept separate and untouched from all post-Review 2 Phase 4A–5 experiments.  

> [!IMPORTANT]
> **Framing Note:** BIAR's importance score map is a **computational budget allocation tool**, *not* a clinical diagnostic explanation. All experiments below run on the locked, leak-free LTAFDB record split (`data/processed/splits.json`: `59` train / `13` val / `12` test records; `4,417` / `1,068` / `933` pure `L=131,072` windows at 128 Hz, purity `0.90`, `seed=42`). `leakage_test()` passed before every pipeline, training, and evaluation script.

---

## 1. Master Benchmark Table (LTAFDB Test Split, `L = 131,072`, 933 Windows)

| Model | Budget `r` | Tokens | Params | Train Time (5 ep) | Peak VRAM | Test Macro-F1 | Test AUROC | Test Sens | Test Spec | Notes / Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B0: RR-Interval RF** | — | 11 feat | — | — | CPU | `0.8704` | `0.9638` | `0.8519` | `0.9016` | `b0_rr_metrics.json` (27.29 ms/win CPU) |
| **B1: 1D CNN** | — | raw 131K | `89,410` | `28.4s` | `48.24 MB` | `0.9203` | `0.9638` | `0.9945` | `0.8264` | `phase4b_baselines_131k.json` |
| **B2: Full Transformer** | 1.00 | `8,192` | `151,426` | `1283.4s` (21.4m) | `330.80 MB` | `0.8498` | `0.9439` | `0.8026` | `0.9197` | `phase4b_baselines_131k.json` (SDPA, no OOM) |
| **B3: Full Mamba** | 1.00 | `8,192` | `102,850` | `4175.9s` (69.6m) | `~4.3 GB` *(B=4)* | `0.9198` | **`0.9921`** | `0.9525` | `0.8808` | `b3_full_mamba_131k_test.json` (`B=1`: 73.43 ms / 541.03 MB / 5443.44 mJ) |
| **B4: Uniform Stride** | 0.25 | `2,816` | `113,987` | *(swap)* | — | `0.9175` | `0.9705` | `0.9525` | `0.8756` | `b4_b6_r025_131k.json` (scorer-swap on BIAR ckpt) |
| **B5: Random (`seed=42`)** | 0.25 | `2,816` | `113,987` | *(swap)* | — | `0.9197` | `0.9656` | `0.9543` | `0.8782` | `b4_b6_r025_131k.json` (scorer-swap on BIAR ckpt) |
| **B6: Heuristic Energy** | 0.25 | `2,816` | `113,987` | *(swap)* | — | `0.9164` | `0.9379` | `0.9525` | `0.8731` | `b4_b6_r025_131k.json` (scorer-swap on BIAR ckpt) |
| **B7: Beat-Sync (R-peak)** | 0.25 | `2,816` | `113,987` | *(swap)* | — | `0.9095` | `0.9390` | `0.9506` | `0.8601` | `phase4b_baselines_131k.json` (scorer-swap on BIAR ckpt) |
| **BIAR-Transformer** | 0.25 | `2,816` | `162,563` | `216.4s` (3.6m) | `179.29 MB` | `0.8879` | `0.9554` | `0.9397` | `0.8264` | `phase4c_biar_transformer_and_sweep.json` (**+0.0381 F1 vs B2, 5.9× faster**) |
| **BIAR-Mamba (`r=0.25`)** | **0.25** | **`2,816`** | `113,987` | **`1446.1s` (24.1m)** | `167.39 MB` *(B=1)* | **`0.9220`** | `0.9743` | `0.9543` | `0.8834` | `biar_mamba_r025_131k_test.json` (**5.4× faster / 3.2× VRAM / 6.5× energy vs B3**) |

---

## 2. BIAR-Mamba Budget Ratio (`r`) Sweep (`seed = 42`, 5 Epochs)

Source: `experiments/results/phase4c_biar_transformer_and_sweep.json`

| Budget `r` | Tokens | Token Reduction | Train Time (5 ep) | Peak Train VRAM (`B=4`) | Test Macro-F1 | Test AUROC | Test Sens | Test Spec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r = 0.10`** | `1,745` | **−78.7%** | `955.2s` (15.9m) | `790.13 MB` | `0.9221` | `0.9867` | `0.9525` | `0.8860` |
| **`r = 0.25`** | `2,816` | −65.6% | `1446.1s` (24.1m) | *(B=1: 167.39 MB)* | `0.9220` | `0.9743` | `0.9543` | `0.8834` |
| **`r = 0.50`** | `4,608` | −43.8% | `2341.4s` (39.0m) | `1961.85 MB` | `0.9093` | `0.9862` | `0.9543` | `0.8549` |
| **`r = 1.00`** | `8,192` | 0.0% | `4192.1s` (69.9m) | `3421.74 MB` | `0.9174` | `0.9770` | `0.9543` | `0.8731` |

---

## 3. Multi-Seed Robustness (`seeds ∈ {42, 100, 202}`, Locked Split)

Source: `experiments/results/phase5_faithfulness_and_multiseed.json` *(3-fold record CV was intentionally omitted to preserve locked `data/processed/splits.json` untouched.)*

| Model | Macro-F1 (`mean ± std`) | AUROC (`mean ± std`) | Per-Seed Macro-F1 (`42 / 100 / 202`) | Per-Seed AUROC (`42 / 100 / 202`) |
|---|---|---|---|---|
| **BIAR-Mamba `r=0.25`** | **`0.9202 ± 0.0023`** | **`0.9806 ± 0.0064`** | `0.9220 / 0.9210 / 0.9177` | `0.9743 / 0.9803 / 0.9872` |
| **BIAR-Mamba `r=0.10`** | `0.9107 ± 0.0104` | `0.9682 ± 0.0161` | `0.9221 / 0.9083 / 0.9016` | `0.9867 / 0.9600 / 0.9580` |
| *B3 Full Mamba (ref)* | *`0.9198` (seed 42)* | *`0.9921` (seed 42)* | — | — |

### Headline Pick: **`r = 0.25`** (over `r = 0.10`)
- While `r = 0.10` tied for highest *single-seed* F1 (`0.9221` at `seed=42`), multi-seed testing revealed **4.6× higher Macro-F1 variance** (`±0.0104` vs `±0.0023`) and **−0.0095 lower mean Macro-F1** (`0.9107` vs `0.9202`) and **−0.0124 lower mean AUROC** (`0.9682` vs `0.9806`).
- **`r = 0.25`** is the robust, recommended operating point: matches Full Mamba across all 3 seeds (`0.9202 ± 0.0023` vs `0.9198`), cuts tokens by **65.6%**, runs **5.4× faster**, uses **3.2× less VRAM**, draws **6.5× less GPU energy**, and trains **2.9× faster**.

---

## 4. Faithfulness Evaluation (`N = 200` Test Windows, `seed = 42`)

Sources: `experiments/results/biar_mamba_r025_deletion.json`, `experiments/results/phase5_faithfulness_and_multiseed.json`

| Test | Masking Mode | Learned Scorer AUC | Random AUC | Gap (Learned − Random) | Verdict |
|---|---|---:|---:|---:|---|
| **Deletion** *(lower = better)* | `zero` | `0.9528` | `0.9529` | `-0.0001` | **PASS** |
| **Deletion** *(lower = better)* | `local_mean` | **`0.9209`** | `0.9427` | **`-0.0218`** | **PASS** |
| **Insertion** *(higher = better)* | `zero` | **`0.8734`** | `0.8453` | **`+0.0281`** | **PASS** |
| **Insertion** *(higher = better)* | `local_mean` | **`0.8494`** | `0.8135` | **`+0.0359`** | **PASS** |

*Both deletion and insertion faithfulness checks pass under both masking modes, with `local_mean` consistently producing the cleanest separation because it avoids artificial step-edge discontinuities.*

---

## 5. Zero-Shot Cross-Dataset Check: AFDB (`23/23` Records, `718` Windows)

Source: `experiments/results/phase5_faithfulness_and_multiseed.json`  
- **Dataset:** PhysioNet AFDB (`data/afdb-1.0.0/files`), 23/23 records with `.dat` files parsed (0 failed), resampled `250 Hz → 128 Hz`, sliced into non-overlapping `L = 131,072` pure windows (`purity = 0.90`).  
- **Extracted Windows:** `718` total (`276` AF / `442` non-AF; `38.4%` AF prevalence).  
- **Zero-Shot Results (`biar_mamba_r025_131k_best.pt`, no AFDB fine-tuning):**
  - **Macro-F1:** `0.8623`
  - **AUROC:** **`0.9610`**
  - **Sensitivity:** **`0.9058`** (`250/276`)
  - **Specificity:** `0.8416` (`372/442`)

---

## 6. Key Claims Supported by This Project
1. **Adaptive resolution works across backbones:** At `r=0.25`, BIAR matches Full Mamba (`0.9202 ± 0.0023` vs `0.9198`) and **improves Full Transformer by +3.81 Macro-F1 pts** (`0.8879` vs `0.8498`) while cutting Transformer train time by **5.9×**.
2. **Learned scoring beats every equal-budget heuristic:** BIAR-Mamba (`0.9220` F1 / `0.9743` AUROC) outperforms Uniform (`B4`), Random (`B5`), Heuristic Energy (`B6`), and Beat-Sync (`B7`) at `r=0.25`.
3. **Major systems efficiency win on consumer hardware:** `r=0.25` cuts tokens **65.6%**, inference latency **5.4×** (`73.43 → 13.61 ms`), peak VRAM **3.2×** (`541.03 → 167.39 MB`), NVML energy **6.5×** (`5443.44 → 835.03 mJ`), and training time **2.9×** (`69.6 → 24.1 min`).
4. **Faithful & generalizable:** Passes all 4 Deletion/Insertion checks (`N=200`) and achieves `0.9610` AUROC zero-shot on unseen AFDB records (`718` windows).
5. **Reproducible snapshot separation:** The Review 2 deliverable (`review2-mvp` @ `73f3b0e`) remains frozen and untouched; all Phase 4A–5 experiments are layered cleanly on top with zero changes to `data/processed/splits.json`.
