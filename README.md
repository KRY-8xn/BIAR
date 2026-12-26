# BIAR: Budgeted Importance-Aware Adaptive Resolution for Long-ECG AF Classification

[![Repository](https://img.shields.io/badge/GitHub-KRY--8xn%2FBIAR-blue)](https://github.com/KRY-8xn/BIAR)
[![Python](https://img.shields.io/badge/Python-3.12.10-informational)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-ee4c2c)](https://pytorch.org/)

**BIAR** (*Budgeted Importance-Aware Adaptive Resolution*) is a signal-only adaptive tokenization front end for ultra-long single-lead ECG atrial fibrillation (AF) classification. On 17.07-minute windows (`131,072` samples at 128 Hz, `8,192` patches), **BIAR-Mamba (`r = 0.25`)** keeps only 25% of 1-second groups at full patch resolution, merges the remaining 75% into coarse tokens, and matches full-resolution Mamba across three seeds while cutting tokens by **65.6%**, latency by **5.4×**, peak inference VRAM by **3.2×**, GPU energy by **6.5×**, and training time by **2.9×**.

> **Important Disclaimer:** BIAR's learned importance map is strictly a **computational budget allocation tool** used to decide which 1-second token groups remain at fine resolution versus which are merged into coarse summary tokens. It is **not** a clinical diagnostic explanation or localization ground truth.

---

## Key Highlights

- **Leak-free long-ECG benchmark:** PhysioNet LTAFDB (84/84 records, `6,418` pure `L = 131,072` windows, `53.6%` AF), deterministic record-level split (`59` train / `13` val / `12` test, `seed=42`) enforced by automated `leakage_test()`.
- **Windows-native pure-PyTorch Selective SSM:** No WSL2 or compiled `mamba-ssm` dependency. Two-level chunked parallel scan (`chunk_size=16`) in `bfloat16` with gradient checkpointing eliminates 15.0 GB WDDM spillover on an 8 GB RTX 4060 Laptop GPU (`~4.3 GB` VRAM, 99% GPU utilization).
- **Headline 3-seed result (`r = 0.25`):** `0.9202 ± 0.0023` test Macro-F1 and `0.9806 ± 0.0064` AUROC across seeds `{42, 100, 202}` — matching Full Mamba (`0.9198` single-seed F1) with 4.6× lower F1 variance than extreme compression (`r = 0.10`: `0.9107 ± 0.0104`).
- **Cross-backbone & equal-budget wins:** Outperforms all equal-budget heuristics (`B4–B7`) and lifts a full-resolution Transformer (`B2`) by **+3.81 Macro-F1 points** (`0.8879` vs `0.8498`) with **5.9× faster training**.
- **Faithful & transferable:** Passes all four deletion and insertion AUC checks (`N = 200` test windows) and transfers zero-shot to PhysioNet AFDB (`23/23` records, `718` windows, `0.8623` Macro-F1, `0.9610` AUROC).

---

## Architecture Overview

```
Raw ECG (B, 1, 131072)  @ 128 Hz (17.07 min)
        │
        ▼  PatchEmbed (Conv1d k=16, s=16 + LayerNorm)
   8,192 patch tokens (D=64, 0.125s/patch)
        │
        ▼  Grouping (group_size=8)
   1,024 one-second groups (B, 1024, 8, 64)
        │
        ├──► ImportanceScorer (signal-only DWConv + MLP + Sigmoid) ──► scores [0, 1]
        │
        ▼  BudgetRouter (straight-through top-k, r=0.25)
           • Top 256 groups kept fine (2,048 tokens)
           • Remaining 768 groups merged [mean||max -> Linear -> LN] (768 tokens)
           • 3-part PE: (start_idx/G, span_norm, is_fine_flag)
           • Sorted in strict ascending temporal order
   2,816 tokens (B, 2816, 64)  [−65.6% token reduction]
        │
        ▼  3× SSMBlock (or TransformerEncoder) → LayerNorm → MeanPool → Dropout → Linear(64, 2)
```

Training loss: `CrossEntropyLoss(weight=train_class_weights) + 0.1 * (scores.mean() - r)^2`.

---

## Results Summary (`L = 131,072`, 12-Record Test Split = 933 Windows)

### Classification Benchmark (`seed = 42`)

| Model | Budget `r` | Tokens | Params | Test Macro-F1 | Test AUROC | Test Sens | Test Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0: RR-Interval RF | — | 11 feat | — | `0.8704` | `0.9638` | `0.8519` | `0.9016` |
| B1: 1D CNN | — | raw 131K | 89,410 | `0.9203` | `0.9638` | `0.9945` | `0.8264` |
| B2: Full Transformer (SDPA) | 1.00 | 8,192 | 151,426 | `0.8498` | `0.9439` | `0.8026` | `0.9197` |
| B3: Full Mamba | 1.00 | 8,192 | 102,850 | `0.9198` | **`0.9921`** | `0.9525` | `0.8808` |
| B4: Uniform Stride† | 0.25 | 2,816 | 113,987 | `0.9175` | `0.9705` | `0.9525` | `0.8756` |
| B5: Random† | 0.25 | 2,816 | 113,987 | `0.9197` | `0.9656` | `0.9543` | `0.8782` |
| B6: Heuristic Energy† | 0.25 | 2,816 | 113,987 | `0.9164` | `0.9379` | `0.9525` | `0.8731` |
| B7: Beat-Sync (R-peak)† | 0.25 | 2,816 | 113,987 | `0.9095` | `0.9390` | `0.9506` | `0.8601` |
| BIAR-Transformer | 0.25 | 2,816 | 162,563 | `0.8879` | `0.9554` | `0.9397` | `0.8264` |
| **BIAR-Mamba (`r=0.25`)** | **0.25** | **2,816** | **113,987** | **`0.9220`** | `0.9743` | **`0.9543`** | **`0.8834`** |

*†Controlled zero-shot scorer swap on trained BIAR-Mamba (`r=0.25`) backbone.*

### GPU Efficiency (`B = 1` Inference Profile & 5-Epoch Training Cost)

| Model | Tokens | Latency (ms) | Peak Inf VRAM | NVML Energy | Train Time (5 ep) |
|---|---:|---:|---:|---:|---:|
| B3: Full Mamba | 8,192 | `73.43 ± 0.33` | `541.03 MB` | `5,443.44 mJ` | `69.6 min` |
| **BIAR-Mamba (`r=0.25`)** | **2,816 (−65.6%)** | **`13.61 ± 0.94` (5.4×)** | **`167.39 MB` (3.2×)** | **`835.03 mJ` (6.5×)** | **`24.1 min` (2.9×)** |

### Budget Ratio `r` Sweep & 3-Seed Stability (`seeds = {42, 100, 202}`)

| Config | Tokens | Train Time | Macro-F1 | AUROC |
|---|---:|---:|---:|---:|
| `r = 0.10` (`seed=42`) | 1,745 | 15.9 min | `0.9221` | `0.9867` |
| `r = 0.25` (`seed=42`) | 2,816 | 24.1 min | `0.9220` | `0.9743` |
| `r = 0.50` (`seed=42`) | 4,608 | 39.0 min | `0.9093` | `0.9862` |
| `r = 1.00` (`seed=42`) | 8,192 | 69.9 min | `0.9174` | `0.9770` |
| `r = 0.10` (3-seed) | 1,745 | — | `0.9107 ± 0.0104` | `0.9682 ± 0.0161` |
| **`r = 0.25` (3-seed, headline)** | **2,816** | — | **`0.9202 ± 0.0023`** | **`0.9806 ± 0.0064`** |

### Faithfulness (`N = 200` Test Windows) & Zero-Shot AFDB Transfer

- **Deletion AUC** *(lower = better)*: `zero` **`0.9528`** vs `0.9529` (PASS) | `local_mean` **`0.9209`** vs `0.9427` (**PASS, −0.0218**)
- **Insertion AUC** *(higher = better)*: `zero` **`0.8734`** vs `0.8453` (**PASS, +0.0281**) | `local_mean` **`0.8494`** vs `0.8135` (**PASS, +0.0359**)
- **AFDB zero-shot** (`23/23` records, resampled `250→128 Hz`, `718` pure `L=131,072` windows, `38.4%` AF): Macro-F1 **`0.8623`** | AUROC **`0.9610`** | Sens **`0.9058`** | Spec **`0.8416`**

---

## Hardware & Environment

- **OS / Runtime:** Windows 11 native, Python `3.12.10` (`.venv`), PyTorch `2.14.1+cu126` (CUDA enabled)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM), `16 GB` RAM

## Quickstart

```powershell
# 1. Verify environment and dataset layout
.venv\Scripts\python.exe scripts/check_env.py

# 2. Inspect LTAFDB & build locked 131K windows (generates splits.json once)
.venv\Scripts\python.exe src/data/inspect.py
.venv\Scripts\python.exe -m src.data.pipeline

# 3. Run unit & leakage tests (10/10 tests)
.venv\Scripts\python.exe -m pytest tests/test_pipeline.py tests/test_efficiency.py tests/test_models.py tests/test_biar.py -v

# 4. Train & evaluate
.venv\Scripts\python.exe -m src.baselines.rr_classifier
.venv\Scripts\python.exe -m src.training.train --config configs/b3_mamba.yaml
.venv\Scripts\python.exe -m src.training.train --config configs/biar_mamba_r025.yaml
.venv\Scripts\python.exe -m src.evaluation.faithfulness --max_samples 200
.venv\Scripts\python.exe scripts/plot_importance_ecg.py
.venv\Scripts\python.exe scripts/eval_budget_baselines.py
.venv\Scripts\python.exe scripts/eval_phase4b_baselines.py
.venv\Scripts\python.exe scripts/run_phase4c.py
.venv\Scripts\python.exe scripts/run_phase5.py
```

---

## Repository Layout

```
BIAR/
├── configs/                # data.yaml, b3_mamba.yaml, biar_mamba_r025.yaml
├── src/
│   ├── data/               # inspect.py, pipeline.py, dataset.py
│   ├── models/             # patch_embed, ssm_block, grouping, scorer, router, biar_mamba, biar_transformer
│   ├── baselines/          # B0-B7 (rr_classifier, b1_cnn, b2_transformer, mamba_baseline, uniform/random/heuristic/beat-sync)
│   ├── training/           # config-driven train.py
│   └── evaluation/         # efficiency.py (NVML), faithfulness.py (deletion + insertion)
├── scripts/                # check_env, plotting, and Phase 4-5 runners
├── tests/                  # pytest suite (leakage, efficiency, models, BIAR)
├── experiments/results/    # verified JSON metrics and PNG figures (no *.pt or *.csv committed)
└── docs/                   # summaries and final report / IEEEtran LaTeX draft + references.bib
```

*Note:* The frozen baseline milestone tag `review2-mvp` (`73f3b0e`) remains untouched in git history. Raw datasets (`data/`), model checkpoints (`*.pt`), and virtual environments (`.venv/`) are strictly excluded via `.gitignore`.

## Documentation & Citation

- Consolidated Summary: [`docs/BIAR_Final_Summary.md`](docs/BIAR_Final_Summary.md)
- Technical Report: [`docs/final_submission/BIAR_Final_Report.md`](docs/final_submission/BIAR_Final_Report.md)
- Paper Draft (IEEEtran LaTeX): [`docs/final_submission/BIAR_Paper_Draft.tex`](docs/final_submission/BIAR_Paper_Draft.tex)
- Bibliography: [`docs/final_submission/references.bib`](docs/final_submission/references.bib)
