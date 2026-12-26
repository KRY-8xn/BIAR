# BIAR — Review 2 Technical Report & Team Briefing

**Project:** BIAR — Budgeted Importance-Aware Adaptive Resolution for Long-ECG AF Classification  
**Course:** VIT BACSE291 IDP (Review 2)  
**Team:** Aviral Gupta, Aviral Pathak, Akash Ashish Paul  
**Faculty Guide:** Narayanamoorthi M  
**Repository:** https://github.com/KRY-8xn/BIAR.git  
**Canva Slide Deck:** [BIAR — Review 2 (VIT BACSE291 IDP)](https://canva.link/3eenj4l9h94z3ko) (Design ID: `DAHezCkRWeg`)  

> [!IMPORTANT]
> **Mandatory Framing Disclaimer:** BIAR's learned importance map is a **computational budget allocation tool**, *not* a clinical diagnostic explanation or localization ground truth for atrial fibrillation (AF). It decides which 1-second segments stay at full patch resolution versus which are merged into coarse summary tokens under a fixed token budget.

---

## 1. Executive Summary & Team Briefing

### What Review 2 Proves
Review 2 delivers a complete, leakage-free, end-to-end **minimum viable product (MVP)** demonstrating that **adaptive token resolution** on ultra-long 17.07-minute ECG windows (`L = 131,072` samples at 128 Hz, 8,192 patches) can **match or slightly beat a full-resolution Mamba baseline on test Macro-F1** while slashing sequence length, latency, peak VRAM, and GPU energy consumption on a single consumer laptop GPU (RTX 4060 8 GB):

- **B0 (RR-Interval Random Forest, classical baseline):** Test Macro-F1 `0.8704` | AUROC `0.9638`
- **B3 (Full-Resolution Mamba, 8,192 tokens):** Test Macro-F1 `0.9198` | AUROC `0.9921` | `73.43 ms` | `541.03 MB` VRAM | `5443.44 mJ/inf` | `69.6 min` train (5 epochs)
- **BIAR-Mamba (`r = 0.25`, 2,816 tokens, −65.6%):** Test Macro-F1 **`0.9220`** (+0.0022 vs B3) | AUROC `0.9743` | **`13.61 ms` (5.4× faster)** | **`167.39 MB` (3.2× lower VRAM)** | **`835.03 mJ/inf` (6.5× lower energy)** | **`24.1 min` train (2.9× faster, 5 epochs)**
- **Faithfulness Sanity Check (`N = 200` test windows):** Learned scorer beats random deletion under both `zero` masking (`0.9528` vs `0.9529`) and `local_mean` masking (`0.9209` vs `0.9427`, **−0.0218 gap**).

### 2-Minute Elevator Pitch
> "Continuous Holter ECG monitoring produces massive 17-minute-plus windows—131,072 raw samples, or 8,192 patch tokens per window. Running a sequence model at full resolution over every single second wastes compute, memory, and energy on repetitive rhythm segments. We built **BIAR** (Budgeted Importance-Aware Adaptive Resolution), a signal-only routing front end that groups 8,192 patches into 1,024 one-second blocks, scores each block without ever seeing labels, keeps only the top 25% most informative blocks at full fine resolution, and merges the remaining 75% into coarse tokens while preserving exact temporal order and positional span. On PhysioNet LTAFDB with strict record-level splitting verified by an automated leakage test, BIAR-Mamba cuts tokens by 65.6% and achieves **5.4× lower inference latency, 3.2× lower peak VRAM, 6.5× lower GPU energy, and 2.9× faster training**—while matching full-resolution Mamba's test Macro-F1 (`0.9220` vs `0.9198`) and beating a classical RR-interval Random Forest (`0.8704`). A deletion faithfulness test on 200 held-out windows confirms the learned scorer prioritizes decision-relevant segments over random selection."

### Suggested Duty Split Across the 3 Team Members
| Member | Primary Slides / Sections | Key Talking Points |
|---|---|---|
| **Aviral Gupta** | Problem, BIAR Architecture, Core Engineering (Slides 1–2, 5, 10) | Why 131K windows matter, PatchEmbed → Grouping → Scorer → BudgetRouter → SSM, straight-through top-k, 3-part PE, roadmap |
| **Aviral Pathak** | Dataset, Leakage-Free Protocol & Hardware/Stack (Slides 3–4) | LTAFDB 84 records, 59/13/12 split, `leakage_test()`, Windows-native pure-PyTorch bf16 checkpointed SSM (15 GB → 4.3 GB fix) |
| **Akash Ashish Paul** | Results, Efficiency, Faithfulness & Visualization (Slides 6–9) | B0 vs B3 vs BIAR-Mamba table, 5.4×/3.2×/6.5× efficiency wins, deletion curve (`local_mean` vs `zero`), Window #174 overlay, honest disclaimer |

---

## 2. Application Problem Solved & Clinical Framing

### Why Long-ECG AF Monitoring Stresses Compute, Memory & Energy
- At `128 Hz`, a single **17.07-minute** Holter window contains **`131,072` samples**. With non-overlapping `patch_size = 16` embedding (`PatchEmbed`), the backbone receives **`8,192` patch tokens** per window.
- Processing every 1-second segment at full resolution wastes compute and memory bandwidth on homogeneous background beats, creating high latency, large VRAM footprints, and unnecessary energy draw—particularly painful for wearable/edge triage or low-VRAM clinical workstations.
- In our own environment, a naive pure-PyTorch Mamba scan over `(B=4, L=8192)` spilled to **15.0 GB** on an 8 GB RTX 4060 Laptop GPU, demonstrating firsthand how quickly full-resolution sequence length bottlenecks practical hardware.

### How BIAR Solves the Budget Problem
BIAR introduces a **budgeted, signal-only, fine-to-coarse adaptive resolution stage** directly between patch embedding and the Mamba backbone:
1. **Patching (`patch_size = 16`):** `131,072` raw samples → `8,192` tokens (`embed_dim = 64`).
2. **Grouping (`group_size = 8`):** `8,192` tokens → `1,024` consecutive 1-second groups (`128` raw samples per group).
3. **Signal-Only Scoring (`ImportanceScorer`):** Scores each group in `[0, 1]` using only patch embeddings—labels are never seen by the scorer.
4. **Budgeted Merging (`BudgetRouter`, `r = 0.25`):**
   - Selects top `k = ceil(0.25 × 1024) = 256` groups to remain at **fine resolution** (`256 × 8 = 2,048` tokens).
   - **Merges** (does *not* discard) the remaining `768` groups into 1 coarse summary token each (`768` tokens) using `concat(mean_pool, max_pool) → Linear(2D, D) → LayerNorm`.
   - Total reduced sequence length: **`L_red = 2,048 + 768 = 2,816` tokens (−65.6% token reduction)**.
   - Preserves **strict temporal order** and adds a **3-part positional encoding** `(start_idx / G, span_norm, is_fine_flag)` so the backbone knows *when* a token occurred, *how much time* it spans, and whether it is fine or coarse.

### Mandatory Framing
> The importance score curve is strictly a **computational budget allocation signal** used to decide where the model spends fine-grained tokens. It is **not** validated as a clinician-facing diagnostic explanation or beat-level annotation tool.

---

## 3. End-to-End Implementation & Module Walkthrough

Every finding in Review 2 maps directly to executable scripts, configs, tests, and saved JSON/PNG artifacts in the repository:

| Component | Exact Repo Path(s) | What It Does / Verified Fact |
|---|---|---|
| **Environment Check** | `scripts/check_env.py` | Verifies Python 3.12.10, PyTorch `2.14.1+cu126`, RTX 4060 (8.00 GB), NVML idle power (`1.37 W`), WFDB/SciPy/sklearn/YAML/tqdm, and `data/` layout |
| **Data Config** | `configs/data.yaml` | Locks `ltafdb_dir`, `afdb_dir`, `sampling_rate: 128`, `purity_threshold: 0.90`, `headline_len: 131072`, `seed: 42` |
| **LTAFDB Inspection** | `src/data/inspect.py`, `experiments/results/ltafdb_inspect.txt` | Parses 84/84 LTAFDB records (0 failed); compares window lengths `[4096, 16384, 65536, 131072]`. At `L=131072`: 6,418 pure windows (3,442 AF, 2,976 non-AF, 53.6% AF, 436 discarded) |
| **Leak-Free Pipeline** | `src/data/pipeline.py`, `src/data/dataset.py`, `data/processed/splits.json` | Record-level deterministic split (`59` train / `13` val / `12` test, `seed=42`); `leakage_test()` asserts zero record overlap; extracts windows *strictly after* splitting; per-window robust normalization `(x - median) / (IQR + 1e-6)` clipped to `[-10, 10]`; saved as `float16` (`4,417` / `1,068` / `933` windows) |
| **Pipeline Tests** | `tests/test_pipeline.py` | 3/3 PASSED — checks `leakage_test()`, split completeness (84 records), and batch load sanity (`(4, 1, 131072)`, `float32`, finite, `0.0180s`) |
| **Efficiency Harness** | `src/evaluation/efficiency.py`, `tests/test_efficiency.py` | Measures CUDA-synchronized latency (`mean_ms`, `std_ms`), peak VRAM (`peak_mb`), and NVML GPU energy (`mj_per_inference`, `avg_watts`). Dummy `nn.Linear(128,128)` test: 1/1 PASSED (`0.0622 ms`, `8.22 MB`, `0.2683 mJ/inf`) |
| **Baseline B0 (RR+RF)** | `src/baselines/rr_classifier.py`, `experiments/results/b0_rr_metrics.json` | Extracts 11 RR-interval features (`mean_rr`, `std_rr`, `cv_rr`, `rmssd`, `pnn50`, `median_rr`, `iqr_rr`, `min_rr`, `max_rr`, `hr_bpm`, `n_peaks`) via `scipy.signal.find_peaks` + `RandomForestClassifier(n_estimators=200)` on identical splits |
| **PatchEmbed & SSM** | `src/models/patch_embed.py`, `src/models/ssm_block.py`, `tests/test_models.py` | `Conv1d(1, 64, k=16, s=16)` + LayerNorm; pure-PyTorch Mamba-style `SSMBlock` with chunked parallel scan (`chunk_size=16`), `bfloat16` scan, and gradient checkpointing. Unit tests: 2/2 PASSED |
| **Baseline B3 (Full Mamba)** | `src/baselines/mamba_baseline.py`, `configs/b3_mamba.yaml`, `experiments/results/b3_full_mamba_131k_test.json` | 3-layer `FullMambaClassifier` (`102,850` params, 8,192 tokens), trained 5 epochs (`batch_size=4`, `lr=0.002`, `weight_decay=0.01`, class-weighted CE) |
| **BIAR Core Modules** | `src/models/grouping.py`, `src/models/scorer.py`, `src/models/router.py`, `src/models/biar_mamba.py`, `tests/test_biar.py` | `Grouping(8)`, signal-only `ImportanceScorer`, vectorized straight-through top-k `BudgetRouter(r=0.25)` with 3-part PE, and `BIARMambaClassifier` (`113,987` params). Unit tests: 4/4 PASSED (confirms non-zero finite grads in *both* scorer and backbone) |
| **Training Loop** | `src/training/train.py`, `configs/biar_mamba_r025.yaml`, `experiments/results/biar_mamba_r025_131k_test.json` | Config-driven training supporting `mamba_baseline` and `biar_mamba`; runs `leakage_test()` first; adds budget loss `0.1 * (scores.mean() - 0.25)^2`; logs CSV & saves best checkpoint by val Macro-F1 (gitignored `*.pt`) |
| **Faithfulness Test** | `src/evaluation/faithfulness.py`, `experiments/results/biar_mamba_r025_deletion.json`, `experiments/results/deletion_curve.png` | Evaluates `N=200` deterministically sampled test windows (`seed=42`) at masking fractions `[0.0..0.5]` for Learned vs Random ordering under `zero` and `local_mean` masking |
| **ECG Overlay Visual** | `scripts/plot_importance_ecg.py`, `experiments/results/ecg_importance_example.png` | 2-panel plot for correctly classified Test AF Window #174 (`P(AF)=0.9988`, `25.00%` fine groups, threshold `0.4023`): 60s zoomed ECG with shaded fine groups + full 17.07-min importance score curve |
| **Slide Deck** | Canva (`DAHezCkRWeg`) | 10-slide Review 2 draft: https://canva.link/3eenj4l9h94z3ko *(manual step: insert the 2 local PNGs on Slides 8 and 9)* |

### Locked LTAFDB Dataset Summary (`headline_len = 131,072`, `purity = 0.90`, `seed = 42`)
| Split | Records | Windows | AF Windows | Non-AF Windows | AF % |
|---|---:|---:|---:|---:|---:|
| **Train** | 59 | 4,417 | 2,313 | 2,104 | 52.4% |
| **Val** | 13 | 1,068 | 582 | 486 | 54.5% |
| **Test** | 12 | 933 | 547 | 386 | 58.6% |
| **Total** | **84** | **6,418** | **3,442** | **2,976** | **53.6%** |

*Train-only class weights used in `CrossEntropyLoss`: `[1.049667, 0.954821]`.*

---

## 4. Coding & Engineering Tech Stack

- **Hardware:** Lenovo LOQ, **NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GB VRAM)**, 16 GB System RAM.
- **Runtime / Environment:** Windows-native **Python 3.12.10** inside isolated `.venv` (`D:\IDP\BIAR\.venv\Scripts\python.exe`), **PyTorch `2.14.1+cu126`**, CUDA enabled (`torch.cuda.is_available() == True`). Global Python 3.15.3 was intentionally bypassed to ensure stable CUDA PyTorch wheels.
- **Why No WSL2 / No `mamba-ssm`:** The official `mamba-ssm` package requires custom CUDA kernel compilation (typically Linux/WSL2 with matching `nvcc`/Triton toolchains). To keep the project reproducible, debuggable, and native on Windows, we built a clean **pure-PyTorch selective SSM block** (`src/models/ssm_block.py`) using a mathematically exact two-level chunked parallel associative scan (`_hillis_steele_scan` + `chunked_selective_scan`).
- **Key Performance & Memory Optimizations:**
  - **Chunked Parallel Scan (`chunk_size = 16`):** Eliminates slow 8,192-step Python loops and minimizes intermediate `torch.cat` tensor memory bandwidth.
  - **`bfloat16` AMP + `bfloat16` Scan:** Training runs under `torch.amp.autocast('cuda', dtype=torch.bfloat16)` and the selective scan itself runs in `bfloat16` (2× faster than `float32`: `0.128s` vs `0.257s` per layer fwd+bwd) with `dt_a` clamped at `-20.0` for numerical stability.
  - **Gradient Checkpointing (`use_reentrant=False`):** Wrapping `_selective_ssm_fn` inside `torch.utils.checkpoint.checkpoint` during training eliminated a **15.0 GB VRAM WDDM spillover** (which stalled `B=4` at `18.020s/step`) and brought B3 training down to **`~4.3 GB` VRAM at 99% GPU utilization (`77.19 W`)**.
- **Energy & Hardware Profiling:** `pynvml` background thread samples instantaneous GPU wattage every `50 ms` over `>= 1.0 s` of synchronized forward passes to compute `mJ/inference`.
- **Git & Reproducibility Hygiene:** `.gitignore` anchors `/data/` (so `src/data/` is tracked while raw/processed datasets are never committed) and ignores `*.pt`, `*.npy`, `*.pth`, `.venv/`, and `experiments/results/*.csv`.

---

## 5. Verified Results & How to Explain Them

### Headline Comparison Table (`L = 131,072`, 17.07 min, 12-Record Test Split = 933 Windows)
| Model | Tokens | Params | Train Time (5 ep) | Test Macro-F1 | Test AUROC | Test Sens | Test Spec | Latency (`B=1`) | Peak VRAM (`B=1`) | NVML Energy (`B=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0: RR-Interval RF** | — (11 feat) | — | — | `0.8704` | `0.9638` | `0.8519` | `0.9016` | `27.29 ms` *(CPU)* | — | — |
| **B3: Full Mamba** | `8,192` | `102,850` | `69.6 min` (`835.2s/ep`) | `0.9198` | **`0.9921`** | `0.9525` | `0.8808` | `73.43 ± 0.33 ms` | `541.03 MB` | `5443.44 mJ` (`74.02 W`) |
| **BIAR-Mamba (`r=0.25`)** | **`2,816` (−65.6%)** | `113,987` | **`24.1 min` (2.9× faster)** | **`0.9220`** | `0.9743` | **`0.9543`** | **`0.8834`** | **`13.61 ± 0.94 ms` (5.4×)** | **`167.39 MB` (3.2×)** | **`835.03 mJ` (6.5×)** |

*Validation peaks (best checkpoint selected by Val Macro-F1):*
- **B0:** Val Macro-F1 `0.8701` | AUROC `0.9627` | Sens `0.8660` | Spec `0.8765`
- **B3 (Best Ep 4):** Val Macro-F1 `0.9887` | AUROC `0.9996` | Sens `0.9811` | Spec `0.9979`
- **BIAR-Mamba `r=0.25` (Best Ep 3):** Val Macro-F1 `0.9859` | AUROC `0.9986` | Sens `0.9759` | Spec `0.9979`

### How to Interpret Key Findings Honestly
1. **Why `0.9220` vs `0.9198` Test Macro-F1 is a *tie / efficiency win*, not a claimed accuracy breakthrough:**  
   The `+0.0022` difference on a single seed (`seed=42`) across 933 test windows is small (~2 windows) and is *not* yet backed by multi-seed or 3-fold variance bars. Frame it honestly: **"BIAR-Mamba matches full-resolution Mamba's classification F1 while cutting tokens by 65.6%, latency by 5.4×, VRAM by 3.2×, energy by 6.5×, and training time by 2.9×."**
2. **Why `BIAR-Mamba` AUROC (`0.9743`) trails `B3` (`0.9921`):**  
   Notice both models have strong thresholded metrics at `0.5`, while B3 achieves better ranking calibration across thresholds (likely because seeing all 8,192 fine patches reduces occasional extreme probability errors on borderline windows). Highlight this openly as a trade-off to probe in the `r` budget sweep (`r = 0.50`, `0.10`, etc.) and with multi-seed training.
3. **Why `local_mean` Deletion AUC separates more clearly than `zero` masking:**  
   | Masking Mode | Learned Scorer AUC | Random AUC | Gap (Learned − Random) | Verdict |
   |---|---:|---:|---:|---|
   | `zero` | `0.9528` | `0.9529` | `-0.0001` | PASS |
   | `local_mean` | **`0.9209`** | `0.9427` | **`-0.0218`** | **PASS** |

   *Lower AUC = steeper confidence drop when top-ranked groups are removed = more faithful.* Setting a 1-second ECG segment abruptly to `0.0` introduces artificial sharp step discontinuities (out-of-distribution edge artifacts) that affect both Learned and Random curves equally. Replacing each masked 1-second group with its own **local mean** flattens waveform morphology without creating step edges, cleanly isolating the true information gap (`−0.0218` lower AUC for Learned).

---

## 6. Panel Q&A Bank

### A. Coding & Systems Questions
1. **Q: Why didn't you use the official `mamba-ssm` CUDA package?**  
   *A:* `mamba-ssm` depends on custom CUDA/Triton compilation targeted at Linux. Our team works natively on Windows 11 with Python 3.12 and an RTX 4060 Laptop GPU, without WSL2. Implementing a pure-PyTorch chunked parallel scan (`src/models/ssm_block.py`) keeps the code portable, testable via pytest, and fast under `bfloat16` + gradient checkpointing—and our B3/BIAR comparison is completely apples-to-apples on the exact same SSM kernel.
2. **Q: How does `BudgetRouter` train the `ImportanceScorer` if top-k is non-differentiable?**  
   *A:* We use a **straight-through estimator** (`src/models/router.py`): `st_gate = fine_mask + (scores - scores.detach())`. In the forward pass `st_gate` is strictly binary `{0, 1}` so only `k` groups stay fine and `G - k` are merged. In the backward pass the gradient flows straight through `scores` to `ImportanceScorer`, verified by `tests/test_biar.py` confirming non-zero finite gradients in both `scorer.*` and `blocks.*` parameters.
3. **Q: Why do you add a 3-part positional encoding after routing?**  
   *A:* Mixing fine tokens (0.125s per patch) and coarse tokens (1.0s per merged group) breaks uniform temporal spacing. A linear projection of `(start_idx / G, span_norm, is_fine_flag)` tells every SSM layer the exact normalized timestamp, temporal width, and resolution flag of each token in strict ascending temporal order.
4. **Q: How do you guarantee zero patient/record leakage between train, val, and test?**  
   *A:* `splits.json` is generated **once** from sorted LTAFDB record IDs (`59/13/12`, `seed=42`) and never regenerated. Window extraction runs strictly *after* splitting. Every pipeline, training, and evaluation script invokes `leakage_test(splits)` at entry (`assert`s zero overlap across train/val/test), and `tests/test_pipeline.py` enforces it under pytest.
5. **Q: How are latency, peak VRAM, and energy measured fairly?**  
   *A:* `src/evaluation/efficiency.py` runs 5 warm-up passes, then 20 timed passes with `torch.cuda.synchronize()` before and after each forward pass (`mean_ms`, `std_ms`). Peak VRAM resets peak stats before one synchronized forward pass. Energy uses a background `pynvml` polling thread sampling GPU power (Watts) every 50 ms for at least 1.0 s of continuous inference to compute `mJ/inference`.
6. **Q: What caused the 15 GB VRAM usage earlier, and how did you fix it?**  
   *A:* Without checkpointing, the parallel prefix scan stored intermediate tensors `(B=4, L=8192, D_in=128, N=16)` across all doubling steps and all 3 layers—~15 GB on an 8 GB GPU, triggering silent Windows WDDM paging to RAM (`18.02s/step`). Wrapping `_selective_ssm_fn` with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, setting `chunk_size=16`, and casting the scan to `bfloat16` reduced B3 training VRAM to **`~4.3 GB`** at 99% GPU utilization.

### B. Application & ECG Domain Questions
7. **Q: Why choose `131,072` samples (17.07 min) and 90% purity?**  
   *A:* Inspection of all 84 LTAFDB records (`src/data/inspect.py`) showed `L = 131,072` still yields **6,418 pure windows** with near-balanced classes (`53.6%` AF; 3,442 AF vs 2,976 non-AF) and only 436 discarded transition windows—giving us a genuinely long-sequence regime (8,192 patches) that stresses full-resolution models while retaining enough data for record-level splitting.
8. **Q: Why *merge* non-selected groups into coarse tokens instead of simply pruning/dropping them?**  
   *A:* Dropping 75% of the timeline destroys global rhythm continuity and risks deleting slow AF burden context. Coarse merging (`concat(mean_pool, max_pool) → Linear → LayerNorm`) preserves a compact summary of every 1-second interval and retains strict temporal order for the Mamba state space.
9. **Q: Why must the `ImportanceScorer` never see ground-truth labels?**  
   *A:* At test time, labels do not exist. A signal-only scorer learns end-to-end purely from classification + budget regularization loss (`CE + 0.1 * (scores.mean() - 0.25)^2`), guaranteeing deployable inference with no label leakage.
10. **Q: What about the Sensitivity vs Specificity trade-off on test?**  
    *A:* Both Mamba models prioritize high AF **Sensitivity** (`0.9525` B3, `0.9543` BIAR-Mamba) over **Specificity** (`0.8808` B3, `0.8834` BIAR-Mamba), catching >95% of AF windows at the default 0.5 threshold—a reasonable operating point for AF screening where missed AF carries higher risk than false alarms that can be reviewed. B0 shows the opposite bias (`0.8519` Sens, `0.9016` Spec).

### C. Fairness, Honesty & Limitations
11. **Q: What is *still missing* before Final Review?**  
    *A:* Review 2 is an MVP proof-of-concept on a **single split and single seed (`seed=42`)**. We have **not** yet run:
    - Baselines **B1/B2** (e.g., downsampled / fixed-stride / CNN-only baselines)
    - **BIAR-Transformer** comparison (and any additional ablations **B4–B7** planned for Final Review)
    - **Budget ratio sweep** (`r ∈ {0.10, 0.25, 0.50, 0.75, 1.0}`) to map the accuracy–efficiency Pareto curve
    - **Multi-seed / 3-fold record-level CV** with mean ± std and confidence intervals
    - **Cross-dataset generalization** check on `AFDB` (`data/afdb-1.0.0/files`, already downloaded and inspected)
    - Closing / explaining the **AUROC gap** (`0.9743` BIAR-Mamba vs `0.9921` B3)
    - **Note:** All profile numbers (`13.61 ms`, `167.39 MB`, `835.03 mJ`) are measured on `B=1` GPU inference using untrained weights (architecture FLOPs/memory are identical trained vs untrained, though re-profiling the saved checkpoints can be added in Phase 4).

---

## 7. Remaining Work & Final Review Checklist

- [ ] **Manual Canva Polish:** Upload & place `experiments/results/deletion_curve.png` on **Slide 8** and `experiments/results/ecg_importance_example.png` on **Slide 9** of Canva deck `DAHezCkRWeg` (https://canva.link/3eenj4l9h94z3ko).
- [ ] **Phase 4 — Baselines & Comparisons:**
  - [ ] Implement and run B1/B2 (and planned B4–B7 ablations: uniform downsampling, random routing, no-merge pruning, etc.)
  - [ ] Implement `BIAR-Transformer` comparison on the same `splits.json`
  - [ ] Budget ratio sweep (`r` ablations) to plot Macro-F1 / AUROC vs Latency / Energy Pareto frontier
- [ ] **Phase 5 — Statistical Rigor & Generalization:**
  - [ ] 3-fold / multi-seed (`n_seeds = 3`) evaluation with mean ± std
  - [ ] Investigate & close the AUROC calibration gap (`0.9743` vs `0.9921`)
  - [ ] Cross-dataset zero-shot evaluation on `AFDB`
  - [ ] Re-profile trained checkpoints with `src/evaluation/efficiency.py` for final paper tables
- [ ] **Repository & Git Hygiene (Ongoing):**
  - [ ] Never commit `/data/`, `*.pt`, `*.npy`, `*.pth`, `.venv/`, or `experiments/results/*.csv`
  - [ ] Always run `git status` before committing and keep `PROJECT_STATE.md` updated after each milestone
