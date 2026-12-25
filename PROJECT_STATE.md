# PROJECT_STATE.md

- **Repo:** https://github.com/KRY-8xn/BIAR.git
- **Local path:** `D:\IDP\BIAR`
- **Goal:** BIAR long-ECG AF classification (Mamba primary, Transformer comparison)
- **Phase:** Phase 1 (Setup & Data Inspection)
- **Completed:** Repo scaffold, `.gitignore`, `README.md`, `configs/data.yaml`, `requirements.txt`, `AGENTS.md`, `scripts/check_env.py`, `src/data/inspect.py` (report saved to `experiments/results/ltafdb_inspect.txt`)
- **Pending:** Choose `headline_len`, leakage-free pipeline (`splits.json` + window extraction + `leakage_test()`), baselines B0-B3, BIAR-Mamba
- **Hardware notes:** Lenovo LOQ, NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GB VRAM), 16GB RAM (Windows-native). Verified `.venv` at `D:\IDP\BIAR\.venv\Scripts\python.exe` (Python 3.12.10), PyTorch `2.14.1+cu126`, CUDA available: `True`, NVML Power: `1.37 W` (idle). All required packages installed (`wfdb 6.3.0`, `scipy 1.18.1`, `sklearn 1.10.0`, `yaml 6.0.5`, `tqdm 4.70.2`, `pynvml`, `matplotlib`, `pandas`, `pytest`). Verified data paths in `configs/data.yaml`: `data/ltafdb-1.0.0/files` (84 `.dat`, 84 `.hea`, 84 `.atr`) and `data/afdb-1.0.0/files` (23 `.dat`, 25 `.hea`, 25 `.atr` + 25 `.atr` in `old/`).
- **LTAFDB inspection (84/84 records parsed, 0 failed, fs=128 Hz, purity=0.90):**
  - Rhythms (min): `(AFIB` 61853.59, `(N` 49712.89, `(SBR` 3334.86, `(AB` 579.51, `(B` 280.20, `(SVTA` 199.60, `(T` 102.63, `(VT` 24.29, `(IVR` 7.73, unlabeled 1540.70 (total 117636.00 min)
  - Window counts (Eligible / AF / Non-AF / AF% / Discarded): `L=4096` (32.0s): 212617 / 113064 / 99553 / 53.2% / 7919; `L=16384` (2.13m): 52672 / 28101 / 24571 / 53.4% / 2442; `L=65536` (8.53m): 12942 / 6926 / 6016 / 53.5% / 796; `L=131072` (17.07m): 6418 / 3442 / 2976 / 53.6% / 436. `headline_len` unchanged pending review.
