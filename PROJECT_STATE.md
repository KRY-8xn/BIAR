# PROJECT_STATE.md

- **Repo:** https://github.com/KRY-8xn/BIAR.git
- **Local path:** `D:\IDP\BIAR`
- **Goal:** BIAR long-ECG AF classification (Mamba primary, Transformer comparison)
- **Phase:** Phase 2 (Data Pipeline Complete -> Ready for Baselines B0-B3)
- **Completed:** Repo scaffold, `.gitignore` (anchored `/data/`), `README.md`, `configs/data.yaml` (`headline_len=131072` locked), `requirements.txt`, `AGENTS.md`, `scripts/check_env.py`, `src/data/inspect.py`, `src/data/pipeline.py`, `src/data/dataset.py`, `tests/test_pipeline.py`, `data/processed/splits.json`, `data/processed/windows_131072/`
- **Pending:** Baselines B0-B3, BIAR-Mamba, BIAR-Transformer comparison, evaluation/reporting
- **Hardware notes:** Lenovo LOQ, NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GB VRAM), 16GB RAM (Windows-native). Verified `.venv` at `D:\IDP\BIAR\.venv\Scripts\python.exe` (Python 3.12.10), PyTorch `2.14.1+cu126`, CUDA available: `True`, NVML Power: `1.37 W` (idle). All required packages installed (`wfdb 6.3.0`, `scipy 1.18.1`, `sklearn 1.10.0`, `yaml 6.0.5`, `tqdm 4.70.2`, `pynvml`, `matplotlib`, `pandas`, `pytest`). Verified data paths in `configs/data.yaml`: `data/ltafdb-1.0.0/files` (84 `.dat`, 84 `.hea`, 84 `.atr`) and `data/afdb-1.0.0/files` (23 `.dat`, 25 `.hea`, 25 `.atr` + 25 `.atr` in `old/`).
- **LTAFDB inspection (84/84 records parsed, 0 failed, fs=128 Hz, purity=0.90):**
  - Rhythms (min): `(AFIB` 61853.59, `(N` 49712.89, `(SBR` 3334.86, `(AB` 579.51, `(B` 280.20, `(SVTA` 199.60, `(T` 102.63, `(VT` 24.29, `(IVR` 7.73, unlabeled 1540.70 (total 117636.00 min)
  - Window counts (Eligible / AF / Non-AF / AF% / Discarded): `L=4096` (32.0s): 212617 / 113064 / 99553 / 53.2% / 7919; `L=16384` (2.13m): 52672 / 28101 / 24571 / 53.4% / 2442; `L=65536` (8.53m): 12942 / 6926 / 6016 / 53.5% / 796; `L=131072` (17.07m): 6418 / 3442 / 2976 / 53.6% / 436.
- **Locked dataset (`headline_len=131072`, `seed=42`, `data/processed/splits.json`, float16 saved):**
  - `train`: 59 records | 4,417 windows | AF=2,313 (52.4%) | Non-AF=2,104
  - `val`: 13 records | 1,068 windows | AF=582 (54.5%) | Non-AF=486
  - `test`: 12 records | 933 windows | AF=547 (58.6%) | Non-AF=386
  - `class_weights` (train only): `[1.049667, 0.954821]`
  - `pytest tests/test_pipeline.py`: 3/3 PASSED (batch load time 0.0180s)
