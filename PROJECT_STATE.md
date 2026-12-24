# PROJECT_STATE.md

- **Repo:** https://github.com/KRY-8xn/BIAR.git
- **Local path:** `D:\IDP\BIAR`
- **Goal:** BIAR long-ECG AF classification (Mamba primary, Transformer comparison)
- **Phase:** Phase 1 (Setup & Data Inspection)
- **Completed:** Repo scaffold, `.gitignore`, `README.md`, `configs/data.yaml`, `requirements.txt`, `AGENTS.md`, `scripts/check_env.py`
- **Pending:** Data inspection, leakage-free pipeline, baselines B0-B3, BIAR-Mamba
- **Hardware notes:** Lenovo LOQ, RTX 4060 8GB, 16GB RAM (Windows-native). Global `python` is 3.15.3; Python 3.11/3.12 (`py -0p`), `uv`, and `conda` not found, so `.venv` and CUDA PyTorch install are pending Python 3.11/3.12 installation. Verified data paths in `configs/data.yaml`: `data/ltafdb-1.0.0/files` (84 `.dat`, 84 `.hea`, 84 `.atr`) and `data/afdb-1.0.0/files` (23 `.dat`, 25 `.hea`, 25 `.atr` + 25 `.atr` in `old/`).
