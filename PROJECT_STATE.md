# PROJECT_STATE.md

- **Repo:** https://github.com/KRY-8xn/BIAR.git
- **Local path:** `D:\IDP\BIAR`
- **Goal:** BIAR long-ECG AF classification (Mamba primary, Transformer comparison)
- **Phase:** Phase 1 (Setup & Data Inspection)
- **Completed:** Repo scaffold, `.gitignore`, `README.md`, `configs/data.yaml`, `requirements.txt`, `AGENTS.md`, `scripts/check_env.py`
- **Pending:** Data inspection, leakage-free pipeline, baselines B0-B3, BIAR-Mamba
- **Hardware notes:** Lenovo LOQ, NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GB VRAM), 16GB RAM (Windows-native). Verified `.venv` at `D:\IDP\BIAR\.venv\Scripts\python.exe` (Python 3.12.10), PyTorch `2.14.1+cu126`, CUDA available: `True`, NVML Power: `1.37 W` (idle). All required packages installed (`wfdb 6.3.0`, `scipy 1.18.1`, `sklearn 1.10.0`, `yaml 6.0.5`, `tqdm 4.70.2`, `pynvml`, `matplotlib`, `pandas`, `pytest`). Verified data paths in `configs/data.yaml`: `data/ltafdb-1.0.0/files` (84 `.dat`, 84 `.hea`, 84 `.atr`) and `data/afdb-1.0.0/files` (23 `.dat`, 25 `.hea`, 25 `.atr` + 25 `.atr` in `old/`).
