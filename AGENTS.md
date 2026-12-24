# AGENTS.md — Standing Rules for BIAR

- **Environment:** Windows-native Python. Do NOT use WSL2 or assume `mamba-ssm` compiles; use a clean pure-PyTorch SSM/Mamba wrapper for development.
- **Leakage rules (never violate):** `splits.json` is generated ONCE from record IDs and never regenerated; window extraction happens strictly AFTER splitting; `leakage_test()` must run before training.
- **Git rule:** NEVER commit `data/`, `*.pt`, `*.npy`, or `*.pth`. Always check `git status` before committing.
- **Token hygiene:** Only read files explicitly requested in the prompt plus `PROJECT_STATE.md`. Never scan the whole repo.
- **State tracking:** Always update `PROJECT_STATE.md` at the end of each task with completed files and current status.
