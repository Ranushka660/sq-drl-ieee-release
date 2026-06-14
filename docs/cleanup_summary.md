# Cleanup Summary

## Files Moved

- Raw data moved from `dataset/` to `data/raw/`.
- Processed data moved from `processed-dataset/` to `data/processed/`.
- FP32 ONNX model moved to `models/fp32/`.
- INT8 ONNX model moved to `models/int8/`.
- SB3 checkpoints and training logs moved to `models/checkpoints/`.
- Paper drafts and IEEE documents moved to `docs/papers/ieee_access/`.
- Reports and paper support documents moved to `docs/reports/`, `docs/reviews/`, and `docs/references/`.
- Figures moved to `results/figures/`.
- Tables moved to `results/tables/`.
- Statistical/evaluation CSV/JSON outputs moved to `results/statistics/`.
- Edge validation CSV/config outputs moved to `results/edge_validation/`.
- Active executable scripts moved to `scripts/`.

## Files Archived

- Conversation logs moved to `archive/logs/`.
- Legacy/superseded scripts moved to `archive/legacy_scripts/`.
- One-off paper formatting/reviewer utilities moved to `archive/experimental_scripts/`.
- Temporary cleanup helper scripts moved to `archive/experimental_scripts/` after use.
- Local editor/assistant settings and temporary markers moved to `archive/temp/`.
- Repository ZIP backup moved to `archive/backups/`.

## Files Deleted

- `__pycache__/` directories outside `venv/` were removed.
- Empty legacy data directories were removed after their contents were moved.

## Duplicate Files Removed

- The root-level `microgrid_env.py` compatibility wrapper was archived so the only active environment implementation is `sq_drl/env/microgrid_env.py`.
- Legacy evaluation/training scripts were archived so active workflows are centralized in `scripts/` and `sq_drl/`.

## Import And Path Fixes

- Updated config paths to `data/raw`, `data/processed`, `models/checkpoints`, `models/fp32`, and `models/int8`.
- Updated active scripts to insert the project root into `sys.path` when run as `python scripts/<name>.py`.
- Updated active evaluation outputs to write under `results/statistics`, `results/tables`, `results/figures`, and `results/edge_validation`.
- Updated README and data documentation commands to use the new `scripts/` paths.

Detailed generated move log: `docs/cleanup_move_log.md`.
