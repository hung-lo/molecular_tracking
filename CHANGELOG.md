# Changelog

## Unreleased

- Added policy-aware daywise and graph matching support.
- Added automatic QC integration for matching runs.
- Added elapsed-day downstream analysis support.
- Added canonical empty schemas for matcher outputs.
- Added a cell-by-cell comparison of two label masks (`segmentation/mask_comparison.py`).
- Added `tools/compare_cellpose_models.py` to compare Cellpose models by time, GPU memory, masks and matching between sessions.
- The current Cellpose notebooks pass `batch_size=32` for 3D segmentation.
- Added documentation for the daywise and graph workflows.
- Added additive Fucci color-state postprocessing with Dead-derived modal residual scaling, trajectories, PCA, and state-entry events.
- Follow-up: native-population occupancy, portable moved-run validation, ECLIPSE naming, and protected overwrite paths.
