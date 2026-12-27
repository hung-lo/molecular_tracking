# Changelog

## Unreleased

- Matching results change: the local image alignment is now tried when the affine step before it only lost matches. It used to be skipped, so those session pairs fell back to `legacy` even if the local alignment would have passed every check (`image_registration_v4`).
- Matching results change: the coarse depth shift now compares the 3D ROI layout instead of the number of ROIs per plane, which could pick an impossible shift and leave a session pair almost unmatched (`affine_overlap_v2`; also used by the cross-laser mapper).
- Matching results change: a clearly better image alignment is no longer rejected because it disagrees with strong matches from a much worse mask-only alignment. Session pairs that fell back to `legacy` for that reason now use the image alignment (`image_registration_v3`).
- Added policy-aware daywise and graph matching support.
- Added automatic QC integration for matching runs.
- Added elapsed-day downstream analysis support.
- Added canonical empty schemas for matcher outputs.
- Added a cell-by-cell comparison of two label masks (`segmentation/mask_comparison.py`).
- Added `tools/compare_cellpose_models.py` to compare Cellpose models by time, GPU memory, masks and matching between sessions. It reuses a finished run only while its mask is unchanged, and does not mix runs of different Cellpose, PyTorch, GPU or model files.
- The current Cellpose notebooks pass `batch_size=32` for 3D segmentation.
- Added documentation for the daywise and graph workflows.
- Added additive Fucci color-state postprocessing with Dead-derived modal residual scaling, trajectories, PCA, and state-entry events.
- Follow-up: native-population occupancy, portable moved-run validation, ECLIPSE naming, and protected overwrite paths.
