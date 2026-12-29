# Changelog

## Unreleased

- Matching results change: the local image alignment is now tried when the affine step before it only lost matches. It used to be skipped, so those session pairs fell back to `legacy` even if the local alignment would have passed every check (`image_registration_v4`).
- Matching results change: the coarse depth shift now compares the 3D ROI layout instead of the number of ROIs per plane, which could pick an impossible shift and leave a session pair almost unmatched (`affine_overlap_v2`; also used by the cross-laser mapper).
- Matching results change: a clearly better image alignment is no longer rejected because it disagrees with strong matches from a much worse mask-only alignment. Session pairs that fell back to `legacy` for that reason now use the image alignment (`image_registration_v3`).
- Fixed `--resume` keeping old intensities after a red, green or mask file changed, and reusing a matching folder with missing files. Extractions from before this change are redone once, and saved session pairs are calculated again once; matching results stay the same.
- Fixed the Fucci tools rejecting every extraction since analysis version 0.3.2.
- Fucci `--overwrite` only replaces an earlier output of the same tool. It could delete `matching/` or any other folder it was pointed at.
- Fucci state analysis stops when a source table changed after scoring, and ignores observations that failed signal QC when it looks for events.
- Fucci event results can change if segmentation QC limits are set: events now skip observations that failed geometry QC, as trajectories and PCA already did.
- Fucci state analysis skips PCA with a warning when no track is complete. It used to stop there, without any event results.
- A Fucci session with too few ROIs is left empty with a reason instead of stopping the whole run. The Dead reference still requires every session.
- Moved or copied runs find their own saved image transforms. The local segmentation rescue now uses these instead of the reduced CSV values.
- `pairwise_registration_qc.csv` marks accepted image alignments whose changed matches deserve a review. `pairwise_summary.csv` no longer shows the mask-only residual next to an image alignment.
- Fucci event-triggered curves change: each curve now averages all events at the same number of days (or sessions) from the entry. It used to split them by both at once, so with uneven imaging days one day could appear several times with few events each. The average by session is saved beside it as `*_event_summary_by_session.csv`.
- Fucci tools accept session IDs that are only digits, such as `20260511`. State analysis used to find no usable score for them.
- Fucci tools accept runs with optional sessions, which are not scored, and stop when a required session has no ROIs. The Dead reference also refuses the same mouse and session twice.
- Fixed the Fucci comparison tool, which stopped with `KeyError: session_index` for every real color-state output.
- Trajectory eligibility can change if you have optional sessions: they no longer count as gaps or as the first or last session.
- Extraction with several matching policies keeps tracks with the same `track_uid` apart in the eligibility and sign-change tables.
- Extraction stops when a mask changed after matching. ROI/days whose two channels are both empty stay in the day table.
- Plots no longer show or rank rejected tracks when every complete track failed QC. They still use all observed ROIs, and say so, when no track is complete.
- `--resume` also checks the ROI volumes, the session manifest, every table the extraction recorded, and the image-alignment QC. It leaves the earlier run unchanged when it is refused, and can start a new run with `--sessions`. Extractions from before version 0.3.4 are redone once.
- Master `--overwrite` only replaces an earlier run, never a folder with the images, masks or manifest, and checks all settings first. The cross-laser tool also only replaces its own runs.
- Fucci state analysis, comparison and reference, endpoint evaluation and stitching keep the earlier results, including manual labels, until the new ones are ready.
- Matching with `--overwrite` removes the graph and candidate tables of the earlier matching.
- Files reached through a link are no longer deleted when an extraction or weekly product is replaced.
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
