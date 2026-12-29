# Daywise Pipeline

The daywise workflow is:

1. build a manifest of daily masks and daily registered images;
2. run `matching/run_daywise_roi_matching.py` or `matching/run_daywise_graph_matching.py`;
3. run `core/run_daywise_matched_roi_pipeline.py` to extract ROI intensities;
4. run `plotting/run_weekly_matched_output_quick_plots.py` for quick inspection.

## Timing fields

- `session_index` is the zero-based manifest order.
- `acquisition_date` is the actual acquisition date.
- `elapsed_days` is calendar days since the first required session.

## Completeness fields

- `matched_roi_day_table_all.csv` includes every ROI-session row for the chosen policy.
- `matched_roi_day_table_complete.csv` includes only structurally and intensity-complete tracks.

The pipeline separates missing segmentation from failed intensity extraction.

## Normalization and trajectories

Session normalization uses signal-valid native ROIs after a conservative, session-local Green artifact rule (a value is excluded only when its modified z-score is above 10 and it is above Q3 + 30×IQR). Raw measurements remain unchanged; the OLS-with-intercept fit is saved once per session and applied unchanged to complete and partial track observations. Fit inclusion/exclusion counts and the rule are stored in the fit summary.

Canonical biological outputs use the post-cycle-QC `primary_final_tracks.csv` population. When no track is complete, the population plots show all observed ROIs instead and say so in their title; when complete tracks exist but none passed QC, they stay empty. `primary_final_strict_tracks.csv` is the review-free subset; broader complete-track tables remain sensitivity/QC outputs. `policy_status.csv` distinguishes policies that were not requested from policies evaluated with zero tracks.

Trajectory eligibility is a downstream identity/coverage criterion and does not influence the session normalization fit. Its defaults require two usable sessions, with no fraction, internal-gap, first-session, or last-session requirement. Only required sessions count for these criteria; optional sessions are neither gaps nor ends.

Standard PCA complete-case matrices are centered across the actual PCA cell population. Partial-track matrices preserve `NaN` and are not imputed or variance-scaled automatically.

Cross-laser 920/1050 correspondence is a validation layer and is not required for inclusion in the primary 1050 longitudinal trajectory analysis.

Project-mode master runs also write `acquisition_settings_by_session.csv` and `acquisition_settings_qc.json` for the selected sessions. Changes warn by default; `--require-acquisition-settings-consistent` stops before matching when a required numeric setting changes. Resume reuses extraction only when all required outputs exist and its `run_log.json` shows current normalization provenance, the same extraction settings, session manifest, matched tracks and ROI volumes, and the same content of every mask, red and green file; otherwise it extracts again and logs what changed. Extractions from before analysis version 0.3.4 are redone once. If a matching table, a saved transform, or part of the registration QC is missing, resume matches again and logs what was missing. A refused resume leaves the earlier run unchanged. `--overwrite` checks the settings and every selected mask and image path before it deletes the existing run, and only deletes a folder that this pipeline wrote and that holds none of its inputs. Both options still reuse unchanged session pairs from `matching_cache`; add `--no-match-cache` to calculate them again. With more than one worker, matching QC finishes after extraction, so `--require-qc-success` stops the run at the end instead of before extraction.
