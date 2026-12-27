# Changelog

## Unreleased

- Matching results change: a clearly better image alignment is no longer rejected because it disagrees with strong matches from a much worse mask-only alignment. Session pairs that fell back to `legacy` for that reason now use the image alignment (`image_registration_v3`).
- Added policy-aware daywise and graph matching support.
- Added automatic QC integration for matching runs.
- Added elapsed-day downstream analysis support.
- Added canonical empty schemas for matcher outputs.
- Added documentation for the daywise and graph workflows.
- Added additive Fucci color-state postprocessing with Dead-derived modal residual scaling, trajectories, PCA, and state-entry events.
- Follow-up: native-population occupancy, portable moved-run validation, ECLIPSE naming, and protected overwrite paths.
