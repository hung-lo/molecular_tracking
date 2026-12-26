# Daywise ROI Matching Algorithm

This repository's baseline daywise matcher uses an affine-overlap pipeline.
It estimates a coarse shift from binary occupancy, fits a restricted B-to-A transform,
constructs a shared candidate table, and then solves independent `high` and `balanced`
one-to-one assignments.

## Key points

- The matcher is deterministic.
- `high` and `balanced` are separate assignments.
- `graph` is an experimental refinement that builds on the baseline output.
- The matcher consumes daily masks and writes pairwise, track, cycle, and summary CSV files.

## Public output families

- `session_manifest_resolved.csv`
- `roi_features.csv`
- `pairwise_summary.csv`
- `pairwise_transforms.csv`
- `pairwise_matches_high.csv`
- `pairwise_matches_balanced.csv`
- `tracks_high.csv`
- `tracks_balanced.csv`
- `track_edges_high.csv`
- `track_edges_balanced.csv`
- `cycle_consistency_high.csv`
- `cycle_consistency_balanced.csv`
- `cycle_edge_checks_high.csv`
- `cycle_edge_checks_balanced.csv`
- `track_length_summary.csv`

See `README.md` for the CLI commands.

## Image registration and fallback

Production runners default to `image_affine_local`, using red-channel anatomy for
geometry while leaving native masks, fluorescence measurements, thresholds, and
nearest-neighbor mask resampling unchanged:

```bash
.venv/bin/python matching/run_daywise_graph_matching.py \
  --manifest path/to/session_manifest.csv \
  --output-dir path/to/output \
  --registration-mode image_affine_local \
  --registration-smoothing-um 15
```

`legacy`, `image_affine`, and `image_affine_local` are supported. Expected missing,
unreadable, incompatible, or failed red-image/registration/QC inputs fall back in
order from local to affine to legacy; unexpected programming errors still surface.
The selected stage and machine-readable reason are recorded in
`pairwise_registration_qc.csv` and `pairwise_registration_identity_conflicts.csv`.
Tracks with a fallback edge are marked `review_required`, except when the only reason
is `local_field_has_no_meaningful_image_gain`: the affine transform passed QC and the
local field simply did not improve on it. The reason is still recorded on the edge.
Selected image transforms are stored under `registration_transforms/`. Registration
mode, smoothing, red-image hashes, and the image-registration algorithm version
participate in the run fingerprint, so stale image-registration outputs cannot be
resumed silently. Cycle identity evidence is only taken from supporting stages whose
transform/deformation QC passed; identity auditing remains separate from that QC.
Use `--registration-mode legacy` for the explicit mask-only escape hatch.

The master runner accepts the same `--registration-mode` and
`--registration-smoothing-um` options. Its default run names include the selected
non-legacy mode; explicit legacy runs retain the legacy name.
