# Whole-pipeline speedup

**Date:** 2026-12-26
**Baseline revision:** `861b15f` (`master`)
**Scope:** make every stage of `core/run_daywise_master_pipeline.py` faster without changing any result.

## What changed

| Stage | Cause of the cost | Change |
|---|---|---|
| Affine matching | scikit-image's TV-L1 flow allocated several full volumes per iteration | `matching/registration_kernels.py` repeats the same arithmetic in the same order, in small slabs with reused buffers |
| Affine matching | The displacement field was interpolated separately for every voxel when warping the mask | Interpolation weights are computed per axis, because the displacement grid is axis-aligned |
| Affine matching | The red image was loaded and filtered again for each pair | Red images are prepared once per session |
| Extraction | Each track scanned the whole observations table, so time grew with tracks × rows | Rows are indexed by track once |
| Extraction | Every session's intensities were measured twice, over all voxels | Measured once, over ROI voxels only |
| Ranked views | Each track scanned the raw table and wrote values one by one | Rows are indexed by track once |
| Matching QC | Stacks were reloaded for every pair | A stack stays loaded while a later pair in the same batch needs it |

`--pair-workers` now also sets the number of processes for per-session preparation, QC figures,
intensity measurement, label propagation and ranked views. Before, it only applied to session pairs.
The default is still 1.

## Timings

Full master-pipeline wall time in seconds, on synthetic sessions with about 7,000 ROIs in
41 × 768 × 1536 stacks. Baseline and new code used the same data and number of workers.

| Stage | 5 sessions, 3 workers: before | after | 10 sessions, 8 workers: before | after |
|---|---:|---:|---:|---:|
| Affine matching | 83.8 | 30.4 | 103.7 | 46.9 |
| Extraction | 45.0 | 4.9 | 150.5 | 7.3 |
| Ranked ROI views | 25.1 | 4.9 | 62.3 | 1.0 |
| Matching QC | 11.4 | 6.4 | 23.4 | 9.9 |
| Label propagation | 3.1 | 2.2 | 4.8 | 2.7 |
| Graph matching | 3.0 | 2.6 | 4.7 | 4.3 |
| Quick plots | 3.5 | 3.5 | 1.3 | 1.4 |
| **Total** | **176.1** | **56.1** | **353.2** | **75.9** |

The affine calculation for one pair, run alone, went from about 26 s to 6 s. With eight pairs running
at once the gain is smaller, because they compete for memory bandwidth.

## Output equivalence

**Synthetic data.** Every file of both runs was compared with the baseline: CSV files byte by byte,
transforms array by array and figures pixel by pixel, using the same Matplotlib backend. The only
differences were elapsed times (including the `elapsed_sec` column and its histogram in the three
`pairwise_summary_*.png` figures), timestamps, run names, worker counts and code versions.

**Real data.** A ten-session run on a workstation, with 8 workers for both versions, was 3.1 times as
fast as the baseline (543 s to 176 s). Transforms, tracks, accepted graph edges and extraction tables
were identical. Two candidate pairs had slightly different overlap scores, by at most 0.001 in Dice.

The cause was a rounding step missing from the first version of `warp_labels` (`0444ba2`).
`scipy.ndimage.map_coordinates` returns float32 for a float32 displacement field, while the new code
kept full precision, so a sample next to a half-voxel boundary could read the neighboring voxel. The
synthetic comparison missed it because a one-voxel shift rarely changes the label inside a large ROI.

`warp_labels` now rounds the same way. With a different label in every voxel, three full-size synthetic
warps (145 million voxels) differ from the baseline in 12 voxels without the rounding and in none with
it. The same correction removed both differences on the real masks. The five-session synthetic run was
repeated with the corrected code and still matches the baseline; the full real-data run was not. The
timings above predate the correction, which adds about 0.05 s per pair.

`tests/test_registration_kernels.py` checks the new kernels against scikit-image and SciPy with exact
equality, including samples at half-voxel boundaries, so running the test suite repeats that check for
the installed library versions.

## GPU

The TV-L1 inner loop was prototyped in PyTorch and gave bit-identical flow on Apple's GPU, at about
0.19 s per warp against 0.31 s for the new CPU version. Each worker process would first have to import
PyTorch (5 s in this test) and start the GPU, which uses up most of what a run of this size would
save. No GPU path was added. It has not been measured on an NVIDIA card.

## Limits

- Except for the real-data run, all measurements use synthetic data on an Apple M5 laptop with local
  storage. Times on another computer, and with slower disks, will differ.
- Plan for about 1 GB of memory per worker process at 41 × 768 × 1536 voxels, plus 1.3 GB for the main process.
