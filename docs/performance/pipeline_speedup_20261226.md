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
repeated with the corrected code and still matches the baseline. So does the ten-session real-data run,
which was repeated with the merged code (543 s to 175 s). The timings above predate the correction,
which adds about 0.05 s per pair.

`tests/test_registration_kernels.py` checks the new kernels against scikit-image and SciPy with exact
equality, including samples at half-voxel boundaries, so running the test suite repeats that check for
the installed library versions.

## GPU

The TV-L1 inner loop was prototyped in PyTorch and gave bit-identical flow on Apple's GPU, at about
0.19 s per warp against 0.31 s for the new CPU version. Each worker process would first have to import
PyTorch (5 s in this test) and start the GPU, which uses up most of what a run of this size would
save. No GPU path was added. It has not been measured on an NVIDIA card.

## Second round: reuse and overlapping stages

**Baseline revision:** `ad5787f` (`master` with everything above)

| Change | Where |
|---|---|
| Finished session pairs and ROI features are saved and reused by later runs | `matching/result_cache.py` |
| QC figures and quick plots are drawn in the background while later stages run | `BackgroundTask` in `core/parallel_tasks.py` |
| Extraction tables are written in parallel | `core/run_daywise_matched_roi_pipeline.py` |
| Image stacks for ranked views are read in parallel | `plotting/run_matched_roi_quick_view.py` |
| Per-track summaries work on arrays instead of one small table per track | `core/roi_log_ratio_analysis.py` |

Background stages need more than one worker; with one worker, stages still run in turn.

Full master-pipeline wall time in seconds, for the five synthetic sessions (seven pairs) with 8 workers:

| Run | Pairs calculated | Total |
|---|---:|---:|
| Baseline | 7 | 37.3 |
| First run | 7 | 28.7 |
| One session added to a four-session run | 2 | 22.5 |
| Same sessions again | 0 | 13.6 |

A new session adds at most two pairs, however many sessions there already are, so longer series gain
more from reuse than this example.

All 326 files of each new run were compared with the baseline, with 3 and 8 workers, with an empty, a
partly filled and a full cache. The only differences were elapsed times, timestamps, versions, worker
counts, the number of stack reads in the QC profile, and the new cache entries in the logs. The array
versions of the per-track summaries were also compared with the earlier code on 120 random tables.

An entry is found by the hashes of its input files, its settings, the matching source files and the
package versions, so a change in any of them leads to a new calculation. Pairs for which a red image
could not be read, or a registration step failed with an error, are not saved. Entries hold arrays and
JSON, not pickles. Cached pairs take about 12 to 18 MB each here, and old entries are not removed.

Peak memory was 6.4 GB for the baseline run and 4.2 GB for a run that reused every pair and overlapped
its later stages.

**Real data.** The same ten-session run on the workstation, again with 8 workers, took 175 s with the
baseline code:

| Run | Pairs calculated | Total |
|---|---:|---:|
| First run | 17 | 119 |
| One session added to a nine-session run | 2 | 96 |
| Same sessions again | 0 | 83 |

All result tables, transforms and figures matched the baseline, apart from output paths and elapsed
times. A damaged entry and a changed input file were also tested: the affected pairs were calculated
again, with the same results.

## Limits

- Except for the real-data runs, all measurements use synthetic data on an Apple M5 laptop with local
  storage. Times on another computer, and with slower disks, will differ.
- Plan for about 1 GB of memory per worker process at 41 × 768 × 1536 voxels, plus 1.3 GB for the main process.
