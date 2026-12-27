# Compare Cellpose models

`tools/compare_cellpose_models.py` compares the DINO models that Cellpose 4.2.1.1 offers with `cpsam_v2`
on your own stacks. It is a measurement tool: no model has been shown to be faster or better here, and
the notebooks still use `cpsam_v2`.

The two steps run in different environments and share one folder, `outputs/cellpose_models`, which Git
ignores.

## 1. Segment, in the Cellpose environment

The DINO models need DINOv3, which Cellpose does not install. The command needs Git:

```bash
python -m pip install git+https://github.com/facebookresearch/dinov3
```

Check the plan first. This prints the number of runs and the model files that will be downloaded, checks
the stacks against an existing folder, tests DINOv3 and the GPU, and stops:

```bash
python tools/compare_cellpose_models.py segment "path/to/red_1.tif" "path/to/red_2.tif" "path/to/red_3.tif" --plan-only
```

Then run it with one to three stacks of the same mouse, in session order:

```bash
python tools/compare_cellpose_models.py segment "path/to/red_1.tif" "path/to/red_2.tif" "path/to/red_3.tif"
```

| Default variant | Tile | Batch size | Model file |
|---|---:|---:|---:|
| `cpsam_v2` (reference) | 256 | 32 | 1.23 GB |
| `cpdino-vitb:384` | 384 | 14 | 0.34 GB |
| `cpdino-vitb:256` | 256 | 32 | same file |
| `cpdino-vitb:128` | 128 | 128 | same file |
| `cpdino:384` | 384 | 14 | 1.21 GB |

- **Other variants:** `--variants cpdino:256 cpdino-vitb:192`. Tiles must be a multiple of 16, at least 64.
  `cpsam_v2` is always included, and new variants can be added to an existing folder later.
- **Stopping and failures:** run the same command again. Finished masks are reused, and only missing or failed
  runs are repeated. One failed variant does not stop the others.
- **Changed files:** a mask that was edited or removed is segmented again, so save your own edits elsewhere.
  The match step stops if a copied red stack was changed.
- **Other batch size:** finished runs are kept, so a run that failed for lack of memory can be repeated with
  a smaller batch. The plan and the report show the batch size of each run. To time finished runs again,
  add `--name another_folder`.
- **Other Cellpose, PyTorch, GPU or model file:** a folder with finished runs is refused. Add
  `--name another_folder`. Runs from older versions of this tool do not record their model file, and the
  plan says so.
- **Another set of stacks:** add `--name another_folder`.
- **Disk space:** about 100 MB per run and per stack at 41 x 768 x 1536, so about 1.8 GB for the default.

Settings are those of the notebooks: `do_3D=True, z_axis=0, channel_axis=3, min_size=100`. The report is
`segment_report.md`, with time per view, peak GPU memory, cell counts, foreground share, median volume,
agreement with `cpsam_v2`, and outlines on the same crops for every variant.

## 2. Match, in the pipeline environment

```bash
python tools/compare_cellpose_models.py match
```

If this environment uses another copy of the repository, add the folder as it is seen from there, for
example `/mnt/c/path/to/molecular_tracking/outputs/cellpose_models`.

This matches the saved masks of each variant between the sessions and writes
`match_report_<matcher version>.md`. Each matcher version gets its own report and folder, so after a
matcher update only this step has to run again.

## Reading the results

- **No ground truth.** Agreement with `cpsam_v2` shows how different the masks are, not which are right.
  Look at the outlines too.
- **Chance.** More or larger cells also match more by chance. The report repeats each matching after moving
  one session 25 um sideways. Compare the gap between a share and its chance share.
- **Three stacks** also show how often following a cell from session 1 through 2 to 3 gives the same cell
  as matching 1 to 3 directly.
- **Small tiles.** Cellpose fades out tile edges where tiles overlap, but its fade is made for tiles of at
  least 224 pixels. At 128 pixels, edges count almost as much as centers, so look for seams in the XY
  outlines.
