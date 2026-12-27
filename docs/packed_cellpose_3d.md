# Packed side views for Cellpose-SAM 3D (experimental)

**Status:** not validated on real data. The notebooks still use standard Cellpose. Masks can change, and
the matcher uses the masks, so do not switch before a comparison on real stacks looks acceptable.

## Why

With `do_3D=True`, Cellpose runs its network on XY, XZ and YZ slices. The network only accepts
256 x 256 tiles, so a side-view slice of a 41-plane stack is padded from 41 to 256 rows. For a
41 x 768 x 1536 stack:

| View | Tiles, standard | Tiles, packed with the smallest gap |
|---|---:|---:|
| XY | 1,312 | 1,312 |
| XZ | 6,144 | 1,229 |
| YZ | 6,144 | 1,229 |

Fewer tiles should mean less GPU time, but the actual speedup has to be measured.

## What it does

`segmentation/packed_cellpose_3d.py` puts neighbouring side-view strips into one tile with empty rows
between them, runs the network, and cuts the output apart again. It replaces one function,
`cellpose.core.run_net`, and only while the segmentation runs. Normalization, the XY view, merging the
views and computing masks are Cellpose's own code. It was written against Cellpose 4.2.1.1.

The network reads 8 x 8 patches. The gap is rounded up so that every strip lies on the patch grid as it
does in standard Cellpose, and no patch contains rows of two strips. For 41-row strips:

| Requested gap | Actual gap | Strips per tile |
|---|---:|---:|
| 0 to 7 | 7 | 5 |
| 8 to 15 | 15 | 4 |
| 16 to 23 | 23 | 4 |
| 24 to 63 | up to 63 | 3 |

## What is proven, and what is not

The unit tests run Cellpose's own `run_net` and `model.eval` with fake networks that look only a few rows
up and down. Packed and standard results are then identical bit for bit, including flows and masks.

Cellpose-SAM is different: every patch can influence every other patch in the tile. Strips therefore see
each other at any gap, and each strip sits at a different height in the tile than in standard
Cellpose. Only a run with the real model shows how much the masks change.

## Compare on a GPU PC

In the Cellpose environment, from the repository folder:

```bash
python tools/compare_packed_cellpose.py path/to/red.tif
```

It runs standard Cellpose once and packed Cellpose with gaps of 7, 23 and 63 rows, all with
`batch_size=32` and `min_size=100`. The report is printed and saved in a new folder under `outputs/`,
which Git ignores. It lists seconds per view, peak GPU memory, cell counts, and cells matched one-to-one
at IoU 0.5, 0.75 and 0.95. The input folder is not written to. `--save-masks` also saves each run's masks
in the output folder.

## Use it for one stack

```python
from segmentation.packed_cellpose_3d import eval_3d_packed

masks, flows, styles = eval_3d_packed(
    model, image, min_gap=7, z_axis=0, channel_axis=3, min_size=100, batch_size=32,
)
```
