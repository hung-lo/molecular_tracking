"""Experimental: run Cellpose-SAM 3D with several side-view strips in each network tile.

With ``do_3D=True`` Cellpose runs its network on XY, XZ and YZ slices. A side-view slice of a
41-plane stack is only 41 rows high, but it is padded to a 256 x 256 tile, so most of the tile is
empty. Here several of those strips share one tile, with empty rows between them. Everything else
(normalization, XY view, merging the views, mask computation) is Cellpose's own code.

The network sees all strips of a tile at once, so its output, and therefore the masks, can differ
from standard Cellpose. Check that with ``tools/compare_packed_cellpose.py`` before using it.

Written against Cellpose 4.2.1.1.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Any, Iterator
import warnings

import numpy as np

logger = logging.getLogger(__name__)

PATCH_SIZE = 8  # Cellpose-SAM reads each tile as 8 x 8 pixel patches.


@dataclass(frozen=True)
class StripLayout:
    """Where strips of ``height`` rows sit inside one square tile."""

    height: int
    tile_size: int
    starts: tuple[int, ...]

    @property
    def strips_per_tile(self) -> int:
        return len(self.starts)

    @property
    def gap(self) -> int | None:
        """Empty rows between two strips."""
        return self.starts[1] - self.starts[0] - self.height if len(self.starts) > 1 else None


def plan_strip_layout(
    height: int, min_gap: int, standard_start: int, tile_size: int = 256, patch_size: int = PATCH_SIZE,
) -> StripLayout:
    """Fit as many strips as possible into a tile, at least ``min_gap`` empty rows apart.

    ``standard_start`` is the row where Cellpose puts a single strip. The gap is widened until every
    strip lies on the patch grid exactly as that single strip does, so the network cuts all strips
    into patches the same way. No patch then contains rows of two strips.
    """
    if height < 1 or min_gap < 0:
        raise ValueError("height must be positive and min_gap must not be negative")
    if standard_start < 0 or standard_start + height > tile_size:
        raise ValueError("the standard strip does not fit in the tile")
    phase = standard_start % patch_size
    # Round up to whole patches, counting the patch that a strip shares with empty rows.
    pitch = patch_size * max(
        -(-(height + min_gap) // patch_size),
        (phase + height - 1) // patch_size + 1,
    )
    count = 1 + (tile_size - phase - height) // pitch
    if count == 1:
        return StripLayout(height, tile_size, (standard_start,))
    spare_rows = tile_size - phase - (count - 1) * pitch - height
    first = phase + spare_rows // patch_size // 2 * patch_size
    return StripLayout(height, tile_size, tuple(first + i * pitch for i in range(count)))


def pack_strips(strips: np.ndarray, layout: StripLayout) -> np.ndarray:
    """Put strips [n, channels, height, width] into tiles [m, channels, tile_size, width]."""
    n, channels, height, width = strips.shape
    if height != layout.height:
        raise ValueError(f"strips have {height} rows, the layout expects {layout.height}")
    per_tile = layout.strips_per_tile
    tiles = np.zeros((-(-n // per_tile), channels, layout.tile_size, width), np.float32)
    for slot, start in enumerate(layout.starts):
        chosen = strips[slot::per_tile]
        tiles[:len(chosen), :, start:start + height] = chosen
    return tiles


def unpack_strips(tiles: np.ndarray, layout: StripLayout, n_strips: int) -> np.ndarray:
    """Undo ``pack_strips`` for the network output of the packed tiles."""
    per_tile = layout.strips_per_tile
    if len(tiles) != -(-n_strips // per_tile):
        raise ValueError(f"{len(tiles)} tiles cannot hold exactly {n_strips} strips")
    strips = np.empty((n_strips, tiles.shape[1], layout.height, tiles.shape[3]), tiles.dtype)
    for slot, start in enumerate(layout.starts):
        chosen = strips[slot::per_tile]
        chosen[:] = tiles[:len(chosen), :, start:start + layout.height]
    return strips


def view_layout(height: int, width: int, bsize: int, min_gap: int) -> StripLayout | None:
    """Layout for slices of this size, or None if Cellpose would not benefit from packing them."""
    from cellpose import transforms

    top, bottom, _, _ = transforms.get_pad_yx(height, width, min_size=(bsize, bsize))
    if top + height + bottom != bsize:  # taller than one tile
        return None
    layout = plan_strip_layout(height, min_gap, standard_start=top, tile_size=bsize)
    return layout if layout.strips_per_tile > 1 else None


def _run_net_packed(
    net: Any, imgi: np.ndarray, layout: StripLayout, batch_size: int, tile_overlap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Same result layout as ``cellpose.core.run_net``, for slices that ``layout`` packs."""
    from cellpose import core, transforms

    n_slices, height, width, channels = imgi.shape
    bsize = layout.tile_size
    top, _, left, right = transforms.get_pad_yx(height, width, min_size=(bsize, bsize))
    padded_width = left + width + right
    # The part of Cellpose's blending weights that a single strip gets.
    taper = transforms._taper_mask(ly=bsize, lx=bsize)[top:top + height]

    def x_tiles(slices: np.ndarray) -> tuple[np.ndarray, list]:
        """Cut slices into overlapping tiles along X: [x tile, slice, channel, row, column]."""
        padded = np.pad(slices.transpose(0, 3, 1, 2), ((0, 0), (0, 0), (0, 0), (left, right)))
        tiles, _, xsub, _, _ = transforms.make_tiles(
            padded.reshape(-1, height, padded_width), bsize=bsize, tile_overlap=tile_overlap)
        return tiles.reshape(-1, len(slices), channels, height, bsize), xsub

    n_x_tiles = len(x_tiles(imgi[:1])[1])
    slices_per_pass = max(1, batch_size * layout.strips_per_tile // n_x_tiles)
    result = None
    for first in range(0, n_slices, slices_per_pass):
        chosen = slice(first, min(first + slices_per_pass, n_slices))
        strips, xsub = x_tiles(imgi[chosen])
        # Neighbouring slices at the same X position end up in the same tile.
        packed = pack_strips(strips.reshape(-1, channels, height, bsize), layout)
        output = np.concatenate([
            core._forward(net, packed[start:start + batch_size])[0]
            for start in range(0, len(packed), batch_size)
        ])
        output = unpack_strips(output, layout, strips.shape[0] * strips.shape[1])
        output = output.reshape(*strips.shape[:2], -1, height, bsize)

        # Blend overlapping X tiles with the same arithmetic as cellpose.transforms.average_tiles.
        blended = np.zeros((strips.shape[1], output.shape[2], height, padded_width), np.float32)
        weight = np.zeros((height, padded_width))
        for tile, (x0, x1) in zip(output, xsub):
            blended[..., x0:x1] += tile * taper
            weight[:, x0:x1] += taper
        blended /= weight
        if result is None:
            result = np.empty((n_slices, height, width, output.shape[2]), np.float32)
        result[chosen] = blended[..., left:left + width].transpose(0, 2, 3, 1)
    return result, np.zeros((n_slices, 256), np.float32)


@contextmanager
def packed_side_views(min_gap: int = 7) -> Iterator[list[StripLayout]]:
    """Make Cellpose pack side-view strips inside this block. Yields the layouts it used.

    Replaces ``cellpose.core.run_net``, which Cellpose calls once per 3D view, and restores it at the
    end. Views too tall for two strips per tile, such as XY of any image higher than about 120 rows,
    use the original function. Not safe while other threads use Cellpose.
    """
    from cellpose import core

    original = core.run_net
    used: list[StripLayout] = []

    def run_net(net, imgi, batch_size=8, augment=False, tile_overlap=0.1, bsize=224, rsz=None):
        layout = None
        if not augment and rsz is None:
            layout = view_layout(imgi.shape[1], imgi.shape[2], bsize, min_gap)
        if layout is None:
            return original(net, imgi, batch_size=batch_size, augment=augment,
                            tile_overlap=tile_overlap, bsize=bsize, rsz=rsz)
        logger.info("packing %d strips of %d rows per tile, %d empty rows between them",
                    layout.strips_per_tile, layout.height, layout.gap)
        used.append(layout)
        return _run_net_packed(net, imgi, layout, batch_size, tile_overlap)

    core.run_net = run_net
    try:
        yield used
    finally:
        core.run_net = original


def eval_3d_packed(model: Any, image: np.ndarray, *, min_gap: int = 7, **eval_options: Any) -> tuple:
    """Call ``model.eval(image, do_3D=True, **eval_options)`` with packed side views.

    ``batch_size`` still counts network tiles, so GPU memory per batch stays the same.
    """
    if not eval_options.pop("do_3D", True):
        raise ValueError("packing only applies to do_3D=True")
    with packed_side_views(min_gap) as used:
        result = model.eval(image, do_3D=True, **eval_options)
    if not used:
        warnings.warn("No view was packed; this was a standard Cellpose run.", stacklevel=2)
    return result
