"""Synthetic stacks and a stand-in for the Cellpose network, so tests need no model files or GPU."""
from __future__ import annotations

import numpy as np

SHAPE = (24, 200, 300)
SPACING = 22


def cell_centers() -> np.ndarray:
    """About 100 cells on a jittered grid, far enough apart to stay separate."""
    rng = np.random.default_rng(0)
    y, x = np.meshgrid(np.arange(16, SHAPE[1] - 12, SPACING), np.arange(16, SHAPE[2] - 12, SPACING), indexing="ij")
    centers = np.column_stack([rng.integers(6, SHAPE[0] - 6, y.size), y.ravel(), x.ravel()])
    return centers + np.column_stack([np.zeros(y.size, int), rng.integers(-2, 3, (y.size, 2))])


def red_stack(session: int) -> np.ndarray:
    """The same cells in every session, moved by a voxel or two, with a little noise."""
    from scipy.ndimage import gaussian_filter

    stack = np.zeros(SHAPE, np.float32)
    stack[tuple((cell_centers() + (0, session - 1, 1 - session)).T)] = 1
    stack = gaussian_filter(stack, (1.5, 3, 3)) * 1e5
    return (stack + np.random.default_rng(session).random(SHAPE) * 5 + 50).astype(np.uint16)


def label_stack(session: int, radius: float) -> np.ndarray:
    """Round cells of ``radius`` pixels at the positions of ``red_stack``."""
    z, y, x = np.ogrid[-3:4, -10:11, -10:11]
    ball = (z / 2.5) ** 2 + (y / radius) ** 2 + (x / radius) ** 2 <= 1
    masks = np.zeros(SHAPE, np.uint16)
    for label, center in enumerate(cell_centers() + (0, session - 1, 1 - session), start=1):
        region = masks[tuple(slice(c - half, c + half + 1) for c, half in zip(center, (3, 10, 10)))]
        region[ball & (region == 0)] = label
    return masks


def empty_labels(path) -> None:
    """Set every pixel to zero, keeping the file's size and time as such an edit can on Windows."""
    import os
    import tifffile

    before = path.stat()
    pixels = tifffile.memmap(path, mode="r+")
    pixels[:] = 0
    pixels.flush()
    del pixels  # Windows can set the time again when the file is closed
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


class FakeNet:
    """Uphill flows and a brightness threshold: enough for Cellpose to form cells from blobs."""

    def __init__(self, threshold: float) -> None:
        import torch

        self.threshold, self.device, self.dtype = threshold, torch.device("cpu"), torch.float32
        self.tiles: list[tuple[int, int]] = []  # (tile size, batch size) of every call

    def eval(self) -> None:
        pass

    def __call__(self, x):
        import torch

        assert x.shape[2] == x.shape[3]
        self.tiles.append((x.shape[2], len(x)))
        image = x[:, 0]
        down, right = torch.zeros_like(image), torch.zeros_like(image)
        down[:, 1:-1] = image[:, 2:] - image[:, :-2]
        right[:, :, 1:-1] = image[:, :, 2:] - image[:, :, :-2]
        return torch.stack([2 * down, 2 * right, 10 * (image - self.threshold)], 1), torch.zeros((len(x), 256))


def fake_model(name: str):
    """A real CellposeModel object around a fake network. cpdino models draw slightly fatter cells."""
    from cellpose.models import CellposeModel

    model = CellposeModel.__new__(CellposeModel)  # skips loading weights
    model.net = FakeNet(0.2 if name.startswith("cpdino") else 0.3)
    model.device, model.pretrained_model = model.net.device, name
    model.backbone = "dino_vitb" if name.startswith("cpdino") else "sam_vitl"
    return model
