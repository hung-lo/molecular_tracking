"""Packing must not change anything except what the network itself does with its neighbours.

The fake networks below look at a limited number of rows around each pixel. While that reach stays
inside the gap, packed and standard Cellpose must agree bit for bit.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from segmentation.packed_cellpose_3d import (
    eval_3d_packed, pack_strips, packed_side_views, plan_strip_layout, unpack_strips,
)


# --- Layout and packing: NumPy only -----------------------------------------------------------

@pytest.mark.parametrize("min_gap, gap, starts", [
    (0, 7, (11, 59, 107, 155, 203)),
    (7, 7, (11, 59, 107, 155, 203)),
    (8, 15, (19, 75, 131, 187)),
    (23, 23, (11, 75, 139, 203)),
    (63, 63, (3, 107, 211)),
])
def test_layout_of_41_row_strips(min_gap: int, gap: int, starts: tuple[int, ...]) -> None:
    layout = plan_strip_layout(41, min_gap, standard_start=107)
    assert (layout.gap, layout.starts) == (gap, starts)


def test_layout_keeps_patch_grid_and_never_shares_a_patch() -> None:
    for height, min_gap in itertools.product(range(1, 241), (0, 3, 7, 24, 63)):
        standard_start = 8 + (240 - height) // 2  # as cellpose.transforms.get_pad_yx
        layout = plan_strip_layout(height, min_gap, standard_start)
        assert {start % 8 for start in layout.starts} == {standard_start % 8}
        assert layout.starts[0] >= 0 and layout.starts[-1] + height <= 256
        if layout.strips_per_tile > 1:
            assert layout.gap >= min_gap
        patches = [set(range(s // 8, (s + height - 1) // 8 + 1)) for s in layout.starts]
        assert len(set.union(*patches)) == sum(map(len, patches))


@pytest.mark.parametrize("n_strips", [1, 4, 5, 6, 13])
def test_pack_then_unpack_returns_every_strip(n_strips: int) -> None:
    layout = plan_strip_layout(41, 7, standard_start=107)
    strips = np.random.default_rng(0).random((n_strips, 3, 41, 256), np.float32) + 1
    tiles = pack_strips(strips, layout)
    assert tiles.shape == (-(-n_strips // 5), 3, 256, 256)
    assert np.count_nonzero(tiles) == strips.size  # nothing lost, everything else empty
    np.testing.assert_array_equal(unpack_strips(tiles, layout, n_strips), strips)
    with pytest.raises(ValueError, match="cannot hold"):
        unpack_strips(tiles, layout, n_strips + 5)


# --- Against Cellpose's own code, with a fake network -----------------------------------------

@pytest.fixture
def cellpose_core():
    pytest.importorskip("torch")
    return pytest.importorskip("cellpose.core")


class FakeNet:
    """Counts tiles and applies ``function`` where Cellpose expects the real network."""

    def __init__(self, function) -> None:
        import torch

        self.function, self.device, self.dtype = function, torch.device("cpu"), torch.float32
        self.batches: list[int] = []

    def eval(self) -> None:
        pass

    def __call__(self, x):
        import torch

        assert x.shape[2:] == (256, 256)
        self.batches.append(len(x))
        return self.function(x), torch.zeros((len(x), 256))


def _along_rows(x):
    """Every output pixel depends on its whole row, and differently on each column."""
    import torch

    column = torch.arange(256, dtype=torch.float32)
    return torch.stack([x[:, 0].cumsum(-1), x[:, 1] * column, x[:, 2].flip(-1) - x[:, 0]], 1)


def _per_patch(x):
    """Mixes all pixels of one 8 x 8 patch, like the first layer of Cellpose-SAM."""
    import torch.nn.functional as F

    return F.interpolate(F.max_pool2d(x, 8), scale_factor=8) - x


def _reach_rows(rows: int):
    def function(x):
        import torch.nn.functional as F

        return F.max_pool2d(x, (2 * rows + 1, 3), stride=1, padding=(rows, 1))
    return function


def _slices(n: int, height: int, width: int) -> np.ndarray:
    return np.random.default_rng(1).normal(size=(n, height, width, 3)).astype(np.float32)


@pytest.mark.parametrize("function", [_along_rows, _per_patch, _reach_rows(7)])
@pytest.mark.parametrize("shape, batch_size", [
    ((23, 41, 700), 4),   # several overlapping X tiles, last pass not full
    ((7, 41, 200), 8),    # narrower than a tile
    ((3, 20, 1300), 1),   # more X tiles than one batch holds
    ((5, 110, 300), 2),   # two strips per tile
])
def test_packed_view_equals_cellpose_bit_for_bit(cellpose_core, function, shape, batch_size) -> None:
    image = _slices(*shape)
    standard_net, packed_net = FakeNet(function), FakeNet(function)
    options = dict(batch_size=batch_size, bsize=256, tile_overlap=0.1)
    expected, expected_style = cellpose_core.run_net(standard_net, image, **options)
    with packed_side_views(7) as used:
        actual, style = cellpose_core.run_net(packed_net, image, **options)
    assert len(used) == 1
    assert actual.dtype == expected.dtype and style.shape == expected_style.shape
    np.testing.assert_array_equal(actual, expected)
    tiles = sum(standard_net.batches)
    assert max(packed_net.batches) <= batch_size
    assert tiles / used[0].strips_per_tile <= sum(packed_net.batches) < tiles


def test_a_network_that_reaches_past_the_gap_sees_its_neighbours(cellpose_core) -> None:
    image, options = _slices(5, 41, 256), dict(batch_size=4, bsize=256)
    expected, _ = cellpose_core.run_net(FakeNet(_reach_rows(8)), image, **options)
    for gap, same in ((7, False), (23, True)):
        with packed_side_views(gap):
            actual, _ = cellpose_core.run_net(FakeNet(_reach_rows(8)), image, **options)
        assert np.array_equal(actual, expected) is same


def test_tall_views_use_the_original_function(cellpose_core) -> None:
    original, image = cellpose_core.run_net, _slices(2, 300, 260)
    expected, _ = original(FakeNet(_reach_rows(20)), image, bsize=256)
    with packed_side_views(7) as used:
        actual, _ = cellpose_core.run_net(FakeNet(_reach_rows(20)), image, bsize=256)
    assert used == []
    np.testing.assert_array_equal(actual, expected)


def test_original_function_is_restored_after_an_error(cellpose_core) -> None:
    original = cellpose_core.run_net
    with pytest.raises(RuntimeError, match="stop"), packed_side_views(7):
        assert cellpose_core.run_net is not original
        raise RuntimeError("stop")
    assert cellpose_core.run_net is original


def _blob_flows(x):
    """Uphill flows and a brightness threshold: enough for Cellpose to form cells from blobs."""
    import torch

    image = x[:, 0]
    down, right = torch.zeros_like(image), torch.zeros_like(image)
    down[:, 1:-1] = image[:, 2:] - image[:, :-2]
    right[:, :, 1:-1] = image[:, :, 2:] - image[:, :, :-2]
    return torch.stack([2 * down, 2 * right, 10 * (image - 0.3)], 1)


def _model(function):
    from cellpose.models import CellposeModel

    model = CellposeModel.__new__(CellposeModel)  # skips loading the real weights
    model.net = FakeNet(function)
    model.device, model.backbone, model.pretrained_model = model.net.device, "sam_vitl", "fake"
    return model


def _blob_stack() -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    stack = np.zeros((41, 130, 280), np.float32)
    for index, (y, x) in enumerate((y, x) for y in (30, 65, 100) for x in range(20, 270, 28)):
        stack[8 + (index * 7) % 25, y, x] = 1
    return (gaussian_filter(stack, 3) * 1e5).astype(np.uint16)[..., None]


def test_whole_evaluation_gives_the_same_masks(cellpose_core) -> None:
    stack = _blob_stack()
    options = dict(z_axis=0, channel_axis=3, min_size=20, batch_size=4)
    standard, packed = _model(_blob_flows), _model(_blob_flows)
    expected, expected_flows, _ = standard.eval(stack, do_3D=True, **options)
    actual, actual_flows, _ = eval_3d_packed(packed, stack, min_gap=7, **options)
    assert expected.max() == 27
    np.testing.assert_array_equal(actual, expected)
    for mine, theirs in zip(actual_flows, expected_flows):
        np.testing.assert_array_equal(mine, theirs)
    assert sum(packed.net.batches) < sum(standard.net.batches) / 3


def test_evaluation_warns_when_nothing_was_packed_and_rejects_2d(cellpose_core) -> None:
    model, stack = _model(_blob_flows), np.zeros((130, 130, 130, 1), np.uint16)
    with pytest.warns(UserWarning, match="No view was packed"):
        eval_3d_packed(model, stack, z_axis=0, channel_axis=3, compute_masks=False)
    with pytest.raises(ValueError, match="do_3D"):
        eval_3d_packed(model, stack, do_3D=False)
