"""The fast registration kernels must give exactly the library results they replace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
from skimage.registration import optical_flow_tvl1 as library_optical_flow

from affine_overlap_matcher import build_sparse_overlap_table
from image_registration import ImageTransform, warp_volume
from registration_kernels import median_filter_3x3x3, optical_flow_tvl1


def _textured_volume(shape, seed=0):
    volume = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 1.2)
    return (volume / volume.std()).astype(np.float32)


@pytest.mark.parametrize("shape", [(7, 9, 11), (1, 4, 5), (3, 1, 8)])
def test_median_filter_matches_scipy(shape) -> None:
    rng = np.random.default_rng(1)
    for volume in (rng.normal(size=shape), rng.integers(-2, 3, size=shape)):  # second has many ties
        volume = volume.astype(np.float32)
        np.testing.assert_array_equal(median_filter_3x3x3(volume), ndi.median_filter(volume, 3))


@pytest.mark.parametrize("shape", [(12, 40, 52), (36, 40, 44)])  # one and two pyramid levels
def test_optical_flow_matches_scikit_image(shape) -> None:
    reference = _textured_volume(shape)
    moving = ndi.shift(reference, (0.4, -1.3, 0.8), order=1, mode="nearest")
    options = dict(attachment=8, tightness=0.3, num_warp=3, num_iter=6)
    expected = library_optical_flow(reference, moving, prefilter=True, **options)
    result = optical_flow_tvl1(reference, moving, **options)
    assert np.abs(expected).max() > 0.1
    np.testing.assert_array_equal(result, expected)


def test_optical_flow_rejects_mismatched_volumes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        optical_flow_tvl1(np.zeros((9, 9, 9)), np.zeros((9, 9, 10)),
                          attachment=8, tightness=0.3, num_warp=1, num_iter=1)


@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_label_warp_matches_general_resampling(dtype) -> None:
    rng = np.random.default_rng(2)
    shape = (6, 50, 70)
    labels = np.kron(rng.integers(0, 40, size=(6, 10, 14)), np.ones((1, 5, 5))).astype(dtype)
    angle = 0.04
    matrix = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    flow = ndi.gaussian_filter(rng.normal(size=(3, 6, 13, 18)), (0, 1, 2, 2)).astype(np.float32) * 8
    transform = ImageTransform(matrix, [0.6, -3.2, 4.7], flow=flow, flow_step=[1, 4, 4])
    result = warp_volume(labels, transform, shape, order=0)
    # Floating-point input takes the general, voxel-by-voxel path.
    expected = warp_volume(labels.astype(float), transform, shape, order=0)
    assert result.dtype == dtype
    assert len(np.unique(result)) > 10
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("angle", [0.0, 0.04])
def test_label_warp_picks_the_same_voxel_at_half_voxel_boundaries(angle) -> None:
    shape, step = (6, 50, 70), 4
    # A label per voxel shows every sampling difference; larger ROIs hide most of them.
    labels = np.arange(1, np.prod(shape) + 1, dtype=np.uint32).reshape(shape)
    rng = np.random.default_rng(4)
    halves = (rng.integers(-3, 4, size=(3, 6, 13, 18)) + 0.5).astype(np.float32) / step
    flow = np.where(rng.random(halves.shape) < 0.5, halves, np.nextafter(halves, np.float32(0)))
    matrix = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    transform = ImageTransform(matrix, np.zeros(3), flow=flow, flow_step=[1, step, step])
    result = warp_volume(labels, transform, shape, order=0)
    expected = warp_volume(labels.astype(float), transform, shape, order=0)
    np.testing.assert_array_equal(result, expected)


def test_overlap_table_counts_every_label_pair() -> None:
    rng = np.random.default_rng(3)
    mask_a, mask_b = rng.integers(0, 6, size=(2, 4, 15, 17))
    both = (mask_a > 0) & (mask_b > 0)
    pairs, counts = np.unique(
        np.column_stack([mask_a[both], mask_b[both]]), axis=0, return_counts=True)
    areas_a, areas_b = (pd.Series(np.bincount(mask.ravel())) for mask in (mask_a, mask_b))
    table = build_sparse_overlap_table(mask_a, mask_b, np.zeros(3), areas_a, areas_b)
    np.testing.assert_array_equal(table[["label_a", "label_b"]].to_numpy(), pairs)
    np.testing.assert_array_equal(table["intersection_voxels"].to_numpy(), counts)
