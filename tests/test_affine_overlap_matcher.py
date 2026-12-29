from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import affine_overlap_matcher as matcher
from affine_overlap_matcher import (
    AffineOverlapParams,
    VoxelSpacing,
    build_sparse_overlap_table,
    extract_roi_features,
    fit_restricted_transform,
    generate_candidate_pairs,
    greedy_one_to_one,
    match_pair,
    select_mutual_overlap_pairs,
)


def _make_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_id": ["a", "a"],
            "label": [1, 2],
            "area_voxels": [1.0, 1.0],
            "volume_um3": [1.0, 1.0],
            "centroid_z": [0.0, 1.0],
            "centroid_y": [0.0, 1.0],
            "centroid_x": [0.0, 1.0],
            "centroid_z_um": [0.0, 1.0],
            "centroid_y_um": [0.0, 1.0],
            "centroid_x_um": [0.0, 1.0],
        }
    ).set_index("label", drop=False)


def test_extract_roi_features_reports_exclusive_bboxes_and_noncontiguous_labels() -> None:
    mask = np.zeros((2, 3, 4), dtype=np.uint16)
    mask[0, 0, 0] = 5
    mask[1, 2, 3] = 9

    features = extract_roi_features(mask, session_id="day0", spacing=VoxelSpacing())

    assert features.index.tolist() == [5, 9]
    assert features.loc[5, "bbox_z1"] == 1
    assert features.loc[5, "bbox_y1"] == 1
    assert features.loc[5, "bbox_x1"] == 1
    assert features.loc[9, "bbox_z0"] == 1
    assert features.loc[9, "bbox_y0"] == 2
    assert features.loc[9, "bbox_x0"] == 3


def test_sparse_overlap_and_mutual_pairs_detects_identical_labels() -> None:
    mask_a = np.zeros((2, 2, 2), dtype=np.uint16)
    mask_b = np.zeros((2, 2, 2), dtype=np.uint16)
    mask_a[0, 0, 0] = 1
    mask_a[1, 1, 1] = 2
    mask_b[0, 0, 0] = 1
    mask_b[1, 1, 1] = 2

    features_a = extract_roi_features(mask_a, session_id="a", spacing=VoxelSpacing())
    features_b = extract_roi_features(mask_b, session_id="b", spacing=VoxelSpacing())
    overlap = build_sparse_overlap_table(mask_a, mask_b, np.zeros(3), features_a["area_voxels"], features_b["area_voxels"])
    mutual = select_mutual_overlap_pairs(overlap)

    assert overlap["dice"].tolist() == [1.0, 1.0]
    assert overlap["iou"].tolist() == [1.0, 1.0]
    assert mutual[["label_a", "label_b"]].to_dict(orient="records") == [{"label_a": 1, "label_b": 1}, {"label_a": 2, "label_b": 2}]


def _evenly_filled_stack(seed: int, shape: tuple[int, int, int] = (24, 96, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    starts = [rng.integers(0, size - extent, 250) for size, extent in zip(shape, (2, 6, 6))]
    mask = np.zeros(shape, dtype=np.uint16)
    for label, (z, y, x) in enumerate(zip(*starts), start=1):
        mask[z:z + 2, y:y + 6, x:x + 6] = label
    return mask


@pytest.mark.parametrize(("shift_z", "lost_deep_planes"), [(0, 0), (4, 0), (-4, 0), (0, 8), (3, 8)])
def test_estimate_global_shift_recovers_depth_in_evenly_filled_stacks(shift_z, lost_deep_planes) -> None:
    for seed in range(4):
        fixed = _evenly_filled_stack(seed)
        n_planes = len(fixed)
        moving = np.zeros_like(fixed)
        moving[max(-shift_z, 0):n_planes - max(shift_z, 0)] = fixed[max(shift_z, 0):n_planes + min(shift_z, 0)]
        moving[n_planes - lost_deep_planes:] = 0

        shift, summary = matcher.estimate_global_shift(fixed, moving, matcher.AffineOverlapParams())

        assert shift[0] == shift_z
        assert not summary["z_fallback"]


def test_estimate_global_shift_keeps_depth_when_every_shift_fits_equally() -> None:
    mask = np.zeros((8, 40, 40), dtype=np.uint16)
    mask[:, 5:12, 5:12] = 1

    shift, _ = matcher.estimate_global_shift(mask, mask, matcher.AffineOverlapParams())

    assert shift[0] == 0


def test_estimate_global_shift_uses_configured_occupancy_sigma(monkeypatch) -> None:
    seen: dict[str, float] = {}

    def fake_gaussian_filter(projection, sigma):
        seen["sigma"] = float(sigma)
        return projection

    monkeypatch.setattr(matcher.ndimage, "gaussian_filter", fake_gaussian_filter)
    monkeypatch.setattr(matcher, "phase_cross_correlation", lambda *args, **kwargs: (np.zeros(2, dtype=float), None, None))

    mask = np.zeros((2, 3, 3), dtype=np.uint16)
    mask[0, 0, 0] = 1
    mask[1, 1, 1] = 2

    shift, summary = matcher.estimate_global_shift(
        mask,
        mask,
        matcher.AffineOverlapParams(occupancy_sigma_xy=3.5),
    )

    assert np.allclose(shift, np.zeros(3, dtype=float))
    assert summary["occupancy_sigma_xy"] == 3.5
    assert seen["sigma"] == 3.5


def test_fit_restricted_transform_falls_back_with_too_few_seeds() -> None:
    features_a = _make_features()
    features_b = _make_features().rename(columns={"session_id": "session_id_b"})
    seeds = pd.DataFrame({"label_a": [1], "label_b": [1]})

    transform = fit_restricted_transform(
        features_a=features_a,
        features_b=features_a,
        seeds=seeds,
        global_shift_zyx=np.array([1.0, 2.0, 3.0]),
        spacing=VoxelSpacing(),
        params=AffineOverlapParams(min_affine_seeds=50),
    )

    assert transform.method == "translation_only"
    assert transform.fallback_reason == "insufficient_seeds"
    assert transform.apply(np.array([0.0, 0.0, 0.0])).shape == (3,)


def test_generate_candidate_pairs_and_greedy_assignment_use_thresholds() -> None:
    features_a = _make_features()
    features_b = _make_features().rename(columns={"session_id": "session_id_b"})
    overlap = pd.DataFrame(
        {
            "label_a": [1, 2],
            "label_b": [1, 2],
            "intersection_voxels": [1, 1],
            "dice": [1.0, 1.0],
            "iou": [1.0, 1.0],
        }
    )
    transform = fit_restricted_transform(
        features_a=features_a,
        features_b=features_a,
        seeds=pd.DataFrame({"label_a": [1], "label_b": [1]}),
        global_shift_zyx=np.zeros(3),
        spacing=VoxelSpacing(),
        params=AffineOverlapParams(min_affine_seeds=50),
    )

    candidates = generate_candidate_pairs(
        features_a=features_a,
        features_b=features_a,
        transform=transform,
        global_shift_zyx=np.zeros(3),
        overlap_table=overlap,
        params=AffineOverlapParams(min_affine_seeds=50),
        spacing=VoxelSpacing(),
    )
    high = greedy_one_to_one(candidates, "high_rule")
    balanced = greedy_one_to_one(candidates, "balanced_rule")

    assert set(candidates["candidate_source"]) == {"both"}
    assert len(high) >= 1
    assert len(balanced) >= 1


def test_match_pair_small_masks_returns_summary() -> None:
    mask_a = np.zeros((2, 2, 2), dtype=np.uint16)
    mask_b = np.zeros((2, 2, 2), dtype=np.uint16)
    mask_a[0, 0, 0] = 1
    mask_a[0, 1, 1] = 2
    mask_b[0, 0, 0] = 1
    mask_b[0, 1, 1] = 2

    result = match_pair("a", "b", mask_a, mask_b)

    assert result.summary["n_high"] >= 1
    assert result.summary["n_balanced"] >= 1
    assert result.summary["transform_method"] == "translation_only"


def test_overlap_rejects_labels_too_large_to_pair() -> None:
    labels = np.array([[[0, 4_000_000_000, 4_000_000_001]]], dtype=np.uint32)
    areas = pd.Series({4_000_000_000: 1, 4_000_000_001: 1})
    with pytest.raises(ValueError, match="renumber"):
        build_sparse_overlap_table(labels, labels, np.zeros(3), areas, areas)
