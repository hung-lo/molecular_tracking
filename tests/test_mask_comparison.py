from __future__ import annotations

import numpy as np
import pytest

from segmentation.mask_comparison import compare_label_masks


def _row(*labels: int) -> np.ndarray:
    return np.array(labels, dtype=np.uint16).reshape(1, 1, -1)


def test_renumbered_labels_are_identical() -> None:
    result = compare_label_masks(_row(1, 1, 0, 2, 2), _row(9, 9, 0, 4, 4))
    assert result.identical_partition
    assert result.foreground_iou == 1.0
    assert [item.matched for item in result.thresholds] == [2, 2, 2]


def test_thresholds_and_unmatched_cells_on_each_side() -> None:
    # Cell 1: IoU 3/4. Cell 2: gone. Candidate cell 7: new.
    result = compare_label_masks(_row(1, 1, 1, 1, 0, 2, 2, 0, 0), _row(5, 5, 5, 0, 0, 0, 0, 7, 7))
    assert (result.reference_cells, result.candidate_cells) == (2, 2)
    assert not result.identical_partition
    assert result.foreground_iou == pytest.approx(3 / 8)
    by_threshold = {item.iou_threshold: item for item in result.thresholds}
    assert by_threshold[0.75].matched == 1
    assert by_threshold[0.75].unmatched_reference == 1
    assert by_threshold[0.75].unmatched_candidate == 1
    assert by_threshold[0.95].matched == 0
    assert by_threshold[0.95].reference_share == 0


@pytest.mark.parametrize("swap", [False, True])
def test_cell_split_in_two_equal_halves_matches_only_once(swap: bool) -> None:
    whole, halves = _row(1, 1, 1, 1), _row(1, 1, 2, 2)
    result = compare_label_masks(*((halves, whole) if swap else (whole, halves)), (0.5,))
    assert result.thresholds[0].matched == 1
    assert result.thresholds[0].unmatched_reference == (1 if swap else 0)
    assert result.thresholds[0].unmatched_candidate == (0 if swap else 1)


def test_empty_masks() -> None:
    empty = _row(0, 0)
    both = compare_label_masks(empty, empty)
    assert both.identical_partition and both.reference_cells == 0
    assert np.isnan(both.foreground_iou)
    one = compare_label_masks(empty, _row(3, 0))
    assert one.thresholds[0].unmatched_candidate == 1
    assert not one.identical_partition


def test_rejects_different_shapes() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        compare_label_masks(_row(1), _row(1, 2))
