"""Compare two label masks of the same image, cell by cell."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


@dataclass(frozen=True)
class ThresholdMatch:
    """One-to-one matches with IoU at or above one threshold."""

    iou_threshold: float
    matched: int
    unmatched_reference: int
    unmatched_candidate: int
    reference_share: float
    candidate_share: float


@dataclass(frozen=True)
class MaskComparison:
    reference_cells: int
    candidate_cells: int
    foreground_iou: float
    identical_partition: bool
    thresholds: tuple[ThresholdMatch, ...]


def _share(count: int, total: int) -> float:
    return count / total if total else float("nan")


def compare_label_masks(
    reference: np.ndarray,
    candidate: np.ndarray,
    iou_thresholds: tuple[float, ...] = (0.5, 0.75, 0.95),
) -> MaskComparison:
    """Match cells one-to-one by IoU. Label numbers themselves do not matter; 0 is background."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError(f"mask shapes differ: {reference.shape} and {candidate.shape}")
    if any(not 0 < threshold <= 1 for threshold in iou_thresholds):
        raise ValueError("IoU thresholds must be above 0 and at most 1")

    # Only voxels that are foreground in at least one mask matter.
    either = (reference != 0) | (candidate != 0)
    reference_ids, reference_index = np.unique(reference[either], return_inverse=True)
    candidate_ids, candidate_index = np.unique(candidate[either], return_inverse=True)
    pair_keys, overlap = np.unique(
        reference_index.astype(np.int64) * max(len(candidate_ids), 1) + candidate_index,
        return_counts=True,
    )
    row, column = np.divmod(pair_keys, max(len(candidate_ids), 1))
    reference_size = np.bincount(reference_index, minlength=len(reference_ids))
    candidate_size = np.bincount(candidate_index, minlength=len(candidate_ids))

    both = (reference_ids[row] != 0) & (candidate_ids[column] != 0)
    row, column, overlap = row[both], column[both], overlap[both]
    iou = overlap / (reference_size[row] + candidate_size[column] - overlap)

    n_reference = int(np.count_nonzero(reference_ids))
    n_candidate = int(np.count_nonzero(candidate_ids))
    results = []
    for threshold in iou_thresholds:
        keep = iou >= threshold
        # Above 0.5 a cell can have only one partner; at exactly 0.5 it can have two.
        graph = csr_matrix(
            (np.ones(np.count_nonzero(keep), dtype=np.int8), (row[keep], column[keep])),
            shape=(len(reference_ids), len(candidate_ids)),
        )
        matched = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0)) if keep.any() else 0
        results.append(ThresholdMatch(
            iou_threshold=threshold,
            matched=matched,
            unmatched_reference=n_reference - matched,
            unmatched_candidate=n_candidate - matched,
            reference_share=_share(matched, n_reference),
            candidate_share=_share(matched, n_candidate),
        ))
    return MaskComparison(
        reference_cells=n_reference,
        candidate_cells=n_candidate,
        foreground_iou=_share(int(overlap.sum()), int(np.count_nonzero(either))),
        identical_partition=n_reference == n_candidate == int(np.count_nonzero(iou == 1.0)),
        thresholds=tuple(results),
    )
