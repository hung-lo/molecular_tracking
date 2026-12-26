from __future__ import annotations

import pandas as pd
import pytest

from roi_track_graph import build_cycle_consistency_tables, build_tracks_from_pair_tables, summarize_track_cycle_metadata


def _features(labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"label": labels}, index=labels)


def _edge_table(label_a: int, label_b: int, pair_gap: int = 1, score: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "label_a": label_a,
                "label_b": label_b,
                "score": score,
                "dice": 1.0,
                "distance_um": 0.0,
                "ambiguity": 0.5,
                "high_rule": True,
                "balanced_rule": True,
                "candidate_source": "both",
                "assignment_policy": "high",
                "transform_method": "restricted_affine",
                "transform_fallback_reason": None,
                "pair_gap": pair_gap,
                "match_policy": "high",
            }
        ]
    )


def test_build_tracks_preserves_singletons_and_deterministic_ids() -> None:
    day_names = ["d0", "d1", "d2"]
    features_by_session = {
        "d0": _features([1, 2]),
        "d1": _features([11, 22]),
        "d2": _features([111, 222]),
    }
    pair_tables = {
        ("d0", "d1"): _edge_table(1, 11),
        ("d1", "d2"): _edge_table(11, 111),
    }

    tracks, edges = build_tracks_from_pair_tables(day_names, features_by_session, pair_tables, match_policy="high")

    assert tracks["track_uid"].iloc[0] == "d0:1"
    assert tracks["n_days_present"].max() == 3
    assert int((tracks["n_days_present"] == 1).sum()) == 3
    assert tracks["d0_roi"].dtype.name == "Int64"
    assert set(edges["accepted_for_track"].tolist()) == {True}


@pytest.mark.parametrize(
    ("method", "reason", "flagged"),
    [
        ("restricted_affine", None, False),
        ("image_affine_local", None, False),
        # A rejected registration step says nothing against the transform used instead.
        ("image_affine", "local_field_has_no_meaningful_image_gain", False),
        ("image_affine", "cycle_contradicts_changed_identity", False),
        ("restricted_affine", "local_unavailable_affine_qc_failed;match_count_decreased", False),
        ("translation_only", "insufficient_seeds", True),
        ("translation_only", "affine_registration_error", True),
    ],
)
def test_only_weak_transforms_require_review(method: str, reason: str | None, flagged: bool) -> None:
    pair_table = _edge_table(1, 11).assign(transform_method=method, transform_fallback_reason=reason)

    tracks, edges = build_tracks_from_pair_tables(
        ["d0", "d1"], {"d0": _features([1]), "d1": _features([11])}, {("d0", "d1"): pair_table}, match_policy="graph"
    )

    track = tracks.iloc[0]
    assert bool(track["contains_transform_fallback_edge"]) is flagged
    assert bool(track["review_required"]) is flagged
    assert track["review_reasons"] == ("transform_fallback" if flagged else "")
    assert edges["transform_method"].tolist() == [method]
    assert edges["transform_fallback_reason"].tolist() == [reason]


def test_cycle_consistency_metadata_flags_conflict() -> None:
    day_names = ["d0", "d1", "d2"]
    features_by_session = {
        "d0": _features([1]),
        "d1": _features([11]),
        "d2": _features([111, 222]),
    }
    pair_tables = {
        ("d0", "d1"): _edge_table(1, 11),
        ("d1", "d2"): _edge_table(11, 111),
        ("d0", "d2"): _edge_table(1, 222),
    }

    tracks, _ = build_tracks_from_pair_tables(day_names, features_by_session, pair_tables, match_policy="high")
    cycle_summary, cycle_checks = build_cycle_consistency_tables(day_names, pair_tables, tracks, match_policy="high")
    tracks = summarize_track_cycle_metadata(tracks, cycle_checks)

    assert cycle_summary["n_comparable"].iloc[0] == 1
    assert cycle_summary["n_agree"].iloc[0] == 0
    assert bool(tracks.loc[tracks["track_uid"] == "d0:1", "has_cycle_conflict"].iloc[0])
    assert bool(tracks.loc[tracks["track_uid"] == "d0:1", "review_required"].iloc[0])
