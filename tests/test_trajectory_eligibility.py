import numpy as np
import pandas as pd

from trajectory_eligibility import TrajectoryEligibilityConfig, build_trajectory_eligibility, build_trajectory_matrices


def test_eligibility_and_centering_preserve_missingness() -> None:
    rows = []
    for track, indices in (("a", range(3)), ("b", (0, 2)), ("c", (0,))):
        for index in indices:
            rows.append({"match_policy": "graph", "track_uid": track, "roi_id": track, "session_index": index, "session_id": f"s{index}", "elapsed_days": index * 2, "ratio_qc_pass": True, "green_fit_signed_distance": float(index + (track == "b"))})
    observations = pd.DataFrame(rows)
    tracks = pd.DataFrame({"match_policy": "graph", "track_uid": ["a", "b", "c"], "roi_id": ["a", "b", "c"], "cluster_id": [1, 2, 3], "has_cycle_conflict": False})
    eligibility, eligible = build_trajectory_eligibility(observations, tracks, ["s0", "s1", "s2"], TrajectoryEligibilityConfig(min_sessions=2))
    assert eligibility.set_index("track_uid")["trajectory_eligible"].to_dict() == {"a": True, "b": True, "c": False}
    assert eligibility.set_index("track_uid").loc["b", "n_internal_missing_sessions"] == 1
    matrices = build_trajectory_matrices(eligible, ["s0", "s1", "s2"])
    centered = matrices["centered"].set_index("track_uid")[["s0", "s1", "s2"]]
    assert np.allclose(centered.mean(), 0)
    assert np.array_equal(matrices["mask"][["s0", "s1", "s2"]].to_numpy(), matrices["raw"][["s0", "s1", "s2"]].notna().astype(int).to_numpy())
    assert matrices["complete_centered"][["s0", "s1", "s2"]].isna().sum().sum() == 0


def test_signal_invalid_is_not_tracking_missingness() -> None:
    observations = pd.DataFrame([
        {"track_uid": "d", "roi_id": 4, "session_index": i, "session_id": f"s{i}", "elapsed_days": i, "ratio_qc_pass": i != 1, "green_fit_signed_distance": float(i) if i != 1 else np.nan}
        for i in range(3)
    ])
    tracks = pd.DataFrame({"track_uid": ["d"], "roi_id": [4], "cluster_id": [4], "has_cycle_conflict": [False]})
    eligibility, _ = build_trajectory_eligibility(observations, tracks, ["s0", "s1", "s2"], TrajectoryEligibilityConfig(min_sessions=2))
    row = eligibility.iloc[0]
    assert row["n_track_labels_present"] == 3
    assert row["n_signal_valid_sessions"] == 2
    assert row["n_usable_trajectory_sessions"] == 2
    assert row["n_track_present_but_signal_invalid"] == 1


def test_same_track_uid_in_two_policies_is_counted_separately() -> None:
    rows = [
        {"match_policy": policy, "track_uid": "s0:1", "roi_id": 1, "session_index": i, "session_id": f"s{i}",
         "elapsed_days": i, "ratio_qc_pass": True, "green_fit_signed_distance": 1.0}
        for policy, n_sessions in (("high", 1), ("balanced", 3)) for i in range(n_sessions)
    ]
    tracks = pd.DataFrame({"match_policy": ["high", "balanced"], "track_uid": "s0:1", "roi_id": 1, "cluster_id": 1, "has_cycle_conflict": False})
    eligibility, eligible = build_trajectory_eligibility(pd.DataFrame(rows), tracks, ["s0", "s1", "s2"], TrajectoryEligibilityConfig(min_sessions=2))
    assert eligibility.set_index("match_policy")["trajectory_eligible"].to_dict() == {"high": False, "balanced": True}
    assert eligibility.set_index("match_policy")["n_usable_trajectory_sessions"].to_dict() == {"high": 1, "balanced": 3}
    assert set(eligible["match_policy"]) == {"balanced"} and len(eligible) == 3


def test_optional_sessions_are_neither_gaps_nor_ends() -> None:
    # Sessions 0 and 3 are optional, and so is 2, which lies between required ones.
    observations = pd.DataFrame([
        {"track_uid": "a", "roi_id": 1, "session_index": i, "session_id": f"s{i}", "elapsed_days": i, "ratio_qc_pass": True, "green_fit_signed_distance": 1.0}
        for i in (1, 3, 4)
    ])
    tracks = pd.DataFrame({"track_uid": ["a"], "roi_id": [1], "cluster_id": [1], "has_cycle_conflict": [False]})
    config = TrajectoryEligibilityConfig(min_sessions=2, max_internal_missing_sessions=0, require_first_session=True, require_last_session=True)
    eligibility, eligible = build_trajectory_eligibility(observations, tracks, ["s1", "s4"], config)
    assert eligibility.iloc[0]["trajectory_eligible"]
    assert eligibility.iloc[0]["n_internal_missing_sessions"] == 0
    assert eligible["session_id"].tolist() == ["s1", "s4"]


def test_numeric_session_ids_fill_the_matrix() -> None:
    observations = pd.DataFrame({
        "track_uid": "a", "roi_id": 1, "session_index": [0, 1], "session_id": [20260511, 20260512],
        "ratio_qc_pass": True, "green_fit_signed_distance": [1.0, 2.0],
    })
    matrices = build_trajectory_matrices(observations, ["20260511", "20260512"])
    assert matrices["raw"][["20260511", "20260512"]].to_numpy().tolist() == [[1.0, 2.0]]
