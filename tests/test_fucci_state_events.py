import pandas as pd

from fucci_state_events import (
    build_event_aligned_observations,
    detect_middle_entry_events,
    summarize_event_aligned_observations,
)


def _observations(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "match_policy": "graph", "track_uid": "track1", "roi_id": 1,
        "session_index": range(len(values)), "session_id": [f"s{i}" for i in range(len(values))],
        "elapsed_days": [0, 2, 5, 9, 12, 20, 24, 28, 31][:len(values)], "color_z": values,
        "color_state_qc_pass": True,
    })


def test_transition_zones_create_hysteretic_entries_and_retain_repeats() -> None:
    observations = _observations([0, -1.5, -2.5, -0.5, -1.5, -2.2, 0, 1.5, 2.5])
    events = detect_middle_entry_events(observations, min_usable_sessions=8)
    assert events["event_type"].tolist() == ["middle_to_low", "middle_to_low", "middle_to_high"]
    assert events["event_rank_within_roi_direction"].tolist() == [1, 2, 1]
    assert events["onset_session_index"].tolist() == [2, 5, 8]
    aligned = build_event_aligned_observations(observations, events)
    summary = summarize_event_aligned_observations(aligned, events=events)
    assert summary["n_events_contributing"].max() == 2
    assert aligned.loc[aligned["event_id"].eq(events.iloc[0]["event_id"]), "relative_elapsed_days"].iloc[0] == -5


def test_low_to_high_is_not_a_middle_entry() -> None:
    events = detect_middle_entry_events(_observations([-2.5, 2.5] + [0] * 6), min_usable_sessions=8)
    assert events.empty


def test_failed_observations_neither_start_nor_support_events() -> None:
    observations = _observations([0, -4, 0, -4])
    observations["color_state_qc_pass"] = [True, False, False, True]
    events = detect_middle_entry_events(observations, min_usable_sessions=2)
    assert events["onset_session_index"].tolist() == [3]
    assert events["previous_core_session_index"].tolist() == [0]
    aligned = build_event_aligned_observations(observations, events)
    assert len(aligned) == 4
    assert aligned["color_z"].notna().tolist() == [True, False, False, True]


def test_events_skip_observations_that_failed_geometry_qc() -> None:
    observations = _observations([0, -4, 0, -4])
    assert detect_middle_entry_events(observations, min_usable_sessions=4)["onset_session_index"].tolist() == [1, 3]
    unevaluated = observations.assign(geometry_qc_pass=float("nan"))
    assert detect_middle_entry_events(unevaluated, min_usable_sessions=4)["onset_session_index"].tolist() == [1, 3]

    checked = observations.assign(geometry_qc_pass=[True, False, True, True])
    events = detect_middle_entry_events(checked, min_usable_sessions=3)
    assert events["onset_session_index"].tolist() == [3]
    assert events["n_usable_sessions_for_track"].tolist() == [3]
    aligned = build_event_aligned_observations(checked, events)
    assert aligned["eclipse_z"].notna().tolist() == [True, False, True, True]
    assert detect_middle_entry_events(checked, min_usable_sessions=4).empty


def test_event_summary_pools_all_events_at_the_same_offset_of_its_axis() -> None:
    # Both tracks enter Low; 7 days later is one session away for one and two for the other.
    first = _observations([0, -3, -3]).assign(elapsed_days=[0, 3, 10])
    second = _observations([0, -3, -4, -5]).assign(track_uid="track2", elapsed_days=[0, 3, 8, 10])
    observations = pd.concat([first, second], ignore_index=True)
    events = detect_middle_entry_events(observations, min_usable_sessions=2)
    aligned = build_event_aligned_observations(observations, events)
    by_day = summarize_event_aligned_observations(aligned, axis="elapsed_days", events=events).set_index("relative_elapsed_days")
    by_session = summarize_event_aligned_observations(aligned, axis="session_index", events=events).set_index("relative_session_index")
    assert by_day.index.tolist() == [-3, 0, 5, 7]
    assert by_day["n_events_contributing"].tolist() == [2, 2, 1, 2]
    assert by_session.index.tolist() == [-1, 0, 1, 2]
    assert by_session["n_events_contributing"].tolist() == [2, 2, 2, 1]
