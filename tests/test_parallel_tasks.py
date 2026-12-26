from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from parallel_tasks import run_tasks
from run_matched_roi_quick_view import _tracks_from_raw_table, render_ranked_roi_batch
from test_run_weekly_matched_output_quick_plots import _build_ranked_fallback_fixture


def _describe(value: int) -> tuple[int, int]:
    if value < 0:
        raise ValueError("negative task")
    return value * 2, os.getpid()


def test_run_tasks_keeps_order_and_uses_processes_only_when_asked() -> None:
    serial = run_tasks(_describe, range(5))
    parallel = run_tasks(_describe, range(5), workers=2)
    assert [value for value, _ in serial] == [value for value, _ in parallel] == [0, 2, 4, 6, 8]
    assert {pid for _, pid in serial} == {os.getpid()}
    assert os.getpid() not in {pid for _, pid in parallel}
    assert run_tasks(_describe, [], workers=4) == []


def test_run_tasks_reports_worker_errors() -> None:
    with pytest.raises(ValueError, match="negative task"):
        run_tasks(_describe, [1, -1], workers=2)


def test_ranked_views_do_not_depend_on_worker_count(tmp_path: Path) -> None:
    sessions, tracks, features = _build_ranked_fallback_fixture(tmp_path)
    for workers in (1, 2):
        output = tmp_path / f"workers_{workers}"
        output.mkdir()
        render_ranked_roi_batch(
            specs=[("t1", output / "1.png"), ("t2", output / "2.png")],
            tracks_table=tracks, session_table=sessions, feature_table=features, workers=workers,
        )
    for name in ("1.png", "2.png", "1_metadata.csv", "2_metadata.csv"):
        assert (tmp_path / "workers_1" / name).read_bytes() == (tmp_path / "workers_2" / name).read_bytes()


def test_tracks_from_raw_table_places_each_label_in_its_session() -> None:
    rows = [("t1", 1, "s0", 7), ("t1", 1, "s2", 9), ("t2", 2, "s1", 4)]
    raw = pd.DataFrame([
        {"match_policy": "graph", "cluster_id": cluster, "roi_id": cluster, "track_uid": uid,
         "session_id": session, "session_roi_label": label, "channel": channel}
        for uid, cluster, session, label in rows for channel in ("green", "red")
    ])
    tracks = _tracks_from_raw_table(raw, "graph").set_index("track_uid")
    labels = tracks[["s0_roi", "s1_roi", "s2_roi"]]
    assert labels.loc["t1"].fillna(0).tolist() == [7, 0, 9]
    assert labels.loc["t2"].fillna(0).tolist() == [0, 4, 0]
