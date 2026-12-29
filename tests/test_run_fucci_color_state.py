import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from run_fucci_color_state import run_color_state
from run_fucci_state_analysis import run_state_analysis


def _master_run(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "master"
    extraction = root / "extraction"
    extraction.mkdir(parents=True)
    session_ids = ["s0", "s1", "s2"]
    native_rows = []
    for session_index, session_id in enumerate(session_ids):
        for roi in range(60):
            red = 20 + roi
            native_rows.append({"session_id": session_id, "session_index": session_index, "day": session_index, "acquisition_date": f"2026-01-{session_index + 1:02d}", "elapsed_days": session_index, "red": red, "green": 5 + 0.25 * red + (roi % 3) * 0.1, "ratio_qc_pass": True})
    pd.DataFrame(native_rows).to_csv(extraction / "matched_session_population_roi_metrics.csv", index=False)
    matched = pd.DataFrame({"match_policy": "graph", "track_uid": "track1", "roi_id": 1, "session_id": session_ids, "session_index": [0, 1, 2], "acquisition_date": ["2026-01-01", "2026-01-02", "2026-01-03"], "elapsed_days": [0, 1, 2], "green": [10.0, 4.0, 3.0], "red": [20.0, 20.0, 20.0], "ratio_qc_pass": True})
    matched.to_csv(extraction / "matched_roi_log_ratio_metrics_all_observed.csv", index=False)
    pd.DataFrame({"match_policy": "graph", "roi_id": [1, 1, 1], "session_index": [0, 1, 2], "geometry_qc_pass": True}).to_csv(extraction / "matched_roi_geometry_qc_long.csv", index=False)
    pd.DataFrame({"match_policy": "graph", "track_uid": ["track1"], "roi_id": [1]}).to_csv(extraction / "matched_track_qc_summary.csv", index=False)
    (extraction / "run_log.json").write_text(json.dumps({"analysis_version": "0.3.1", "normalization": {"population": "all_valid_session_rois"}}))
    (root / "run_manifest.json").write_text(json.dumps({"project": {"mouse_id": "Tri_1", "laser_nm": 1050}, "manifest": {"session_ids": session_ids}}))
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"schema_version": "fucci_dead_color_reference_v1", "spread": {"reference_robust_sd_log2": 0.2}, "fit": {"min_fit_rois": 50, "bandwidth_scale": 0.6}, "state_thresholds_z": {}}))
    return root, reference


def test_color_state_output_is_additive_and_protected(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    result = run_color_state(root, reference)
    output = Path(result["output_paths"]["observations"]).parent.parent
    assert (output / "run_manifest.json").is_file()
    scored = pd.read_csv(output / "normalization/matched_roi_color_state_all_observed.csv")
    native = pd.read_csv(output / "normalization/session_population_eclipse_state.csv")
    occupancy = pd.read_csv(output / "normalization/eclipse_state_occupancy_by_session.csv")
    matched_occupancy = pd.read_csv(output / "normalization/matched_only_eclipse_state_occupancy_by_session.csv")
    assert {"predicted_green_modal", "eclipse_ratio", "log2_eclipse_ratio", "eclipse_deviation_log2", "eclipse_z"}.issubset(scored.columns)
    assert len(scored) == 3
    assert len(native) == 180
    assert occupancy["n_valid_observations"].tolist() == [60, 60, 60]
    assert matched_occupancy["n_valid_observations"].sum() == 3
    assert occupancy["pct_strong_low"].sum() != matched_occupancy["pct_strong_low"].sum()
    assert output != root / "extraction"
    with pytest.raises(FileExistsError):
        run_color_state(root, reference)
    with pytest.raises(ValueError, match="protected"):
        run_color_state(root, reference, output_dir=tmp_path, overwrite=True)
    with pytest.raises(ValueError, match="dangerous"):
        run_color_state(root, reference, output_dir="/", overwrite=True)


def test_state_analysis_writes_color_z_trajectory_and_pca_outputs(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    with pytest.raises(ValueError, match="dangerous"):
        run_state_analysis("/", overwrite=True)
    result = run_color_state(root, reference)
    output = Path(result["output_paths"]["observations"]).parent.parent
    moved = tmp_path / "moved_master"
    shutil.copytree(root, moved)
    other = tmp_path / "other_master"
    shutil.copytree(root, other)
    other_manifest = json.loads((other / "run_manifest.json").read_text())
    other_manifest["different_run"] = True
    (other / "run_manifest.json").write_text(json.dumps(other_manifest))
    moved_output = moved / "postprocess/fucci_color_state"
    run_state_analysis(moved_output, event_min_sessions=2)
    assert (moved_output / "trajectory/color_z_trajectory_matrix.csv").is_file()
    assert (moved_output / "pca/color_z_pca_scores.csv").is_file()
    assert (moved_output / "events/color_state_entry_events.csv").is_file()
    analysis_log = json.loads((moved_output / "state_analysis_run_log.json").read_text())
    assert analysis_log["source_resolution"] == "structural"
    with pytest.raises(ValueError, match="does not match"):
        run_state_analysis(moved_output, run_dir=other, event_min_sessions=2, overwrite=True)


def test_overwrite_only_replaces_an_earlier_color_state_output(tmp_path: Path, monkeypatch) -> None:
    root, reference = _master_run(tmp_path)
    for folder in (root / "matching", root / "extraction", root / "matching" / "new"):
        folder.mkdir(exist_ok=True)
        (folder / "keep.csv").write_text("mine")
        with pytest.raises(ValueError, match="protected"):
            run_color_state(root, reference, output_dir=folder, overwrite=True)
        assert (folder / "keep.csv").read_text() == "mine"

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.csv").write_text("mine")
    with pytest.raises(ValueError, match="not an earlier output"):
        run_color_state(root, reference, output_dir=unrelated, overwrite=True)
    assert (unrelated / "keep.csv").read_text() == "mine"

    output = tmp_path / "states"
    run_color_state(root, reference, output_dir=output)
    (output / "stale.csv").write_text("old")
    result = run_color_state(root, reference, output_dir=output, overwrite=True)
    assert not (output / "stale.csv").exists()
    assert all(Path(path).is_file() for path in result["output_paths"].values())

    def fail(*_args, **_kwargs):
        raise RuntimeError("disk full")

    manifest = (output / "run_manifest.json").read_text()
    monkeypatch.setattr("run_fucci_color_state.plot_color_z_distribution", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        run_color_state(root, reference, output_dir=output, overwrite=True)
    assert (output / "run_manifest.json").read_text() == manifest
    assert not list(tmp_path.glob(".states*"))


@pytest.mark.parametrize("table", [
    "extraction/matched_session_population_roi_metrics.csv",
    "extraction/matched_roi_geometry_qc_long.csv",
    "postprocess/fucci_color_state/normalization/matched_roi_color_state_all_observed.csv",
])
def test_state_analysis_refuses_tables_changed_since_scoring(tmp_path: Path, table: str) -> None:
    root, reference = _master_run(tmp_path)
    run_color_state(root, reference)
    path = root / table
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match=path.name):
        run_state_analysis(root / "postprocess/fucci_color_state", event_min_sessions=2)


def test_session_with_too_few_rois_is_left_out_with_a_reason(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    native_path = root / "extraction" / "matched_session_population_roi_metrics.csv"
    native = pd.read_csv(native_path)
    native = native.loc[native["session_id"].ne("s1") | (native.groupby("session_id").cumcount() < 10)]
    native.to_csv(native_path, index=False)

    log = run_color_state(root, reference)
    output = root / "postprocess/fucci_color_state"
    assert len(log["warnings"]) == 1 and "s1" in log["warnings"][0] and "found 10" in log["warnings"][0]
    fits = pd.read_csv(output / "normalization/color_state_session_fits.csv").set_index("session_id")
    assert fits["fit_status"].to_dict() == {"s0": "valid", "s1": "not_estimable", "s2": "valid"}
    assert np.isnan(fits.loc["s1", "modal_slope"]) and fits.loc["s1", "n_fit_rois"] == 10
    scored = pd.read_csv(output / "normalization/matched_roi_color_state_all_observed.csv").set_index("session_id")
    assert scored["eclipse_z"].notna().to_dict() == {"s0": True, "s1": False, "s2": True}
    assert scored.loc["s1", "eclipse_state_qc_reason"] == "session_fit_not_estimable"

    run_state_analysis(output, event_min_sessions=2)
    loadings = pd.read_csv(output / "pca/color_z_pca_loadings.csv")
    assert set(loadings["session_id"]) == {"s0", "s2"}
    trajectories = pd.read_csv(output / "trajectory/color_z_trajectory_matrix.csv")
    assert trajectories["s1"].isna().all()
    assert json.loads((output / "state_analysis_run_log.json").read_text())["sessions_without_fit"] == ["s1"]


def test_color_state_fails_when_no_session_can_be_fit(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    native_path = root / "extraction" / "matched_session_population_roi_metrics.csv"
    native = pd.read_csv(native_path)
    native.loc[native.groupby("session_id").cumcount() < 10].to_csv(native_path, index=False)
    with pytest.raises(ValueError, match="No session could be fit"):
        run_color_state(root, reference)


def test_state_analysis_leaves_geometry_failures_out_of_events(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    # A second, steady track keeps one complete case for PCA when the first loses a session.
    for name, changes in (
        ("matched_roi_log_ratio_metrics_all_observed.csv", {"track_uid": "track2", "roi_id": 2, "green": 10.0}),
        ("matched_roi_geometry_qc_long.csv", {"roi_id": 2}),
        ("matched_track_qc_summary.csv", {"track_uid": "track2", "roi_id": 2}),
    ):
        table = pd.read_csv(root / "extraction" / name)
        pd.concat([table, table.assign(**changes)], ignore_index=True).to_csv(root / "extraction" / name, index=False)
    run_color_state(root, reference)
    output = root / "postprocess/fucci_color_state"
    run_state_analysis(output, event_min_sessions=2)
    assert pd.read_csv(output / "events/color_state_entry_events.csv")["onset_session_id"].tolist() == ["s1"]

    geometry_path = root / "extraction/matched_roi_geometry_qc_long.csv"
    geometry = pd.read_csv(geometry_path)
    geometry["geometry_qc_pass"] = ~(geometry["roi_id"].eq(1) & geometry["session_index"].eq(1))
    geometry.to_csv(geometry_path, index=False)
    run_color_state(root, reference, overwrite=True)
    run_state_analysis(output, event_min_sessions=2)
    assert pd.read_csv(output / "events/color_state_entry_events.csv")["onset_session_id"].tolist() == ["s2"]


@pytest.mark.parametrize("failed_sessions, onsets", [([1], ["s2"]), ([1, 2], []), ([0, 1, 2], [])])
def test_state_analysis_saves_events_when_no_track_is_complete(tmp_path: Path, failed_sessions: list[int], onsets: list[str]) -> None:
    root, reference = _master_run(tmp_path)
    run_color_state(root, reference)
    output = root / "postprocess/fucci_color_state"
    run_state_analysis(output, event_min_sessions=2)
    figures = [output / "plots/pca_pc1_pc2.png", output / "plots/pca_loadings_vs_elapsed_days.png"]
    assert all(path.is_file() for path in figures)
    assert json.loads((output / "pca/color_z_pca_run_log.json").read_text())["status"] == "completed"

    # Rerun only the state analysis, so the figures of the first analysis are still there.
    scored_path = output / "normalization/matched_roi_color_state_all_observed.csv"
    scored = pd.read_csv(scored_path)
    scored["geometry_qc_pass"] = ~scored["session_index"].isin(failed_sessions)
    scored.to_csv(scored_path, index=False)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("output_table_sha256")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.warns(RuntimeWarning, match="PCA skipped: no track has a usable score in all 3 fitted sessions"):
        log = run_state_analysis(output, event_min_sessions=2, overwrite=True)

    assert log["pca"]["status"] == "skipped"
    assert log["row_counts"]["complete_cases"] == 0
    assert [path.name for path in (output / "pca").iterdir()] == ["color_z_pca_run_log.json"]
    assert not any(path.exists() for path in figures)
    assert pd.read_csv(output / "events/color_state_entry_events.csv")["onset_session_id"].tolist() == onsets
    assert (output / "events/middle_to_low_event_summary.csv").is_file()
    assert (output / "plots/middle_to_low_event_triggered_color_z.png").is_file()


def test_state_analysis_skips_pca_when_no_session_could_be_fitted(tmp_path: Path) -> None:
    root, reference = _master_run(tmp_path)
    run_color_state(root, reference)
    output = root / "postprocess/fucci_color_state"
    for name, columns in (("color_state_session_fits.csv", ["modal_slope"]), ("matched_roi_color_state_all_observed.csv", ["eclipse_z", "color_z"])):
        path = output / "normalization" / name
        table = pd.read_csv(path)
        table[[column for column in columns if column in table]] = float("nan")
        table.to_csv(path, index=False)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("output_table_sha256")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.warns(RuntimeWarning, match="PCA skipped"):
        log = run_state_analysis(output, event_min_sessions=2)
    assert log["row_counts"]["complete_cases"] == 0
    assert log["row_counts"]["entry_events"] == 0


def test_state_analysis_replaces_only_its_own_files_and_only_when_it_succeeds(tmp_path: Path, monkeypatch) -> None:
    root, reference = _master_run(tmp_path)
    run_color_state(root, reference)
    output = root / "postprocess/fucci_color_state"
    run_state_analysis(output, event_min_sessions=2)
    (output / "events/manual_annotations.csv").write_text("mine")
    before = {path: path.read_bytes() for path in sorted(output.rglob("*")) if path.is_file()}

    with pytest.raises(ValueError, match="event_min_sessions must be at least 1"):
        run_state_analysis(output, event_min_sessions=0, overwrite=True)

    def fail(*_args, **_kwargs):
        raise RuntimeError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("run_fucci_state_analysis.plot_event_summary", fail)
        with pytest.raises(RuntimeError, match="disk full"):
            run_state_analysis(output, event_min_sessions=2, overwrite=True)
    assert {path: path.read_bytes() for path in sorted(output.rglob("*")) if path.is_file()} == before

    log = run_state_analysis(output, event_min_sessions=3, overwrite=True)
    assert log["events"]["min_usable_sessions"] == 3
    assert json.loads((output / "state_analysis_run_log.json").read_text())["events"]["min_usable_sessions"] == 3
    assert (output / "events/manual_annotations.csv").read_text() == "mine"
    assert not list(output.glob(".state_analysis_partial*"))
