from __future__ import annotations

import csv
from dataclasses import replace
from datetime import date, datetime, timedelta
import json
import numpy as np
import pandas as pd
from pathlib import Path

import pytest
import tifffile

import run_daywise_master_pipeline as master
from run_daywise_master_pipeline import (
    MasterPipelineConfig,
    SessionSelection,
    _parse_session_selection,
    _select_session_records,
    _validate_selected_plan_ready,
    _session_selection_provenance,
    _verify_resume_session_selection,
    _has_current_extraction,
    _write_selected_session_manifest,
    _format_duration,
    parse_args,
)
from run_matched_roi_quick_view import select_render_z_indices
from session_manifest import SessionRecord, load_session_manifest


def test_run_daywise_master_pipeline_parse_args_and_defaults() -> None:
    args = parse_args(
        [
            "--dataset",
            "/tmp/dataset",
            "--manifest",
            "/tmp/daywise_session_manifest.csv",
        ]
    )

    assert args.dataset == "/tmp/dataset"
    assert args.manifest == "/tmp/daywise_session_manifest.csv"
    assert args.plot_columns == 7
    assert args.top_n == 30
    assert args.segmentation_qc_mode == "all_required"
    assert args.overwrite is False
    assert args.resume is False
    assert args.sessions is None
    assert args.pair_workers == 1
    assert args.registration_mode == "image_affine_local"
    assert args.registration_smoothing_um == 15.0
    assert args.skip_ranked_roi_views is False
    assert args.ranked_roi_z_radius == 3
    assert args.render_z_radius == 0
    assert args.trajectory_min_sessions == 2
    assert args.require_acquisition_settings_consistent is False


def test_resume_requires_current_normalization_provenance(tmp_path: Path) -> None:
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    for name in ("matched_roi_log_ratio_metrics_complete.csv", "matched_daywise_green_red_linear_fit_summary.csv"):
        (extraction / name).touch()
    assert not _has_current_extraction(extraction)
    (extraction / "run_log.json").write_text(json.dumps({"analysis_version": "0.3.0", "normalization": {"population": "all_valid_session_rois"}}))
    for name in ("matched_session_population_roi_metrics.csv", "matched_session_population_signal_qc_summary.csv", "matched_roi_metrics_with_session_normalized_residuals_all_observed.csv", "matched_roi_trajectory_eligibility.csv", "primary_final_tracks.csv", "matched_roi_metrics_primary_final.csv", "policy_status.csv"):
        (extraction / name).touch()
    assert not _has_current_extraction(extraction)
    (extraction / "run_log.json").write_text(json.dumps({"analysis_version": "0.3.2", "normalization": {"population": "fit_clean_signal_valid_session_rois"}}))
    assert not _has_current_extraction(extraction)
    for name in ("session_coverage_fit_qc.csv", "longest_supported_window.json", "matched_roi_tracks_longest_supported_window.csv", "matched_roi_metrics_longest_supported_window.csv"):
        (extraction / name).touch()
    (extraction / "run_log.json").write_text(json.dumps({
        "analysis_version": "0.3.4", "normalization": {"population": "fit_clean_signal_valid_session_rois"},
        "output_paths": {"policy_status": "/elsewhere/policy_status.csv", "note": "configured", "extra": "/elsewhere/extra.csv"},
    }))
    for name in ("session_manifest_resolved.csv", "matched_roi_intensity_results_raw.csv", "matched_roi_geometry_qc_long.csv", "matched_track_qc_summary.csv", "matched_roi_log_ratio_metrics_all_observed.csv", "matched_roi_trajectory_observations_eligible.csv"):
        assert not _has_current_extraction(extraction)
        (extraction / name).touch()
    assert not _has_current_extraction(extraction)  # a table the extraction recorded is missing
    (extraction / "extra.csv").touch()
    assert _has_current_extraction(extraction)


def test_partial_fit_plots_keep_unavailable_sessions_and_empty_metrics(tmp_path: Path) -> None:
    from run_daywise_green_red_linear_fit_summary import (
        plot_daywise_scatter_summary,
        plot_fit_parameter_summary,
    )

    fit = pd.DataFrame({
        "day": [0, 1], "session_index": [0, 1],
        "session_id": ["session_0", "session_1"],
        "acquisition_date": ["2026-01-01", "2026-01-02"],
        "elapsed_days": [0, 1], "n_rois": [0, 3],
        "slope": [np.nan, 1.5], "intercept": [np.nan, 2.0],
        "r_squared": [np.nan, 0.9], "slope_ci_low": [np.nan, 1.0],
        "slope_ci_high": [np.nan, 2.0], "intercept_ci_low": [np.nan, 1.0],
        "intercept_ci_high": [np.nan, 3.0],
        "fit_status": ["not_estimable", "valid"],
        "fit_reason": ["no_rois", ""],
    })
    native_metrics = pd.DataFrame(columns=["day", "red", "green", "red_signal_qc_pass", "green_signal_qc_pass"])
    scatter = tmp_path / "scatter.png"
    parameters = tmp_path / "parameters.png"
    wrapped = tmp_path / "wrapped.png"
    plot_daywise_scatter_summary(native_metrics, fit, scatter, start_date="20260101")
    plot_fit_parameter_summary(fit, parameters, roi_metrics=native_metrics, start_date="20260101")

    native_metrics.to_csv(tmp_path / "native.csv", index=False)
    fit.to_csv(tmp_path / "fit.csv", index=False)
    master.plot_wrapped_daywise_linear_relationships(
        tmp_path / "native.csv", tmp_path / "fit.csv", wrapped,
        start_date="20260101", max_columns=2,
    )
    assert scatter.is_file() and scatter.stat().st_size > 0
    assert parameters.is_file() and parameters.stat().st_size > 0
    assert wrapped.is_file() and wrapped.stat().st_size > 0


def test_run_daywise_master_pipeline_config_defaults() -> None:
    config = MasterPipelineConfig(dataset="/tmp/dataset", manifest="/tmp/manifest.csv")

    assert config.dataset == "/tmp/dataset"
    assert config.manifest == "/tmp/manifest.csv"
    assert config.plot_columns == 7
    assert config.top_n == 30
    assert config.segmentation_qc_mode == "all_required"
    assert config.skip_ranked_roi_views is False
    assert config.ranked_roi_z_radius == 3
    assert config.render_z_radius == 0
    assert config.pair_workers == 1
    assert config.registration_mode == "image_affine_local"
    assert config.registration_smoothing_um == 15.0


def _build_records(tmp_path: Path, count: int = 6) -> list[SessionRecord]:
    records: list[SessionRecord] = []
    for index in range(count):
        session_dir = tmp_path / f"session_{index}"
        session_dir.mkdir(parents=True)
        mask_path = session_dir / "mask.tif"
        red_path = session_dir / "red.tif"
        green_path = session_dir / "green.tif"
        for path in (mask_path, red_path, green_path):
            path.write_bytes(b"test")
        records.append(
            SessionRecord(
                session_index=index,
                session_id=f"session_{index}",
                acquisition_date=date(2026, 5, 11) + timedelta(days=index),
                mask_path=mask_path.resolve(),
                red_image_path=red_path.resolve(),
                green_image_path=green_path.resolve(),
                required=True,
            )
        )
    return records


def test_run_daywise_master_pipeline_parser_accepts_ranked_roi_options() -> None:
    args = parse_args(
        [
            "--dataset",
            "/tmp/dataset",
            "--manifest",
            "/tmp/manifest.csv",
            "--skip-ranked-roi-views",
            "--ranked-roi-z-radius",
            "0",
        ]
    )
    assert args.skip_ranked_roi_views is True
    assert args.ranked_roi_z_radius == 0


def test_run_daywise_master_pipeline_parser_accepts_render_z_radius() -> None:
    args = parse_args([
        "--dataset", "/tmp/dataset", "--manifest", "/tmp/manifest.csv",
        "--render-z-radius", "1",
    ])
    assert args.render_z_radius == 1


def test_render_z_indices_clip_to_stack_boundaries() -> None:
    assert select_render_z_indices(5, 11, 0) == (5,)
    assert select_render_z_indices(5, 11, 1) == (4, 5, 6)
    assert select_render_z_indices(0, 11, 1) == (0, 1)
    assert select_render_z_indices(10, 11, 1) == (9, 10)


def test_master_duration_formatting() -> None:
    assert _format_duration(0) == "00:00:00"
    assert _format_duration(11) == "00:00:11"
    assert _format_duration(61) == "00:01:01"
    assert _format_duration(3025) == "00:50:25"


def test_run_daywise_master_pipeline_rejects_negative_ranked_roi_z_radius() -> None:
    with pytest.raises(ValueError, match="ranked_roi_z_radius"):
        master.run_master_pipeline(
            MasterPipelineConfig(
                dataset="/tmp/dataset",
                manifest="/tmp/manifest.csv",
                ranked_roi_z_radius=-1,
            )
        )


def test_run_daywise_master_pipeline_rejects_negative_render_z_radius() -> None:
    with pytest.raises(ValueError, match="render_z_radius"):
        master.run_master_pipeline(
            MasterPipelineConfig(
                dataset="/tmp/dataset",
                manifest="/tmp/manifest.csv",
                render_z_radius=-1,
            )
        )


def test_run_daywise_master_pipeline_parser_accepts_sessions() -> None:
    args = parse_args(["--dataset", "/tmp/dataset", "--manifest", "/tmp/manifest.csv", "--sessions", "first:5"])
    assert args.sessions == "first:5"


def test_parse_session_selection() -> None:
    assert _parse_session_selection(None) == SessionSelection("all", None, None)
    assert _parse_session_selection(" first:5 ") == SessionSelection("first", 5, "first:5")
    assert _parse_session_selection("last:5") == SessionSelection("last", 5, "last:5")

    for value in ("first:0", "last:1", "first:-5", "5", "middle:5", "first:abc", "first:5:2"):
        with pytest.raises(ValueError, match="--sessions"):
            _parse_session_selection(value)


def test_select_session_records_preserves_source_order_and_rejects_oversized(tmp_path: Path) -> None:
    records = _build_records(tmp_path)
    assert [record.session_index for record in _select_session_records(records, _parse_session_selection("first:3"))] == [0, 1, 2]
    assert [record.session_index for record in _select_session_records(records, _parse_session_selection("last:3"))] == [3, 4, 5]
    with pytest.raises(ValueError, match="contains only 6 sessions"):
        _select_session_records(records, _parse_session_selection("first:7"))


def test_plan_readiness_checks_only_the_selected_subset(tmp_path: Path) -> None:
    plan = tmp_path / "session_manifest_plan.csv"
    plan.write_text(
        "session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required,status\n"
        + "\n".join(
            f"{index},s{index},2026-08-{index + 1:02d},/missing/mask{index},/missing/red{index},/missing/green{index},true,"
            f"{'segmentation_required' if index == 5 else 'ready'}"
            for index in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    records = load_session_manifest(plan, check_paths=False)

    _validate_selected_plan_ready(plan, _select_session_records(records, _parse_session_selection("first:5")))
    with pytest.raises(FileNotFoundError, match="2026-08-06: segmentation_required"):
        _validate_selected_plan_ready(plan, _select_session_records(records, _parse_session_selection("last:2")))


def test_subset_default_run_names_reflect_selected_scope(tmp_path: Path) -> None:
    records = _build_records(tmp_path)
    source_meta = master._records_metadata(records)
    first_selection = _parse_session_selection("first:3")
    last_selection = _parse_session_selection("last:3")

    first_name = master._default_run_name(
        Path("dataset"),
        master._records_metadata(_select_session_records(records, first_selection)),
        first_selection,
    )
    last_name = master._default_run_name(
        Path("dataset"),
        master._records_metadata(_select_session_records(records, last_selection)),
        last_selection,
    )
    all_name = master._default_run_name(Path("dataset"), source_meta, _parse_session_selection(None))

    assert "20260511_to_20260513_3s_first3" in first_name
    assert "20260514_to_20260516_3s_last3" in last_name
    assert first_name != last_name
    assert all_name == "dataset_20260511_to_20260516_6s_graph_affine_balanced_image_affine_local"


def test_selected_manifest_reindexes_and_preserves_resolved_paths(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    records = _build_records(source_dir)
    source_manifest = source_dir / "manifest.csv"
    source_manifest.write_text(
        "session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required\n"
        + "\n".join(
            f"{record.session_index},{record.session_id},{record.acquisition_date.isoformat()},"
            f"{record.mask_path.relative_to(source_dir)},"
            f"{record.red_image_path.relative_to(source_dir)},"
            f"{record.green_image_path.relative_to(source_dir)},true"
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )
    source_records = load_session_manifest(source_manifest)
    selected = _select_session_records(source_records, _parse_session_selection("last:3"))
    selected_manifest = tmp_path / "run" / "selected_session_manifest.csv"

    _write_selected_session_manifest(selected_manifest, selected)
    loaded = load_session_manifest(selected_manifest)

    assert [record.session_index for record in loaded] == [0, 1, 2]
    assert [record.session_id for record in loaded] == ["session_3", "session_4", "session_5"]
    assert [record.mask_path for record in loaded] == [record.mask_path for record in selected]
    assert [record.red_image_path for record in loaded] == [record.red_image_path for record in selected]
    assert [record.green_image_path for record in loaded] == [record.green_image_path for record in selected]
    rows = selected_manifest.read_text(encoding="utf-8").splitlines()
    assert rows[0].split(",")[1] == "source_session_index"
    assert [row.split(",")[1] for row in rows[1:]] == ["3", "4", "5"]
    assert all(row.rsplit(",", 1)[-1] == "true" for row in rows[1:])


def test_last_eleven_of_twelve_excludes_first_source_and_reindexes(tmp_path: Path) -> None:
    base_records = _build_records(tmp_path, count=12)
    source_records = [
        SessionRecord(
            session_index=index,
            session_id=f"Fucci-Tri_5_session_{index:02d}",
            acquisition_date=date(2026, 9, 24) + timedelta(days=round(index * 20 / 11)),
            mask_path=record.mask_path,
            red_image_path=record.red_image_path,
            green_image_path=record.green_image_path,
            required=record.required,
        )
        for index, record in enumerate(base_records)
    ]
    selection = _parse_session_selection("last:11")
    selected = _select_session_records(source_records, selection)

    assert source_records[0].acquisition_date == date(2026, 9, 24)
    assert [record.session_index for record in selected] == list(range(1, 12))
    assert [record.session_id for record in selected] == [
        f"Fucci-Tri_5_session_{index:02d}" for index in range(1, 12)
    ]

    effective_manifest = tmp_path / "run" / "selected_session_manifest.csv"
    _write_selected_session_manifest(effective_manifest, selected)
    loaded = load_session_manifest(effective_manifest)
    with effective_manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [record.session_index for record in loaded] == list(range(11))
    assert [int(row["source_session_index"]) for row in rows] == list(range(1, 12))
    assert [row["session_id"] for row in rows] == [record.session_id for record in selected]
    provenance = _session_selection_provenance(
        selection,
        source_records,
        selected,
        master._sha256_bytes(effective_manifest.read_bytes()),
    )
    assert provenance["selected_source_session_indices"] == list(range(1, 12))
    assert provenance["selected_session_ids"] == [record.session_id for record in selected]


def test_resume_rejects_different_effective_selection(tmp_path: Path) -> None:
    records = _build_records(tmp_path)
    first = _select_session_records(records, _parse_session_selection("first:3"))
    last = _select_session_records(records, _parse_session_selection("last:3"))
    run_dir = tmp_path / "run"
    effective_manifest = run_dir / "selected_session_manifest.csv"
    _write_selected_session_manifest(effective_manifest, first)
    first_selection = _session_selection_provenance(
        _parse_session_selection("first:3"), records, first, master.file_sha256(effective_manifest)
    )
    (run_dir / "session_selection.json").write_text(json.dumps(first_selection), encoding="utf-8")
    last_manifest_bytes = master._selected_manifest_csv_bytes(last)
    last_selection = _session_selection_provenance(
        _parse_session_selection("last:3"), records, last, master._sha256_bytes(last_manifest_bytes)
    )

    with pytest.raises(ValueError, match="differs"):
        _verify_resume_session_selection(
            run_dir,
            expected_selection=last_selection,
            effective_manifest_path=effective_manifest,
            expected_manifest_sha256=last_selection["effective_manifest_sha256"],
        )


def test_master_pipeline_passes_same_effective_manifest_to_matching_and_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _build_records(tmp_path / "source")
    source_manifest = tmp_path / "source_manifest.csv"
    source_manifest.parent.mkdir(parents=True, exist_ok=True)
    source_manifest.write_text(
        "session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required\n"
        + "\n".join(
            f"{record.session_index},{record.session_id},{record.acquisition_date.isoformat()},"
            f"{record.mask_path},{record.red_image_path},{record.green_image_path},true"
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    output_root = tmp_path / "runs"
    seen: dict[str, object] = {}

    def fake_matching(**kwargs: object) -> Path:
        seen["matching_manifest"] = kwargs["manifest_path"]
        return Path(kwargs["output_dir"])

    def fake_extraction(config: object, *, workers: int) -> Path:
        seen["extraction_manifest"] = getattr(config, "manifest")
        return tmp_path / "temporary_extraction"

    monkeypatch.setattr(master, "run_daywise_graph_matching", fake_matching)
    monkeypatch.setattr(
        master,
        "annotate_graph_affine_agreement",
        lambda _path: {"n_consensus_accepted_edges": 0, "n_graph_only_accepted_edges": 0},
    )
    monkeypatch.setattr(master, "run_daywise_matched_roi_pipeline", fake_extraction)
    monkeypatch.setattr(
        master,
        "_relocate_extraction_output",
        lambda _source, target: target,
    )
    monkeypatch.setattr(
        master,
        "annotate_extraction_outputs",
        lambda _path, _tracks, *, workers: {"n_consensus_tracks": 0, "n_graph_only_tracks": 0},
    )
    monkeypatch.setattr(master, "plot_wrapped_daywise_linear_relationships", lambda **_kwargs: None)

    run_dir = master.run_master_pipeline(
        MasterPipelineConfig(
            dataset=str(dataset_dir),
            manifest=str(source_manifest),
            output_root=str(output_root),
            run_name="subset-test",
            sessions="last:3",
            skip_quick_plots=True,
            skip_ranked_roi_views=True,
        )
    )

    expected_manifest = run_dir / "selected_session_manifest.csv"
    assert Path(seen["matching_manifest"]) == expected_manifest
    assert Path(str(seen["extraction_manifest"])) == expected_manifest
    assert (run_dir / "session_selection.json").is_file()
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["session_selection"]["selected_source_session_indices"] == [3, 4, 5]
    assert run_manifest["manifest_path"] == str(expected_manifest.resolve())


def _run_mocked_master_for_ranked_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    skip_ranked_roi_views: bool,
    skip_quick_plots: bool = True,
) -> tuple[Path, dict[str, object]]:
    records = _build_records(tmp_path / "source")
    source_manifest = tmp_path / "source_manifest.csv"
    source_manifest.write_text(
        "session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required\n"
        + "\n".join(
            f"{record.session_index},{record.session_id},{record.acquisition_date.isoformat()},"
            f"{record.mask_path},{record.red_image_path},{record.green_image_path},true"
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    output_root = tmp_path / "runs"
    seen: dict[str, object] = {}

    def fake_matching(**kwargs: object) -> Path:
        return Path(kwargs["output_dir"])

    def fake_extraction(_config: object, *, workers: int) -> Path:
        return tmp_path / "temporary_extraction"

    def fake_ranked_views(**kwargs: object) -> Path:
        seen["ranked_kwargs"] = kwargs
        return (
            Path(str(kwargs["run_dir"]))
            / "plots"
            / "graph"
            / "single_roi_raw_validation"
        )

    monkeypatch.setattr(master, "run_daywise_graph_matching", fake_matching)
    monkeypatch.setattr(
        master,
        "annotate_graph_affine_agreement",
        lambda _path: {"n_consensus_accepted_edges": 0, "n_graph_only_accepted_edges": 0},
    )
    monkeypatch.setattr(master, "run_daywise_matched_roi_pipeline", fake_extraction)
    monkeypatch.setattr(master, "_relocate_extraction_output", lambda _source, target: target)
    monkeypatch.setattr(
        master,
        "annotate_extraction_outputs",
        lambda _path, _tracks, *, workers: {"n_consensus_tracks": 0, "n_graph_only_tracks": 0},
    )
    monkeypatch.setattr(master, "plot_wrapped_daywise_linear_relationships", lambda **_kwargs: None)
    monkeypatch.setattr(master, "build_ranked_roi_views", fake_ranked_views)

    config = MasterPipelineConfig(
        dataset=str(dataset_dir),
        manifest=str(source_manifest),
        output_root=str(output_root),
        run_name="ranked-test",
        top_n=4,
        ranked_roi_z_radius=2,
        skip_quick_plots=skip_quick_plots,
        skip_ranked_roi_views=skip_ranked_roi_views,
    )
    run_dir = master.run_master_pipeline(config)
    return run_dir, seen


def test_master_pipeline_integrates_ranked_roi_views_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, seen = _run_mocked_master_for_ranked_views(
        tmp_path, monkeypatch, skip_ranked_roi_views=False, skip_quick_plots=True
    )

    assert seen["ranked_kwargs"] == {
        "run_dir": run_dir,
        "policy": "graph",
        "top_n": 4,
        "directions": ("increasing", "decreasing"),
        "z_radius": 2,
        "workers": 1,
    }
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["render_z_radius"] == 2
    assert "stage_durations_seconds" in manifest
    expected_dir = run_dir / "plots" / "graph" / "single_roi_raw_validation"
    assert manifest["outputs"]["ranked_roi_views_dir"] == str(expected_dir)
    assert manifest["outputs"]["ranked_roi_batch_index"] == str(
        expected_dir / "ranked_roi_batch_index.csv"
    )
    summary = (run_dir / "SUMMARY.md").read_text(encoding="utf-8")
    assert str(expected_dir) in summary


def test_master_pipeline_skips_ranked_roi_views_and_records_null_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, seen = _run_mocked_master_for_ranked_views(
        tmp_path, monkeypatch, skip_ranked_roi_views=True
    )

    assert "ranked_kwargs" not in seen
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["outputs"]["ranked_roi_views_dir"] is None
    assert manifest["outputs"]["ranked_roi_batch_index"] is None
    summary = (run_dir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Ranked individual ROI views:" in summary
    assert "skipped" in summary


def test_wrapped_plot_skips_empty_confidence_interval(tmp_path: Path) -> None:
    metrics_path = tmp_path / 'metrics.csv'
    fit_summary_path = tmp_path / 'fit_summary.csv'
    output_path = tmp_path / 'wrapped.png'
    pd.DataFrame(
        {'day': [0, 0], 'red': [1.0, 2.0], 'green': [2.0, 4.0]}
    ).to_csv(metrics_path, index=False)
    pd.DataFrame(
        {
            'day': [0],
            'slope': [2.0],
            'intercept': [0.0],
            'r_squared': [1.0],
            'n_rois': [2],
        }
    ).to_csv(fit_summary_path, index=False)

    master.plot_wrapped_daywise_linear_relationships(
        metrics_path=metrics_path,
        fit_summary_path=fit_summary_path,
        output_path=output_path,
        start_date='20260819',
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def _synthetic_master_config(tmp_path: Path, **overrides: object) -> MasterPipelineConfig:
    """Three sessions of 25 well-separated ROIs, configured to skip all plots."""

    lines = ["session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required"]
    for index in range(3):
        rng = np.random.default_rng(index)
        mask = np.zeros((8, 64, 64), dtype=np.uint16)
        red = rng.integers(600, 640, mask.shape).astype(np.uint16)
        green = rng.integers(400, 430, mask.shape).astype(np.uint16)
        for label in range(1, 26):
            y, x = 8 + 11 * ((label - 1) // 5), 8 + 11 * ((label - 1) % 5)
            roi = np.s_[2:5, y - 3:y + 3, x - 3:x + 3]
            mask[roi] = label
            red[roi] = 900 + 40 * label
            green[roi] = 600 + 20 * label + index
        paths = {}
        for name, stack in (("mask", mask), ("red", red), ("green", green)):
            paths[name] = tmp_path / f"s{index}_{name}.tif"
            tifffile.imwrite(paths[name], stack)
        lines.append(
            f"{index},s{index},2026-01-0{index + 1},{paths['mask']},{paths['red']},{paths['green']},true"
        )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return MasterPipelineConfig(**{
        "dataset": str(tmp_path), "manifest": str(manifest), "output_root": str(tmp_path / "runs"),
        "run_name": "run", "registration_mode": "legacy", "skip_matching_qc": True,
        "skip_quick_plots": True, "skip_ranked_roi_views": True, **overrides,
    })


def test_background_stages_give_the_same_files_as_running_in_turn(tmp_path: Path) -> None:
    config = _synthetic_master_config(
        tmp_path, skip_matching_qc=False, skip_quick_plots=False, skip_ranked_roi_views=False, qc_dpi=40)
    in_turn = master.run_master_pipeline(replace(config, run_name="in_turn", reuse_matches=False))
    assert not (tmp_path / "runs" / "matching_cache").exists()
    overlapped = master.run_master_pipeline(replace(config, run_name="overlapped", pair_workers=2))

    files = [
        {path.relative_to(folder): path for path in folder.rglob("*") if path.is_file()}
        for folder in (in_turn, overlapped)
    ]
    assert files[0].keys() == files[1].keys()
    for name, path in files[0].items():
        if name.suffix == ".csv" and not name.name.startswith("pairwise_summary"):  # these hold run times
            texts = [
                file.read_text(encoding="utf-8").replace(str(folder), "")
                for file, folder in ((path, in_turn), (files[1][name], overlapped))
            ]
            assert texts[0] == texts[1], name
    for folder in (in_turn, overlapped):
        log_path = folder / "matching" / "run_log.json"
        log = json.loads(log_path.read_text(encoding="utf-8"))
        assert log["qc_status"] == "completed" and "graph_affine_agreement" in log
        extraction_log = json.loads((folder / "extraction" / "run_log.json").read_text(encoding="utf-8"))
        assert extraction_log["match_run_log_sha256"] == master.file_sha256(log_path)
    durations = [
        json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))["stage_durations_seconds"]
        for folder in (in_turn, overlapped)
    ]
    assert durations[0].keys() == durations[1].keys() >= {"matching_qc", "matched_output_quick_plots"}


def test_background_qc_failure_is_recorded_and_raised_only_when_required(tmp_path: Path) -> None:
    config = _synthetic_master_config(tmp_path, skip_matching_qc=False, qc_dpi=-1, pair_workers=2)
    run_dir = master.run_master_pipeline(config)
    log = json.loads((run_dir / "matching" / "run_log.json").read_text(encoding="utf-8"))
    assert log["qc_status"] == "failed" and log["qc_error"] and "qc_failed" in log["warnings"]
    with pytest.raises(Exception) as raised:
        master.run_master_pipeline(replace(config, run_name="strict", require_qc_success=True))
    assert type(raised.value).__name__ == log["qc_error_type"]


def test_background_qc_is_finished_when_a_later_stage_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _synthetic_master_config(tmp_path, skip_matching_qc=False, qc_dpi=40, pair_workers=2)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise ValueError("extraction failed")

    monkeypatch.setattr(master, "run_daywise_matched_roi_pipeline", fail)
    with pytest.raises(ValueError, match="extraction failed"):
        master.run_master_pipeline(config)
    log = json.loads((tmp_path / "runs" / "run" / "matching" / "run_log.json").read_text(encoding="utf-8"))
    assert log["qc_status"] == "completed"


def test_resume_reuses_extraction_only_for_the_same_settings_and_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _synthetic_master_config(tmp_path)
    run_dir = master.run_master_pipeline(config)
    metrics_path = run_dir / "extraction" / "matched_session_population_roi_metrics.csv"
    first_green = pd.read_csv(metrics_path)["green"].mean()

    capsys.readouterr()
    master.run_master_pipeline(replace(config, resume=True))
    assert "Reusing existing extraction output" in capsys.readouterr().out

    master.run_master_pipeline(replace(config, resume=True, green_dark=100.0))
    assert "Changed: green_dark" in capsys.readouterr().out
    assert pd.read_csv(metrics_path)["green"].mean() == pytest.approx(first_green + 319.0 - 100.0)

    annotate = master.annotate_graph_affine_agreement

    def annotate_then_flag(match_dir: Path) -> dict[str, object]:
        summary = annotate(match_dir)
        tracks = pd.read_csv(match_dir / "tracks_graph.csv")
        tracks["review_required"] = ~tracks["review_required"]
        tracks.to_csv(match_dir / "tracks_graph.csv", index=False)
        return summary

    monkeypatch.setattr(master, "annotate_graph_affine_agreement", annotate_then_flag)
    master.run_master_pipeline(replace(config, resume=True, green_dark=100.0))
    assert "Changed: matched tracks" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("overrides", "missing", "error"),
    [
        ({}, "s1_red.tif", FileNotFoundError),
        ({}, "s2_mask.tif", FileNotFoundError),
        ({"sessions": "last:2"}, "s1_green.tif", FileNotFoundError),
        ({"max_pair_gap": 3}, None, ValueError),
        ({"trajectory_min_sessions": 0}, None, ValueError),
        ({"min_segmentation_pass_fraction": 0.0}, None, ValueError),
        ({"epsilon": 0.0}, None, ValueError),
        ({"top_n": 0}, None, ValueError),
    ],
)
def test_overwrite_keeps_the_previous_run_when_inputs_are_invalid(
    tmp_path: Path, overrides: dict[str, object], missing: str | None, error: type[Exception]
) -> None:
    config = _synthetic_master_config(tmp_path, overwrite=True, **overrides)
    previous = tmp_path / "runs" / "run" / "extraction" / "primary_final_tracks.csv"
    previous.parent.mkdir(parents=True)
    previous.write_text("earlier results", encoding="utf-8")
    (tmp_path / "runs" / "run" / "run_manifest.json").write_text("{}", encoding="utf-8")
    if missing is not None:
        (tmp_path / missing).unlink()

    with pytest.raises(error):
        master.run_master_pipeline(config)

    assert previous.read_text(encoding="utf-8") == "earlier results"


def test_overwrite_replaces_the_previous_run_when_inputs_are_valid(tmp_path: Path) -> None:
    config = _synthetic_master_config(tmp_path, overwrite=True, sessions="last:2")
    previous = tmp_path / "runs" / "run" / "old.csv"
    previous.parent.mkdir(parents=True)
    previous.write_text("earlier results", encoding="utf-8")
    (tmp_path / "runs" / "run" / "run_manifest.json").write_text("{}", encoding="utf-8")

    run_dir = master.run_master_pipeline(config)

    assert not previous.exists()
    assert (run_dir / "extraction" / "primary_final_tracks.csv").is_file()


def test_run_manifest_start_time_precedes_the_work(tmp_path: Path) -> None:
    run_dir = master.run_master_pipeline(_synthetic_master_config(tmp_path))
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    started = datetime.fromisoformat(run_manifest["run_started_local"])
    first_output = (run_dir / "matching" / "session_manifest_resolved.csv").stat().st_mtime
    assert started.timestamp() <= first_output


def test_empty_extraction_tables_keep_the_agreement_columns(tmp_path: Path) -> None:
    tracks = pd.DataFrame({
        "track_uid": ["s0:1"], "cluster_id": [1], "track_match_source": ["consensus"],
        "n_accepted_graph_edges": [2], "n_consensus_edges": [2], "n_graph_only_edges": [0],
        "consensus_edge_fraction": [1.0], "has_graph_only_edge": [False],
    })
    tracks_path = tmp_path / "tracks_graph.csv"
    tracks.to_csv(tracks_path, index=False)
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    for key, value in (("track_uid", "s0:1"), ("cluster_id", 1), ("roi_id", 1)):
        table = pd.DataFrame({key: [value], "green": [5.0]})
        table.to_csv(extraction / f"{key}_filled.csv", index=False)
        table.head(0).to_csv(extraction / f"{key}_empty.csv", index=False)
    (extraction / "unkeyed_empty.csv").write_text("session_id,green\n", encoding="utf-8")
    (extraction / "headerless.csv").write_text("\n", encoding="utf-8")

    master.annotate_extraction_outputs(extraction, tracks_path)

    for key in ("track_uid", "cluster_id", "roi_id"):
        filled = pd.read_csv(extraction / f"{key}_filled.csv")
        empty = pd.read_csv(extraction / f"{key}_empty.csv")
        assert filled["track_match_source"].tolist() == ["consensus"]
        assert empty.empty
        assert empty.columns.tolist() == filled.columns.tolist() == [key, "green", *master.AGREEMENT_COLUMNS]
    assert (extraction / "unkeyed_empty.csv").read_text(encoding="utf-8") == "session_id,green\n"
    assert (extraction / "headerless.csv").read_text(encoding="utf-8") == "\n"


def test_empty_strict_cohort_is_reported_with_full_table_headers(tmp_path: Path) -> None:
    # 25 ROIs are too few seeds for an affine fit, so every track needs review.
    run_dir = master.run_master_pipeline(_synthetic_master_config(tmp_path))
    extraction = run_dir / "extraction"

    assert len(pd.read_csv(extraction / "primary_final_tracks.csv")) == 25
    assert pd.read_csv(extraction / "primary_final_strict_tracks.csv").empty
    metrics = pd.read_csv(extraction / "matched_roi_metrics_primary_final.csv")
    strict_metrics = pd.read_csv(extraction / "matched_roi_metrics_primary_final_strict.csv")
    assert strict_metrics.empty
    assert strict_metrics.columns.tolist() == metrics.columns.tolist()
    summary = next(extraction.glob("SUMMARY*.md")).read_text(encoding="utf-8")
    assert "primary_final_strict (not review_required): `0`" in summary


def test_resume_extracts_again_when_an_image_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _synthetic_master_config(tmp_path)
    run_dir = master.run_master_pipeline(config)
    log_path = run_dir / "extraction" / "run_log.json"

    def s1_green() -> float:
        table = pd.read_csv(run_dir / "extraction" / "matched_session_population_roi_metrics.csv")
        return float(table.loc[table["session_id"].eq("s1"), "green"].mean())

    before = s1_green()
    green_path = tmp_path / "s1_green.tif"
    tifffile.imwrite(green_path, tifffile.imread(green_path) + 200)
    capsys.readouterr()
    master.run_master_pipeline(replace(config, resume=True))
    assert "Changed: green file of s1" in capsys.readouterr().out
    assert s1_green() == pytest.approx(before + 200)

    master.run_master_pipeline(replace(config, resume=True))
    assert "Reusing existing extraction output" in capsys.readouterr().out

    # Extractions made before the input hashes were recorded cannot be checked.
    log = json.loads(log_path.read_text(encoding="utf-8"))
    del log["input_sha256"]
    log_path.write_text(json.dumps(log), encoding="utf-8")
    master.run_master_pipeline(replace(config, resume=True))
    assert "did not record them" in capsys.readouterr().out


def _files(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_overwrite_refuses_folders_that_are_not_an_earlier_run(tmp_path: Path) -> None:
    config = _synthetic_master_config(tmp_path, overwrite=True)
    unrelated = tmp_path / "runs" / "notes"
    unrelated.mkdir(parents=True)
    (unrelated / "keep.csv").write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError, match="does not look like an earlier run"):
        master.run_master_pipeline(replace(config, run_name="notes"))
    assert (unrelated / "keep.csv").read_text(encoding="utf-8") == "mine"

    # A folder with the images stays, even if an earlier run was written into it.
    (tmp_path / "run_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="holds inputs of this run"):
        master.run_master_pipeline(replace(config, output_root=str(tmp_path.parent), run_name=tmp_path.name))
    assert (tmp_path / "s0_mask.tif").is_file()

    (tmp_path / "runs" / "link").symlink_to(unrelated, target_is_directory=True)
    with pytest.raises(ValueError, match="not a plain folder"):
        master.run_master_pipeline(replace(config, run_name="link"))


def test_refused_runs_leave_the_earlier_run_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _synthetic_master_config(tmp_path)
    run_dir = master.run_master_pipeline(replace(config, sessions="first:2", resume=True))  # nothing to resume yet
    assert (run_dir / "run_manifest.json").is_file()
    before = _files(run_dir)

    with pytest.raises(ValueError, match="requested session subset differs"):
        master.run_master_pipeline(replace(config, sessions="last:2", resume=True))
    monkeypatch.setattr(master, "_acquisition_settings_checks", lambda *_args: ([], pd.DataFrame({"new": [1]}), {"status": "new"}))
    with pytest.raises(FileExistsError, match="does not match"):
        master.run_master_pipeline(replace(config, sessions="first:2", resume=True, z_um_per_plane=9.0))

    def inconsistent(*_args: object) -> None:
        raise ValueError("Required acquisition settings changed")

    monkeypatch.setattr(master, "_acquisition_settings_checks", inconsistent)
    with pytest.raises(ValueError, match="acquisition settings changed"):
        master.run_master_pipeline(replace(config, sessions="first:2", overwrite=True))
    assert _files(run_dir) == before


def test_resume_checks_the_extraction_inputs_and_keeps_user_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _synthetic_master_config(tmp_path)
    run_dir = master.run_master_pipeline(config)
    extraction = run_dir / "extraction"
    notes = extraction / "my_notes.csv"
    notes.write_text("track_uid,label,comment\ns0:1,001,NA\n", encoding="utf-8")
    capsys.readouterr()
    master.run_master_pipeline(replace(config, resume=True))
    assert "Reusing existing extraction output" in capsys.readouterr().out
    assert notes.read_text(encoding="utf-8") == "track_uid,label,comment\ns0:1,001,NA\n"

    log_path = extraction / "run_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8"))
    log_path.write_text(json.dumps({**log, "match_roi_features_sha256": "other"}), encoding="utf-8")
    sessions = pd.read_csv(extraction / "session_manifest_resolved.csv")
    sessions.assign(acquisition_date="2020-01-01").to_csv(extraction / "session_manifest_resolved.csv", index=False)
    master.run_master_pipeline(replace(config, resume=True))
    assert "Changed: matched ROI features, session manifest" in capsys.readouterr().out

    (extraction / "matched_roi_geometry_qc_long.csv").unlink()
    master.run_master_pipeline(replace(config, resume=True))
    assert (extraction / "matched_roi_geometry_qc_long.csv").is_file()


def test_new_extraction_replaces_a_link_but_not_its_target(tmp_path: Path) -> None:
    source, target, link = tmp_path / "new", tmp_path / "elsewhere", tmp_path / "extraction"
    for folder in (source, target):
        folder.mkdir()
        (folder / "table.csv").write_text(folder.name, encoding="utf-8")
    link.symlink_to(target, target_is_directory=True)
    master._relocate_extraction_output(source, link)
    assert not link.is_symlink()
    assert (link / "table.csv").read_text(encoding="utf-8") == "new"
    assert (target / "table.csv").read_text(encoding="utf-8") == "elsewhere"


def test_tracks_rejected_by_qc_are_not_plotted(tmp_path: Path) -> None:
    config = _synthetic_master_config(
        tmp_path, min_volume_um3=1e6, skip_quick_plots=False, skip_ranked_roi_views=False, top_n=3)
    run_dir = master.run_master_pipeline(config)
    assert pd.read_csv(run_dir / "extraction" / "primary_final_tracks.csv").empty
    assert not pd.read_csv(run_dir / "extraction" / "matched_roi_log_ratio_metrics_complete.csv").empty
    ranked = run_dir / "plots" / "graph" / "single_roi_raw_validation"
    assert pd.read_csv(ranked / "ranked_roi_batch_index.csv").empty
    assert not list(ranked.rglob("*.png"))
    profile = json.loads((ranked / "ranked_roi_render_profile.json").read_text(encoding="utf-8"))
    assert "no_track_passed_qc" in profile["ranking_decision_reason"]
    ranked_tables = list((run_dir / "plots").rglob("top*_clusters.csv"))
    assert ranked_tables and all(pd.read_csv(path).empty for path in ranked_tables)
