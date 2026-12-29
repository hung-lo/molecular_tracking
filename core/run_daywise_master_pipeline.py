"""Run the complete daywise ROI matching, extraction, and QC workflow.

Recommended repository location
-------------------------------
    core/run_daywise_master_pipeline.py

This runner performs the following steps:

1. Run the existing affine-overlap matcher and spatial-graph refinement together.
2. Compare the graph matches with the affine ``balanced`` matches.
3. Keep the graph result as the final assignment, while annotating tracks as:
      - ``consensus``: every accepted graph edge is also present in balanced.
      - ``graph_only``: at least one accepted graph edge differs from balanced.
      - ``unmatched``: a singleton ROI with no accepted longitudinal edge.
4. Run matched ROI intensity extraction using the annotated graph tracks.
5. Add agreement-source columns to all compatible extraction tables.
6. Run the repository's existing matched-output quick plots.
7. Render native raw-space individual panels for top/bottom directional ROIs
   using the final graph ranking.
8. Add a wrapped red-vs-green linear-fit plot with at most seven day panels per row.
9. Write one top-level run manifest and stable, predictable output paths.

The graph result is used for disagreements because it is the selected fallback
policy. The affine ``balanced`` result is used only to determine agreement.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import suppress
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_REPO_ROOT = Path(__file__).resolve().parent.parent
for _import_dir in (
    _REPO_ROOT / "core",
    _REPO_ROOT / "matching",
    _REPO_ROOT / "plotting",
):
    _import_dir_string = str(_import_dir)
    if _import_dir_string not in sys.path:
        sys.path.append(_import_dir_string)

from affine_overlap_matcher import AffineOverlapParams, VoxelSpacing
from analysis_paths import get_dataset_analysis_dir, resolve_dataset_dir
from acquisition_settings_qc import acquisition_settings_qc, acquisition_settings_qc_table, write_acquisition_settings_qc_artifacts
from project_cli import catalog_path, catalog_spacing, file_sha256, manifest_plan_path, ready_manifest_path, resolve_selection, selected_catalog_rows, selected_mouse_metadata
from image_registration import DEFAULT_LOCAL_SMOOTHING_UM, DEFAULT_REGISTRATION_MODE, REGISTRATION_MODES
from daywise_roi_matcher_qc_plots import DaywiseQCPlotConfig, load_matching_qc_inputs
from parallel_tasks import BackgroundTask, draw_off_screen, run_tasks
from run_daywise_graph_matching import record_matching_qc, run_daywise_graph_matching, run_matching_qc
from run_daywise_matched_roi_pipeline import (
    DaywiseMatchedPipelineConfig,
    hash_session_inputs,
    session_manifest_matches,
    run_daywise_matched_roi_pipeline,
)
from run_daywise_roi_matching import validate_matching_settings
from run_weekly_matched_output_quick_plots import build_quick_plots
from run_ranked_roi_quick_views import build_ranked_roi_views
from session_population_normalization import FIT_POPULATION_NAME
from session_manifest import SessionRecord, load_session_manifest, validate_manifest_for_intensity


MASTER_RUNNER_VERSION = "daywise_master_graph_affine_consensus_v2"
MIN_REUSABLE_EXTRACTION_VERSION = (0, 3, 4)
# Any of these shows that a folder was written by this pipeline, even if it was interrupted.
RUN_MARKERS = (
    "run_manifest.json", "session_selection.json", "acquisition_settings_qc.json",
    "matching/run_log.json", "matching/session_manifest_resolved.csv",
)
AGREEMENT_COLUMNS = [
    "track_match_source",
    "n_accepted_graph_edges",
    "n_consensus_edges",
    "n_graph_only_edges",
    "consensus_edge_fraction",
    "has_graph_only_edge",
]
EDGE_KEY_COLUMNS = ["day_a", "day_b", "label_a", "label_b"]


@dataclass(frozen=True)
class MasterPipelineConfig:
    dataset: str
    manifest: str
    output_root: str | None = None
    run_name: str | None = None
    mode: str = "legacy"
    project_provenance: dict[str, Any] | None = None
    xy_um_per_px: float = 710.0 / 1024.0
    z_um_per_plane: float = 5.0
    max_pair_gap: int = 2
    pair_workers: int = 1
    registration_mode: str = DEFAULT_REGISTRATION_MODE
    registration_smoothing_um: float = DEFAULT_LOCAL_SMOOTHING_UM
    green_dark: float = 319.0
    red_dark: float = 534.0
    epsilon: float = 1.0
    top_n: int = 30
    plot_columns: int = 7
    overwrite: bool = False
    resume: bool = False
    skip_matching_qc: bool = False
    skip_quick_plots: bool = False
    skip_ranked_roi_views: bool = False
    ranked_roi_z_radius: int = 3
    render_z_radius: int = 0
    require_qc_success: bool = False
    qc_dpi: int = 150
    qc_max_examples: int = 20
    qc_max_total_examples: int = 100
    qc_random_seed: int = 0
    segmentation_qc_mode: str = "all_required"
    min_segmentation_pass_fraction: float = 1.0
    min_volume_um3: float | None = None
    max_volume_um3: float | None = None
    min_bbox_depth_planes: float | None = None
    max_bbox_depth_planes: float | None = None
    exclude_xy_edge: bool = False
    exclude_z_edge: bool = False
    max_volume_ratio_from_track_median: float | None = None
    sessions: str | None = None
    trajectory_min_sessions: int = 2
    trajectory_min_session_fraction: float | None = None
    trajectory_max_internal_missing_sessions: int | None = None
    trajectory_require_first_session: bool = False
    trajectory_require_last_session: bool = False
    require_acquisition_settings_consistent: bool = False
    acquisition_settings_rows: tuple[dict[str, Any], ...] = ()
    reuse_matches: bool = True
    match_cache_dir: str | None = None


@dataclass(frozen=True)
class SessionSelection:
    """Describe the contiguous session subset requested for one master run."""

    mode: str
    requested_count: int | None
    raw: str | None = None


_SELECTED_MANIFEST_FIELDS = [
    "session_index",
    "source_session_index",
    "session_id",
    "acquisition_date",
    "mask_path",
    "red_image_path",
    "green_image_path",
    "required",
]


def _parse_session_selection(value: str | None) -> SessionSelection:
    """Parse the deliberately narrow ``first:N``/``last:N`` selector syntax."""

    if value is None:
        return SessionSelection(mode="all", requested_count=None, raw=None)

    text = str(value).strip()
    match = re.fullmatch(r"(first|last):([0-9]+)", text)
    if match is None:
        raise ValueError(
            "--sessions must be first:N or last:N, for example first:5 or last:5."
        )

    mode = match.group(1)
    count = int(match.group(2))
    if count < 2:
        raise ValueError(
            "--sessions requires N >= 2 because matching needs at least two sessions."
        )
    return SessionSelection(mode=mode, requested_count=count, raw=text)


def _select_session_records(
    records: list[SessionRecord], selection: SessionSelection
) -> list[SessionRecord]:
    """Select records in their validated source-manifest order."""

    source_records = list(records)
    if selection.mode == "all":
        return source_records

    if selection.requested_count is None:
        raise ValueError("A first/last session selection requires a requested count.")
    count = int(selection.requested_count)
    if count > len(source_records):
        selector = selection.raw or f"{selection.mode}:{count}"
        raise ValueError(
            f"Requested {selector} but the source manifest contains only "
            f"{len(source_records)} sessions. Choose a value from 2 through "
            f"{len(source_records)}, or omit --sessions to run all sessions."
        )

    if selection.mode == "first":
        return source_records[:count]
    if selection.mode == "last":
        return source_records[-count:]
    raise AssertionError(f"Unsupported session selection mode: {selection.mode!r}")


def _validate_selected_plan_ready(path: Path, records: list[SessionRecord]) -> None:
    """Fail only for unready rows in the requested plan subset."""
    with path.open(encoding="utf-8", newline="") as handle:
        statuses = {(row["session_id"], row["acquisition_date"]): row.get("status", "ready") for row in csv.DictReader(handle)}
    unready = [
        f"  {record.acquisition_date}: {statuses[(record.session_id, record.acquisition_date.isoformat())]}"
        for record in records
        if statuses.get((record.session_id, record.acquisition_date.isoformat())) != "ready"
    ]
    if unready: raise FileNotFoundError("Selected session inputs are not ready:\n" + "\n".join(unready))


def _records_metadata(records: list[SessionRecord]) -> dict[str, Any]:
    """Return the date/session metadata used in run names and summaries."""

    ordered_records = list(records)
    if not ordered_records:
        raise ValueError("No sessions were found in the selected manifest records.")
    required_records = [record for record in ordered_records if record.required]
    date_records = required_records or ordered_records
    first_date = min(record.acquisition_date for record in date_records)
    last_date = max(record.acquisition_date for record in date_records)
    return {
        "records": ordered_records,
        "n_sessions": len(ordered_records),
        "n_required_sessions": len(required_records),
        "first_date": first_date,
        "last_date": last_date,
        "start_date": first_date.strftime("%Y%m%d"),
        "session_ids": [str(record.session_id) for record in ordered_records],
    }


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _log(start_seconds: float, message: str) -> None:
    print(f"[{_format_duration(time.perf_counter() - start_seconds)}] {message}", flush=True)


def _log_stage(
    master_start_seconds: float,
    stage_start_seconds: float,
    stage_durations_seconds: dict[str, float],
    stage_key: str,
    message: str,
) -> float:
    duration = time.perf_counter() - stage_start_seconds
    stage_durations_seconds[stage_key] = float(duration)
    _log(
        master_start_seconds,
        f"{message} | stage_duration={_format_duration(duration)}",
    )
    return duration


def _effective_render_z_radius(config: MasterPipelineConfig) -> int:
    """Resolve the new rendering setting while accepting the old field."""

    if int(config.render_z_radius) != 0:
        return int(config.render_z_radius)
    if int(config.ranked_roi_z_radius) != 3:
        return int(config.ranked_roi_z_radius)
    return 0


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    value = re.sub(r"_+", "_", value).strip("_.")
    return value or "daywise_run"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _selected_acquisition_rows(
    rows: list[dict[str, Any]],
    records: list[SessionRecord],
    selected_acquisition_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep the catalog acquisitions that back the effective manifest."""

    session_ids = {str(record.session_id) for record in records}
    acquisition_ids = {str(value) for value in (selected_acquisition_ids or [])}
    return [
        row for row in rows
        if str(row.get("session_id", "")) in session_ids
        and (not acquisition_ids or str(row.get("acquisition_id", "")) in acquisition_ids)
    ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes", "y"}
    )


def _edge_key_frame(frame: pd.DataFrame) -> pd.MultiIndex:
    missing = [column for column in EDGE_KEY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Pairwise match table is missing columns: {missing}")
    normalized = frame.loc[:, EDGE_KEY_COLUMNS].copy()
    normalized["day_a"] = normalized["day_a"].astype(str)
    normalized["day_b"] = normalized["day_b"].astype(str)
    normalized["label_a"] = pd.to_numeric(normalized["label_a"], errors="raise").astype(int)
    normalized["label_b"] = pd.to_numeric(normalized["label_b"], errors="raise").astype(int)
    return pd.MultiIndex.from_frame(normalized)


def _default_run_name(
    dataset_dir: Path,
    manifest_meta: dict[str, Any],
    selection: SessionSelection | None = None,
    registration_mode: str = DEFAULT_REGISTRATION_MODE,
) -> str:
    first_date = manifest_meta["first_date"].strftime("%Y%m%d")
    last_date = manifest_meta["last_date"].strftime("%Y%m%d")
    n_sessions = int(manifest_meta["n_sessions"])
    selector_suffix = ""
    if selection is not None and selection.mode != "all":
        selector_suffix = f"_{selection.mode}{n_sessions}"
    registration_suffix = "" if registration_mode == "legacy" else f"_{registration_mode}"
    return _safe_name(
        f"{dataset_dir.name}_{first_date}_to_{last_date}_{n_sessions}s"
        f"{selector_suffix}_graph_affine_balanced{registration_suffix}"
    )


def _extraction_config(config: MasterPipelineConfig, dataset_dir: Path) -> DaywiseMatchedPipelineConfig:
    """Translate master settings; run-specific paths are filled in by the caller."""

    return DaywiseMatchedPipelineConfig(
        dataset=str(dataset_dir),
        manifest="",
        match_dir="",
        policies=("graph",),
        green_dark=float(config.green_dark),
        red_dark=float(config.red_dark),
        epsilon=float(config.epsilon),
        segmentation_qc_mode=str(config.segmentation_qc_mode),
        min_segmentation_pass_fraction=float(config.min_segmentation_pass_fraction),
        min_volume_um3=config.min_volume_um3,
        max_volume_um3=config.max_volume_um3,
        min_bbox_depth_planes=config.min_bbox_depth_planes,
        max_bbox_depth_planes=config.max_bbox_depth_planes,
        exclude_xy_edge=bool(config.exclude_xy_edge),
        exclude_z_edge=bool(config.exclude_z_edge),
        max_volume_ratio_from_track_median=config.max_volume_ratio_from_track_median,
        trajectory_min_sessions=config.trajectory_min_sessions,
        trajectory_min_session_fraction=config.trajectory_min_session_fraction,
        trajectory_max_internal_missing_sessions=config.trajectory_max_internal_missing_sessions,
        trajectory_require_first_session=config.trajectory_require_first_session,
        trajectory_require_last_session=config.trajectory_require_last_session,
    )


def _validate_run_inputs(
    config: MasterPipelineConfig,
    extraction_config: DaywiseMatchedPipelineConfig,
    selected_records: list[SessionRecord],
) -> None:
    """Fail on bad settings or missing files before any existing run is replaced."""

    validate_matching_settings(
        max_pair_gap=config.max_pair_gap,
        pair_workers=config.pair_workers,
        registration_mode=config.registration_mode,
        registration_smoothing_um=config.registration_smoothing_um,
    )
    extraction_config.segmentation_qc()
    extraction_config.trajectory_eligibility()
    if not math.isfinite(float(config.epsilon)) or float(config.epsilon) <= 0:
        raise ValueError("epsilon must be finite and positive")
    for name in ("green_dark", "red_dark"):
        if not math.isfinite(float(getattr(config, name))):
            raise ValueError(f"{name} must be finite")
    for name in ("top_n", "plot_columns"):
        if int(getattr(config, name)) < 1:
            raise ValueError(f"{name} must be at least 1")
    # Subsets are reindexed from zero when their effective manifest is written.
    validate_manifest_for_intensity(
        [replace(record, session_index=index) for index, record in enumerate(selected_records)]
    )


def _run_directory(
    config: MasterPipelineConfig, manifest_meta: dict[str, Any], selection: SessionSelection
) -> Path:
    output_root = (
        Path(config.output_root).expanduser().resolve()
        if config.output_root
        else get_dataset_analysis_dir(config.dataset) / "daywise_master_runs"
    )
    default_name = _default_run_name(
        resolve_dataset_dir(config.dataset), manifest_meta, selection, config.registration_mode)
    return output_root / _safe_name(config.run_name or default_name)


def _check_run_directory(config: MasterPipelineConfig, run_dir: Path, input_paths: list[Path]) -> None:
    """Refuse to reuse or replace a folder that is not a run, or that holds this run's inputs."""

    if not run_dir.exists() and not run_dir.is_symlink():
        return
    if not config.overwrite:
        if not config.resume:
            raise FileExistsError(
                f"Run directory already exists: {run_dir}. Use --resume or --overwrite."
            )
        return
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError(f"Refusing to overwrite {run_dir}: it is not a plain folder.")
    location = run_dir.resolve()
    inside = sorted({str(path) for path in input_paths if path.resolve().is_relative_to(location)})
    if inside:
        raise ValueError(
            f"Refusing to overwrite {run_dir}: it holds inputs of this run ({', '.join(inside[:3])}). "
            "Choose another --run-name or --output-root."
        )
    if any(run_dir.iterdir()) and not any((run_dir / name).is_file() for name in RUN_MARKERS):
        raise ValueError(
            f"Refusing to overwrite {run_dir}: it does not look like an earlier run of this pipeline "
            f"(none of {', '.join(RUN_MARKERS)}). Choose another --run-name or remove it yourself."
        )


def _selected_manifest_csv_bytes(selected_records: list[SessionRecord]) -> bytes:
    """Serialize selected records using resolved paths and run-local indices."""

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=_SELECTED_MANIFEST_FIELDS,
        lineterminator="\n",
    )
    writer.writeheader()
    for run_index, record in enumerate(selected_records):
        writer.writerow(
            {
                "session_index": run_index,
                "source_session_index": record.session_index,
                "session_id": record.session_id,
                "acquisition_date": record.acquisition_date.isoformat(),
                "mask_path": str(record.mask_path),
                "red_image_path": (
                    str(record.red_image_path)
                    if record.red_image_path is not None
                    else ""
                ),
                "green_image_path": (
                    str(record.green_image_path)
                    if record.green_image_path is not None
                    else ""
                ),
                "required": "true" if record.required else "false",
            }
        )
    return buffer.getvalue().encode("utf-8")


def _write_selected_session_manifest(
    output_path: Path,
    selected_records: list[SessionRecord],
) -> None:
    """Write a self-contained effective manifest for a subset run."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_selected_manifest_csv_bytes(selected_records))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _session_selection_provenance(
    selection: SessionSelection,
    source_records: list[SessionRecord],
    selected_records: list[SessionRecord],
    effective_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "mode": selection.mode,
        "requested_count": selection.requested_count,
        "source_session_count": len(source_records),
        "selected_session_count": len(selected_records),
        "selected_source_session_indices": [
            int(record.session_index) for record in selected_records
        ],
        "selected_session_ids": [
            str(record.session_id) for record in selected_records
        ],
        "selected_acquisition_dates": [
            record.acquisition_date.isoformat() for record in selected_records
        ],
        "effective_manifest_sha256": effective_manifest_sha256,
    }


def _has_files(run_dir: Path) -> bool:
    return any(path.is_file() for path in run_dir.rglob("*"))


def _has_current_extraction(extraction_dir: Path) -> bool:
    required = [
        "session_manifest_resolved.csv",
        "matched_roi_intensity_results_raw.csv",
        "matched_roi_geometry_qc_long.csv",
        "matched_track_qc_summary.csv",
        "matched_roi_log_ratio_metrics_all_observed.csv",
        "matched_roi_trajectory_observations_eligible.csv",
        "matched_session_population_roi_metrics.csv",
        "matched_session_population_signal_qc_summary.csv",
        "matched_daywise_green_red_linear_fit_summary.csv",
        "matched_roi_metrics_with_session_normalized_residuals_all_observed.csv",
        "matched_roi_trajectory_eligibility.csv",
        "primary_final_tracks.csv",
        "matched_roi_metrics_primary_final.csv",
        "policy_status.csv",
        "session_coverage_fit_qc.csv",
        "longest_supported_window.json",
        "matched_roi_tracks_longest_supported_window.csv",
        "matched_roi_metrics_longest_supported_window.csv",
    ]
    log_path = extraction_dir / "run_log.json"
    if not log_path.is_file() or any(not (extraction_dir / name).is_file() for name in required):
        return False
    try:
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        version = tuple(int(part) for part in str(payload.get("analysis_version", "0.0.0")).split(".")[:3])
        recorded = [Path(path).name for path in (payload.get("output_paths") or {}).values()]
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    # Everything the extraction recorded writing; one entry is a status, not a file.
    if any("." in name and not (extraction_dir / name).is_file() for name in recorded):
        return False
    return version >= MIN_REUSABLE_EXTRACTION_VERSION and payload.get("normalization", {}).get("population") == FIT_POPULATION_NAME


def _verify_resume_session_selection(
    run_dir: Path,
    *,
    expected_selection: dict[str, Any],
    effective_manifest_path: Path,
    expected_manifest_sha256: str,
) -> None:
    """Refuse to resume when the effective session input cannot be proven identical."""

    metadata_path = run_dir / "session_selection.json"
    if not metadata_path.exists():
        if _has_files(run_dir):
            raise ValueError(
                f"Cannot safely resume run {run_dir}: it has existing pipeline files "
                "but no session-selection metadata. Choose a new --run-name or use "
                "--overwrite to rebuild it."
            )
        return

    try:
        existing_selection = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot safely resume run {run_dir}: session-selection metadata is invalid. "
            "Choose a new --run-name or use --overwrite."
        ) from exc
    if not isinstance(existing_selection, dict):
        raise ValueError(
            f"Cannot safely resume run {run_dir}: session-selection metadata is invalid. "
            "Choose a new --run-name or use --overwrite."
        )

    comparison_keys = (
        "mode",
        "requested_count",
        "selected_source_session_indices",
        "selected_session_ids",
        "effective_manifest_sha256",
    )
    if any(
        existing_selection.get(key) != expected_selection.get(key)
        for key in comparison_keys
    ):
        raise ValueError(
            f"Cannot resume run {run_dir}: the requested session subset differs from "
            "the existing run. Choose a new --run-name or use --overwrite."
        )

    if not effective_manifest_path.is_file():
        raise ValueError(
            f"Cannot resume run {run_dir}: the effective manifest is missing. "
            "Choose a new --run-name or use --overwrite."
        )
    existing_manifest_sha256 = file_sha256(effective_manifest_path)
    if existing_manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            f"Cannot resume run {run_dir}: the effective manifest has changed. "
            "Choose a new --run-name or use --overwrite."
        )


def _extraction_reuse_blockers(
    extraction_dir: Path,
    expected_config: DaywiseMatchedPipelineConfig,
    workers: int = 1,
) -> list[str]:
    """Name what differs between a saved extraction and the requested one.

    The images and masks are only read when nothing else differs.
    """

    payload = json.loads((extraction_dir / "run_log.json").read_text(encoding="utf-8"))
    saved = payload.get("config") or {}
    # Compare as JSON so tuples and lists of the same values are equal.
    expected = json.loads(json.dumps(asdict(expected_config)))
    location_fields = {"dataset", "manifest", "match_dir", "output_root"}
    blockers = [
        name
        for name, value in expected.items()
        if name not in location_fields and (name not in saved or saved[name] != value)
    ]
    expected_tracks = {
        policy: file_sha256(Path(expected_config.match_dir) / f"tracks_{policy}.csv")
        for policy in expected_config.policies
    }
    if payload.get("match_tracks_sha256") != expected_tracks:
        blockers.append("matched tracks")
    # Volumes and positions of the ROIs, which also depend on the voxel spacing.
    if payload.get("match_roi_features_sha256") != file_sha256(Path(expected_config.match_dir) / "roi_features.csv"):
        blockers.append("matched ROI features")
    if not session_manifest_matches(
        extraction_dir / "session_manifest_resolved.csv", load_session_manifest(expected_config.manifest)
    ):
        blockers.append("session manifest")
    if blockers:
        return blockers
    measured = payload.get("input_sha256")
    if not measured:
        return ["input files (this extraction did not record them)"]
    current = hash_session_inputs(load_session_manifest(expected_config.manifest), workers)
    return [
        f"{kind} file of {session_id}"
        for session_id, hashes in current.items()
        for kind, digest in hashes.items()
        if measured.get(session_id, {}).get(kind) != digest
    ]


def _node_to_track_lookup(tracks: pd.DataFrame) -> dict[tuple[str, int], tuple[str, int]]:
    session_columns = [
        column
        for column in tracks.columns
        if column.endswith("_roi") and column not in {"roi", "roi_id"}
    ]
    owners = [
        (str(track_uid), int(cluster_id))
        for track_uid, cluster_id in zip(tracks["track_uid"], tracks["cluster_id"])
    ]
    lookup: dict[tuple[str, int], tuple[str, int]] = {}
    for column in session_columns:
        session_id = column[: -len("_roi")]
        labels = tracks[column]
        for row in np.flatnonzero(labels.notna()):
            lookup[(session_id, int(labels.iat[row]))] = owners[row]
    return lookup


def annotate_graph_affine_agreement(match_dir: Path) -> dict[str, Any]:
    """Annotate accepted graph tracks by agreement with balanced affine matching."""

    balanced_path = match_dir / "pairwise_matches_balanced.csv"
    graph_path = match_dir / "pairwise_matches_graph.csv"
    graph_edges_path = match_dir / "track_edges_graph.csv"
    graph_tracks_path = match_dir / "tracks_graph.csv"

    for required_path in (
        balanced_path,
        graph_path,
        graph_edges_path,
        graph_tracks_path,
    ):
        if not required_path.exists():
            raise FileNotFoundError(f"Required matching output was not found: {required_path}")

    balanced = _read_csv(balanced_path)
    graph = _read_csv(graph_path)
    graph_edges = _read_csv(graph_edges_path)
    graph_tracks = _read_csv(graph_tracks_path)
    if graph_tracks.empty:
        raise ValueError("tracks_graph.csv is empty; no graph tracks can be annotated.")

    balanced_keys = set(_edge_key_frame(balanced).tolist()) if not balanced.empty else set()

    graph_keys = _edge_key_frame(graph)
    graph = graph.copy()
    graph["agreement_status"] = [
        "consensus" if key in balanced_keys else "graph_only" for key in graph_keys.tolist()
    ]
    graph["agrees_with_affine_balanced"] = graph["agreement_status"].eq("consensus")
    graph.to_csv(match_dir / "pairwise_matches_graph_agreement.csv", index=False)

    accepted_edges = graph_edges.loc[_bool_series(graph_edges["accepted_for_track"])].copy()
    if accepted_edges.empty:
        accepted_edges["agreement_status"] = pd.Series(dtype=str)
        accepted_edges["track_uid"] = pd.Series(dtype=str)
        accepted_edges["cluster_id"] = pd.Series(dtype="Int64")
    else:
        accepted_keys = _edge_key_frame(accepted_edges)
        accepted_edges["agreement_status"] = [
            "consensus" if key in balanced_keys else "graph_only"
            for key in accepted_keys.tolist()
        ]
        accepted_edges["agrees_with_affine_balanced"] = accepted_edges[
            "agreement_status"
        ].eq("consensus")

        node_lookup = _node_to_track_lookup(graph_tracks)
        track_uids: list[str] = []
        cluster_ids: list[int] = []
        for row in accepted_edges.itertuples(index=False):
            node_a = (str(row.day_a), int(row.label_a))
            node_b = (str(row.day_b), int(row.label_b))
            owner_a = node_lookup.get(node_a)
            owner_b = node_lookup.get(node_b)
            if owner_a is None or owner_b is None:
                raise ValueError(f"Accepted graph edge has an unmapped node: {node_a} -> {node_b}")
            if owner_a != owner_b:
                raise ValueError(
                    "Accepted graph edge endpoints map to different tracks: "
                    f"{node_a} ({owner_a}) -> {node_b} ({owner_b})"
                )
            track_uids.append(owner_a[0])
            cluster_ids.append(owner_a[1])
        accepted_edges["track_uid"] = track_uids
        accepted_edges["cluster_id"] = cluster_ids

    accepted_edges.to_csv(match_dir / "accepted_graph_edges_with_agreement.csv", index=False)

    if accepted_edges.empty:
        edge_summary = pd.DataFrame(
            columns=[
                "track_uid",
                "n_accepted_graph_edges",
                "n_consensus_edges",
                "n_graph_only_edges",
            ]
        )
    else:
        edge_summary = (
            accepted_edges.assign(
                is_consensus=accepted_edges["agreement_status"].eq("consensus").astype(int),
                is_graph_only=accepted_edges["agreement_status"].eq("graph_only").astype(int),
            )
            .groupby("track_uid", as_index=False)
            .agg(
                n_accepted_graph_edges=("agreement_status", "size"),
                n_consensus_edges=("is_consensus", "sum"),
                n_graph_only_edges=("is_graph_only", "sum"),
            )
        )

    annotated_tracks = graph_tracks.drop(columns=AGREEMENT_COLUMNS, errors="ignore").merge(
        edge_summary,
        on="track_uid",
        how="left",
        validate="one_to_one",
    )
    for column in (
        "n_accepted_graph_edges",
        "n_consensus_edges",
        "n_graph_only_edges",
    ):
        annotated_tracks[column] = annotated_tracks[column].fillna(0).astype(int)
    annotated_tracks["consensus_edge_fraction"] = np.where(
        annotated_tracks["n_accepted_graph_edges"] > 0,
        annotated_tracks["n_consensus_edges"]
        / annotated_tracks["n_accepted_graph_edges"],
        np.nan,
    )
    annotated_tracks["has_graph_only_edge"] = annotated_tracks["n_graph_only_edges"] > 0
    annotated_tracks["track_match_source"] = np.select(
        [
            annotated_tracks["n_accepted_graph_edges"].eq(0),
            annotated_tracks["n_graph_only_edges"].gt(0),
        ],
        ["unmatched", "graph_only"],
        default="consensus",
    )
    annotated_tracks["cluster_id"] = pd.to_numeric(
        annotated_tracks["cluster_id"], errors="raise"
    ).astype(int)
    for session_column in [
        column for column in annotated_tracks.columns if column.endswith("_roi")
    ]:
        annotated_tracks[session_column] = pd.to_numeric(
            annotated_tracks[session_column], errors="coerce"
        ).astype("Int64")

    raw_backup = match_dir / "tracks_graph_base.csv"
    if not raw_backup.exists():
        graph_tracks.to_csv(raw_backup, index=False)
    annotated_tracks.to_csv(graph_tracks_path, index=False)
    annotated_tracks.to_csv(match_dir / "tracks_graph_agreement.csv", index=False)

    track_source_summary = (
        annotated_tracks.groupby("track_match_source", dropna=False)
        .size()
        .rename("n_tracks")
        .reset_index()
        .sort_values("track_match_source")
    )
    track_source_summary.to_csv(match_dir / "graph_affine_agreement_track_summary.csv", index=False)

    summary = {
        "affine_comparison_policy": "balanced",
        "final_assignment_policy": "graph",
        "n_balanced_pairwise_matches": int(len(balanced)),
        "n_graph_pairwise_matches": int(len(graph)),
        "n_accepted_graph_edges": int(len(accepted_edges)),
        "n_consensus_accepted_edges": int(
            accepted_edges["agreement_status"].eq("consensus").sum()
        )
        if not accepted_edges.empty
        else 0,
        "n_graph_only_accepted_edges": int(
            accepted_edges["agreement_status"].eq("graph_only").sum()
        )
        if not accepted_edges.empty
        else 0,
        "track_source_counts": {
            str(row.track_match_source): int(row.n_tracks)
            for row in track_source_summary.itertuples(index=False)
        },
        "outputs": {
            "annotated_tracks": str(graph_tracks_path),
            "base_tracks_backup": str(raw_backup),
            "pairwise_agreement": str(match_dir / "pairwise_matches_graph_agreement.csv"),
            "accepted_edge_agreement": str(match_dir / "accepted_graph_edges_with_agreement.csv"),
            "track_summary": str(match_dir / "graph_affine_agreement_track_summary.csv"),
        },
    }
    _write_json(match_dir / "graph_affine_agreement_summary.json", summary)

    run_log_path = match_dir / "run_log.json"
    if run_log_path.exists():
        run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
        run_log["graph_affine_agreement"] = summary
        _write_json(run_log_path, run_log)

    return summary


def _replace_path_strings(value: Any, old_root: str, new_root: str) -> Any:
    if isinstance(value, dict):
        return {
            key: _replace_path_strings(item, old_root, new_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_path_strings(item, old_root, new_root) for item in value]
    if isinstance(value, str):
        return value.replace(old_root, new_root)
    return value


def _relocate_extraction_output(source_dir: Path, destination_dir: Path) -> Path:
    source_dir = source_dir.resolve()
    if destination_dir.is_symlink():
        destination_dir.unlink()  # only the link; what it points to is not ours to delete
    destination_dir = destination_dir.resolve()
    if source_dir == destination_dir:
        return destination_dir
    if destination_dir.exists():
        shutil.rmtree(destination_dir)
    shutil.move(str(source_dir), str(destination_dir))

    run_log_path = destination_dir / "run_log.json"
    if run_log_path.exists():
        payload = json.loads(run_log_path.read_text(encoding="utf-8"))
        payload = _replace_path_strings(payload, str(source_dir), str(destination_dir))
        _write_json(run_log_path, payload)
    return destination_dir


def _agreement_metadata(tracks_path: Path) -> pd.DataFrame:
    tracks = _read_csv(tracks_path)
    columns = ["cluster_id", "track_uid", *AGREEMENT_COLUMNS]
    missing = [column for column in columns if column not in tracks.columns]
    if missing:
        raise ValueError(f"Annotated graph tracks are missing columns: {missing}")
    return tracks.loc[:, columns].drop_duplicates("track_uid").reset_index(drop=True)


def _merge_agreement_into_table(
    table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    clean = table.drop(columns=AGREEMENT_COLUMNS, errors="ignore")
    if table.empty:
        # Nothing to merge, but keep the same columns as a table with rows.
        if {"track_uid", "cluster_id", "roi_id"}.isdisjoint(clean.columns):
            return table
        return clean.reindex(columns=[*clean.columns, *AGREEMENT_COLUMNS])
    agreement_only = metadata.loc[:, ["track_uid", *AGREEMENT_COLUMNS]]
    if "track_uid" in clean.columns:
        return clean.merge(agreement_only, on="track_uid", how="left", validate="many_to_one")
    if "cluster_id" in clean.columns:
        by_cluster = metadata.loc[:, ["cluster_id", *AGREEMENT_COLUMNS]].drop_duplicates(
            "cluster_id"
        )
        return clean.merge(by_cluster, on="cluster_id", how="left", validate="many_to_one")
    if "roi_id" in clean.columns:
        by_roi = metadata.loc[:, ["cluster_id", *AGREEMENT_COLUMNS]].rename(
            columns={"cluster_id": "roi_id"}
        )
        return clean.merge(by_roi, on="roi_id", how="left", validate="many_to_one")
    return table


def _annotate_csv(task: tuple[Path, pd.DataFrame]) -> str | None:
    """Add agreement columns to one CSV; return its name if it was rewritten."""

    csv_path, metadata = task
    table = _read_csv(csv_path)
    annotated = _merge_agreement_into_table(table, metadata)
    if annotated is table or not any(
        column in annotated.columns for column in AGREEMENT_COLUMNS
    ):
        return None
    annotated.to_csv(csv_path, index=False)
    return csv_path.name


def _extraction_tables(extraction_dir: Path) -> list[Path]:
    """The tables the extraction wrote; any other CSV in the folder is the user's."""

    log_path = extraction_dir / "run_log.json"
    recorded = json.loads(log_path.read_text(encoding="utf-8")).get("output_tables") if log_path.is_file() else None
    return [
        path for path in sorted(extraction_dir.glob("*.csv"))
        if recorded is None or path.name in recorded
    ]


def annotate_extraction_outputs(
    extraction_dir: Path, tracks_path: Path, *, workers: int = 1
) -> dict[str, Any]:
    metadata = _agreement_metadata(tracks_path)
    csv_paths = _extraction_tables(extraction_dir)
    names = run_tasks(_annotate_csv, [(path, metadata) for path in csv_paths], workers)
    annotated_files = [name for name in names if name is not None]

    metadata.to_csv(extraction_dir / "graph_affine_agreement_track_metadata.csv", index=False)
    consensus_tracks = metadata.loc[metadata["track_match_source"].eq("consensus")]
    graph_only_tracks = metadata.loc[metadata["track_match_source"].eq("graph_only")]
    consensus_tracks.to_csv(extraction_dir / "final_tracks_consensus.csv", index=False)
    graph_only_tracks.to_csv(extraction_dir / "final_tracks_graph_only.csv", index=False)

    metrics_path = extraction_dir / "matched_roi_log_ratio_metrics_complete.csv"
    if metrics_path.exists():
        metrics = _read_csv(metrics_path)
        if "track_match_source" in metrics.columns:
            metrics.loc[metrics["track_match_source"].eq("consensus")].to_csv(
                extraction_dir / "matched_roi_log_ratio_metrics_consensus.csv",
                index=False,
            )
            metrics.loc[metrics["track_match_source"].eq("graph_only")].to_csv(
                extraction_dir / "matched_roi_log_ratio_metrics_graph_only.csv",
                index=False,
            )

    summary = {
        "annotated_csv_files": annotated_files,
        "n_consensus_tracks": int(len(consensus_tracks)),
        "n_graph_only_tracks": int(len(graph_only_tracks)),
        "n_unmatched_tracks": int(
            metadata["track_match_source"].eq("unmatched").sum()
        ),
    }
    _write_json(extraction_dir / "graph_affine_agreement_annotation_log.json", summary)
    return summary


def _actual_date_label(day_table: pd.DataFrame, day_value: int, start_date: str) -> str:
    if "acquisition_date" in day_table.columns:
        values = day_table["acquisition_date"].dropna()
        if not values.empty:
            parsed = pd.to_datetime(values.iloc[0], errors="coerce")
            if pd.notna(parsed):
                return parsed.strftime("%Y%m%d")
    reference_date = pd.to_datetime(start_date, format="%Y%m%d")
    return (reference_date + pd.to_timedelta(int(day_value), unit="D")).strftime("%Y%m%d")


def plot_wrapped_daywise_linear_relationships(
    metrics_path: Path,
    fit_summary_path: Path,
    output_path: Path,
    *,
    start_date: str,
    max_columns: int = 7,
) -> None:
    """Plot one red-vs-green panel per session, wrapping after max_columns."""

    metrics = _read_csv(metrics_path)
    if {"red_signal_qc_pass", "green_signal_qc_pass"}.issubset(metrics.columns):
        metrics = metrics.loc[
            metrics["red_signal_qc_pass"].eq(True)
            & metrics["green_signal_qc_pass"].eq(True)
        ].copy()
    fit_summary = _read_csv(fit_summary_path)
    required_fit_columns = {"day", "slope", "intercept", "r_squared", "n_rois"}
    missing_fit_columns = required_fit_columns.difference(fit_summary.columns)
    if missing_fit_columns:
        raise ValueError(f"Missing fit-summary columns: {sorted(missing_fit_columns)}")
    fit_summary["day"] = pd.to_numeric(fit_summary["day"], errors="raise").astype(int)
    day_values = sorted(fit_summary["day"].unique().tolist())
    if not day_values:
        figure, axis = plt.subplots(figsize=(7, 4), facecolor="white")
        axis.axis("off")
        axis.text(0.5, 0.5, "No session fit rows were available.", ha="center", va="center")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return
    n_columns = min(max(1, int(max_columns)), len(day_values))
    n_rows = int(math.ceil(len(day_values) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(3.6 * n_columns, 3.65 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    flat_axes = axes.ravel()

    panels: list[tuple[int, pd.DataFrame, pd.DataFrame, int]] = []
    x_min = np.inf
    x_max = -np.inf
    y_min = np.inf
    y_max = -np.inf
    for day_value in day_values:
        columns = ["red", "green"]
        for column in ("fit_population_artifact", "artifact_reason"):
            if column in metrics.columns:
                columns.append(column)
        if "acquisition_date" in metrics.columns:
            columns.append("acquisition_date")
        day_table_raw = (
            metrics.loc[metrics["day"].eq(day_value), columns]
            .replace([np.inf, -np.inf], np.nan)
            .dropna(subset=["red", "green"])
            .reset_index(drop=True)
        )
        if "fit_population_artifact" in day_table_raw.columns:
            artifact_mask = day_table_raw["fit_population_artifact"].eq(True)
        else:
            artifact_mask = pd.Series(False, index=day_table_raw.index)
        artifact_table = day_table_raw.loc[artifact_mask].copy()
        day_table = day_table_raw.loc[~artifact_mask].copy()
        excluded_count = int(len(artifact_table))
        if not day_table.empty:
            x_min = min(x_min, float(day_table["red"].min()))
            x_max = max(x_max, float(day_table["red"].max()))
            y_min = min(y_min, float(day_table["green"].min()))
            y_max = max(y_max, float(day_table["green"].max()))
        panels.append((int(day_value), day_table, artifact_table, excluded_count))

    for axis, (day_value, day_table, artifact_table, excluded_count) in zip(flat_axes, panels, strict=False):
        x_values = day_table["red"].to_numpy(dtype=float)
        y_values = day_table["green"].to_numpy(dtype=float)
        fit_row = fit_summary.loc[fit_summary["day"].eq(day_value)].iloc[0]
        fit_status = str(fit_row.get("fit_status", "valid"))
        fit_available = (
            fit_status == "valid"
            and np.isfinite(pd.to_numeric(pd.Series([fit_row["slope"], fit_row["intercept"]]), errors="coerce")).all()
        )
        if fit_available and len(day_table) >= 2:
            x_grid = np.linspace(float(x_values.min()), float(x_values.max()), 200)
            y_hat = float(fit_row["intercept"]) + float(fit_row["slope"]) * x_grid
            y_low = np.asarray([], dtype=float)
            y_high = np.asarray([], dtype=float)
        else:
            x_grid = np.asarray([], dtype=float)
            y_hat = np.asarray([], dtype=float)
            y_low = np.asarray([], dtype=float)
            y_high = np.asarray([], dtype=float)

        axis.scatter(x_values, y_values, s=10, alpha=0.2, color="#1f3b4d", edgecolors="none", rasterized=True)
        if not artifact_table.empty:
            axis.scatter(
                artifact_table["red"], artifact_table["green"],
                marker="x", s=38, color="#f77f00", linewidths=1.2,
                clip_on=False, label="excluded fit artifact",
            )

        if len(x_grid) > 0 and np.all(np.isfinite(y_hat)):
            ci_available = (
                y_low.size == x_grid.size
                and y_high.size == x_grid.size
                and x_grid.size > 0
                and np.all(np.isfinite(y_low))
                and np.all(np.isfinite(y_high))
            )
            if ci_available:
                axis.fill_between(
                    x_grid,
                    y_low,
                    y_high,
                    color="#8ecae6",
                    alpha=0.3,
                    linewidth=0,
                )
            axis.plot(x_grid, y_hat, color="#d62828", linewidth=1.8)

        fit_date = pd.to_datetime(fit_row.get("acquisition_date"), errors="coerce")
        date_label = fit_date.strftime("%Y%m%d") if pd.notna(fit_date) else _actual_date_label(day_table, day_value, start_date)
        axis.set_title(f"Session {day_value} | {date_label}", fontsize=10)
        axis.set_xlabel("Corrected red", fontsize=9)
        axis.set_ylabel("Corrected green", fontsize=9)
        axis.tick_params(labelsize=8)
        if fit_available:
            fit_annotation = (
                f"slope={fit_row['slope']:.3f}\n"
                f"R²={fit_row['r_squared']:.3f}\n"
                f"n={int(fit_row['n_rois'])}"
            )
        else:
            raw_reason = fit_row.get("fit_reason", "")
            reason = str(raw_reason) if pd.notna(raw_reason) and str(raw_reason).strip() else fit_status
            fit_annotation = f"Fit unavailable\n({reason})\nn={int(fit_row['n_rois'])}"
        axis.text(
            0.04,
            0.96,
            fit_annotation + (f"\nexcluded fit artifacts={excluded_count}" if excluded_count else ""),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            bbox={"facecolor": "white", "edgecolor": "0.85", "alpha": 0.88},
        )

    for axis in flat_axes[len(panels) :]:
        axis.set_visible(False)

    if np.isfinite(x_min) and np.isfinite(x_max) and np.isfinite(y_min) and np.isfinite(y_max):
        x_pad = max((x_max - x_min) * 0.05, 1.0)
        y_pad = max((y_max - y_min) * 0.05, 1.0)
        for axis in flat_axes[: len(panels)]:
            axis.set_xlim(x_min - x_pad, x_max + x_pad)
            axis.set_ylim(y_min - y_pad, y_max + y_pad)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper right", frameon=False)
    figure.suptitle(
        "Daywise corrected red-green relationships: fit-clean native session ROIs",
        fontsize=14,
        y=0.995,
    )
    figure.text(
        0.5,
        0.01,
        (
            "Points are signal-valid native session ROIs; orange x marks are excluded "
            "fit-population artifacts. The red line is the saved fit-clean canonical fit."
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.01, 0.03, 0.99, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_master_summary(
    run_dir: Path,
    config: MasterPipelineConfig,
    source_manifest_path: Path,
    effective_manifest_path: Path,
    selection: SessionSelection,
    source_meta: dict[str, Any],
    selected_meta: dict[str, Any],
    agreement_summary: dict[str, Any],
    extraction_annotation: dict[str, Any],
    match_dir: Path,
    extraction_dir: Path,
    plots_dir: Path,
    ranked_roi_views_dir: Path | None,
) -> None:
    acquisition_status = json.loads((run_dir / "acquisition_settings_qc.json").read_text(encoding="utf-8"))["status"]
    coverage_path = extraction_dir / "session_coverage_fit_qc.csv"
    coverage = pd.read_csv(coverage_path) if coverage_path.is_file() else pd.DataFrame()
    window_path = extraction_dir / "longest_supported_window.json"
    window = json.loads(window_path.read_text(encoding="utf-8")) if window_path.is_file() else None
    selection_label = selection.raw if selection.mode != "all" else "all"
    selected_ids = ", ".join(selected_meta["session_ids"])
    lines = [
        "# Daywise master ROI run",
        "",
        f"- Runner version: `{MASTER_RUNNER_VERSION}`",
        f"- Dataset: `{config.dataset}`",
        f"- Source manifest: `{source_manifest_path}`",
        f"- Effective manifest: `{effective_manifest_path}`",
        f"- Session selection: `{selection_label}`",
        f"- Sessions used: `{selected_meta['n_sessions']} / {source_meta['n_sessions']}`",
        f"- Selected session IDs: `{selected_ids}`",
        f"- Final assignment policy: `graph`",
        f"- Registration mode: `{config.registration_mode}`",
        f"- Registration smoothing (um): `{float(config.registration_smoothing_um):g}`",
        f"- Agreement comparison policy: `balanced` affine-overlap",
        f"- Acquisition settings QC: `{acquisition_status}`",
        "",
        "## Agreement rule",
        "",
        "- A track is `consensus` when every accepted graph edge is also present in the balanced affine result.",
        "- A track is `graph_only` when at least one accepted graph edge is absent from the balanced affine result.",
        "- Graph-only tracks remain in the final extracted dataset and are explicitly marked.",
        "- Singleton ROIs are marked `unmatched` and normally disappear during complete-session filtering.",
        "",
        "## Counts",
        "",
        f"- Consensus accepted edges: `{agreement_summary['n_consensus_accepted_edges']}`",
        f"- Graph-only accepted edges: `{agreement_summary['n_graph_only_accepted_edges']}`",
        f"- Consensus tracks: `{extraction_annotation['n_consensus_tracks']}`",
        f"- Graph-only tracks: `{extraction_annotation['n_graph_only_tracks']}`",
        "",
        "## Output locations",
        "",
        f"- Matching and matching QC: `{match_dir}`",
        f"- Intensity extraction and tables: `{extraction_dir}`",
        f"- Quick plots: `{plots_dir}`",
        "",
        (
            f"- Ranked individual ROI views: \x60{ranked_roi_views_dir}\x60"
            if ranked_roi_views_dir is not None
            else "- Ranked individual ROI views: \x60skipped\x60"
        ),
        f"- Ranked-view render z radius: `{_effective_render_z_radius(config)}`",
        "",
        (
            f"Ranked views select the top {int(config.top_n)} final-session increasing "
            f"and top {int(config.top_n)} final-session decreasing ROIs under the final "
            "graph policy by default."
        ),
        f"The wrapped linear-fit plot is `plots/graph/daywise_green_red_linear_fit_scatters_wrapped_{int(config.plot_columns)}cols.png` by default.",
    ]
    if not coverage.empty:
        lines.extend(["", "## Session coverage and fit QC", ""])
        for _, row in coverage.sort_values("session_index").iterrows():
            status = (
                f"native fit `{row['native_fit_status']}`; full-manifest sensitivity fit `"
                f"{row['sensitivity_fit_status']}`"
            )
            detail = f"; reasons: {row['reason']}" if str(row.get("reason", "")) else ""
            counts = (
                f"native ROIs={int(row['n_native_rois'])}, tracked observed={int(row['n_tracked_observed'])}, "
                f"full-manifest complete={int(row['n_complete_full_manifest'])}"
                if bool(row.get("required", True)) else "not required for fit/extraction population"
            )
            lines.append(
                f"- {row['session_id']} (session {int(row['session_index'])}): "
                f"{counts}; {status}{detail}"
            )
    if window is not None:
        lines.extend([
            "", "## Longest supported contiguous window", "",
            f"- Status: `{window.get('status')}`",
            f"- Sessions: `{', '.join(window.get('window_session_ids', [])) or 'none'}`",
            f"- Complete tracked ROIs: `{int(window.get('n_complete_tracks', 0))}`",
        ])
    (run_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def _refresh_match_log_hash(extraction_dir: Path, match_dir: Path) -> None:
    """QC adds its outcome to the matching log after extraction recorded that log's hash."""

    log_path = extraction_dir / "run_log.json"
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    payload["match_run_log_sha256"] = file_sha256(match_dir / "run_log.json")
    _write_json(log_path, payload)


def _timed_call(function: Callable[..., Any], kwargs: dict[str, Any]) -> tuple[Any, float]:
    start_seconds = time.perf_counter()
    return function(**kwargs), time.perf_counter() - start_seconds


def run_master_pipeline(config: MasterPipelineConfig) -> Path:
    cleanups: list[Callable[[], None]] = []
    try:
        return _run_master_pipeline(config, cleanups)
    finally:
        # After an error, let background figures finish instead of leaving them half written.
        for cleanup in cleanups:
            with suppress(Exception):
                cleanup()


def _acquisition_settings_checks(
    config: MasterPipelineConfig, selected_records: list[SessionRecord]
) -> tuple[list[dict[str, Any]] | None, pd.DataFrame, dict[str, Any]]:
    """Check the recorded settings without writing anything; rows are ``None`` outside a project."""

    if config.mode == "project":
        qc_rows = list(config.acquisition_settings_rows)
        catalog_source = Path((config.project_provenance or {}).get("source_catalog_path", ""))
        if catalog_source.is_file():
            try:
                catalog_frame = pd.read_csv(catalog_source, low_memory=False)
                catalog_rows = catalog_frame.loc[
                    catalog_frame["mouse_id"].astype(str).eq(str((config.project_provenance or {}).get("mouse_id", "")))
                ].to_dict("records")
                qc_rows = _selected_acquisition_rows(
                    catalog_rows,
                    selected_records,
                    (config.project_provenance or {}).get("selected_acquisition_ids"),
                )
            except (OSError, KeyError, pd.errors.ParserError):
                pass
        qc_rows = _selected_acquisition_rows(
            qc_rows,
            selected_records,
            (config.project_provenance or {}).get("selected_acquisition_ids"),
        )
        qc_table, table_qc = acquisition_settings_qc_table(qc_rows)
        acquisition_table, consistency_qc = acquisition_settings_qc(
            qc_rows,
            [str(record.session_id) for record in selected_records],
            int((config.project_provenance or {})["laser_nm"]),
        )
        expected_session_ids = {str(record.session_id) for record in selected_records}
        session_values = qc_table.get("session_id", pd.Series(dtype=str)).dropna().astype(str)
        actual_session_ids = set(session_values)
        duplicate_session_ids = sorted(session_values[session_values.duplicated()].unique().tolist())
        missing_session_ids = sorted(expected_session_ids - actual_session_ids)
        selection_qc = {
            "status": "PASS" if not missing_session_ids and not duplicate_session_ids and len(actual_session_ids) == len(expected_session_ids) else "ERROR",
            "n_selected_sessions": len(expected_session_ids),
            "n_qc_sessions": len(actual_session_ids),
            "n_qc_rows": len(session_values),
            "missing_session_ids": missing_session_ids,
            "duplicate_session_ids": duplicate_session_ids,
            "selected_acquisition_ids": sorted({str(row.get("acquisition_id", "")) for row in qc_rows if row.get("acquisition_id")}),
        }
        if selection_qc["status"] == "ERROR" or table_qc["status"] == "NOT_EVALUATED":
            overall_status = "ERROR"
        elif table_qc["status"] == "FAIL":
            overall_status = "FAIL"
        elif consistency_qc["status"] == "warning":
            overall_status = "PASS_WITH_WARNING"
        else:
            overall_status = "PASS"
        acquisition_qc = {
            **table_qc,
            "status": overall_status,
            "selection_status": selection_qc["status"],
            "settings_consistency_status": consistency_qc["status"],
            "selection": selection_qc,
            "consistency": consistency_qc,
        }
        if config.require_acquisition_settings_consistent and consistency_qc["changed_required_fields"]:
            raise ValueError("Required acquisition settings changed across selected sessions: " + ", ".join(consistency_qc["changed_required_fields"]))
        return qc_rows, acquisition_table, acquisition_qc
    acquisition_table, acquisition_qc = acquisition_settings_qc([], [], 1050)
    return None, acquisition_table, acquisition_qc


def _write_acquisition_settings_checks(
    run_dir: Path, qc_rows: list[dict[str, Any]] | None, by_session: pd.DataFrame, summary: dict[str, Any]
) -> None:
    if qc_rows is not None:
        write_acquisition_settings_qc_artifacts(qc_rows, run_dir)
    by_session.to_csv(run_dir / "acquisition_settings_by_session.csv", index=False)
    _write_json(run_dir / "acquisition_settings_qc.json", summary)


def _run_master_pipeline(config: MasterPipelineConfig, cleanups: list[Callable[[], None]]) -> Path:
    for name, value in (("xy_um_per_px", config.xy_um_per_px), ("z_um_per_plane", config.z_um_per_plane)):
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    render_z_radius = _effective_render_z_radius(config)
    if render_z_radius < 0:
        setting_name = "render_z_radius" if int(config.render_z_radius) != 0 else "ranked_roi_z_radius"
        raise ValueError(f"{setting_name} must be at least 0")
    start_seconds = time.perf_counter()
    run_started_local = datetime.now().astimezone().isoformat()
    stage_durations_seconds: dict[str, float] = {}
    source_manifest_path = Path(config.manifest).expanduser().resolve()
    dataset_dir = resolve_dataset_dir(config.dataset)
    source_records = load_session_manifest(source_manifest_path, check_paths=False)
    source_meta = _records_metadata(source_records)
    selection = _parse_session_selection(config.sessions)
    selected_records = _select_session_records(source_records, selection)
    _validate_selected_plan_ready(source_manifest_path, selected_records)
    selected_meta = _records_metadata(selected_records)
    extraction_config = _extraction_config(config, dataset_dir)
    if config.overwrite or not config.resume:
        _validate_run_inputs(config, extraction_config, selected_records)
    run_dir = _run_directory(config, selected_meta, selection)
    match_dir, extraction_dir, plots_dir = (run_dir / name for name in ("matching", "extraction", "plots"))
    provenance_inputs = [
        (config.project_provenance or {}).get(key) for key in ("source_catalog_path", "manifest_metadata_path")
    ]
    _check_run_directory(config, run_dir, [
        dataset_dir,
        source_manifest_path,
        *(Path(path) for path in provenance_inputs if path),
        *(path for record in source_records
          for path in (record.mask_path, record.red_image_path, record.green_image_path) if path is not None),
    ])

    # Every check comes before the first change, so a refused run leaves the earlier one alone.
    acquisition_rows, acquisition_table, acquisition_qc = _acquisition_settings_checks(config, selected_records)
    source_manifest_sha256 = file_sha256(source_manifest_path)
    if selection.mode == "all":
        effective_manifest_path = source_manifest_path
        effective_manifest_sha256 = source_manifest_sha256
    else:
        effective_manifest_path = run_dir / "selected_session_manifest.csv"
        effective_manifest_sha256 = _sha256_bytes(_selected_manifest_csv_bytes(selected_records))
    selection_provenance = _session_selection_provenance(
        selection, source_records, selected_records, effective_manifest_sha256
    )
    # Legacy all-session runs predate session_selection.json. Preserve their
    # existing resume behavior, but validate the artifact whenever present.
    if config.resume and (selection.mode != "all" or (run_dir / "session_selection.json").exists()):
        _verify_resume_session_selection(
            run_dir,
            expected_selection=selection_provenance,
            effective_manifest_path=effective_manifest_path,
            expected_manifest_sha256=effective_manifest_sha256,
        )

    if config.overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if selection.mode != "all":
        if not effective_manifest_path.exists():
            _write_selected_session_manifest(effective_manifest_path, selected_records)
        # This is intentionally before matching so path and reindexing errors are
        # reported without starting an expensive downstream stage.
        load_session_manifest(effective_manifest_path)
        if not (config.resume and (run_dir / "session_selection.json").exists()):
            _write_json(run_dir / "session_selection.json", selection_provenance)
    for failed in acquisition_qc.get("failed_sessions", []):
        _log(start_seconds, f"[QC SKIP] session={failed['session_id']} reason={failed['reason']}")
    if not config.resume:
        _write_acquisition_settings_checks(run_dir, acquisition_rows, acquisition_table, acquisition_qc)

    manifest_meta = selected_meta
    _log(start_seconds, f"Master run directory: {run_dir}")
    if selection.mode == "all":
        _log(start_seconds, f"Session selection: all ({source_meta['n_sessions']} sessions)")
    else:
        _log(
            start_seconds,
            f"Session selection: {selection.raw} | selected "
            f"{selected_meta['n_sessions']} of {source_meta['n_sessions']} source sessions",
        )
        _log(
            start_seconds,
            "Selected source indices: "
            + ", ".join(str(index) for index in selection_provenance["selected_source_session_indices"]),
        )
        _log(
            start_seconds,
            f"Selected date range: {selected_meta['first_date'].isoformat()} -> "
            f"{selected_meta['last_date'].isoformat()}",
        )
        for run_index, record in enumerate(selected_records):
            _log(
                start_seconds,
                f"Selected session: run={run_index} source={record.session_index} "
                f"session_id={record.session_id}",
            )
        _log(start_seconds, f"Effective manifest: {effective_manifest_path}")
    def report_matching_stage(stage_key: str, duration: float) -> None:
        labels = {
            "daywise_affine_roi_matching": "Daywise affine ROI matching",
            "graph_roi_matching": "Graph ROI matching",
        }
        stage_durations_seconds[stage_key] = float(duration)
        _log(
            start_seconds,
            f"{labels[stage_key]} completed | stage_duration={_format_duration(duration)}",
        )
        if stage_key == "daywise_affine_roi_matching":
            _log(start_seconds, "Running graph ROI matching")

    workers = int(config.pair_workers)
    # With one worker every stage runs in turn. With more, figures that nothing else
    # waits for are drawn in the background while the next stage runs.
    background = workers > 1
    qc_task: BackgroundTask | None = None

    def start_matching_qc(qc_config: DaywiseQCPlotConfig) -> None:
        nonlocal qc_task
        _log(start_seconds, "Running matching QC" + (" in the background" if background else ""))
        # The agreement step rewrites some of these tables, so QC gets them as they are now.
        inputs = load_matching_qc_inputs(match_dir) if background else None
        qc_task = BackgroundTask(run_matching_qc, qc_config, inputs, background=background)
        cleanups.append(finish_matching_qc)
        if not background:
            finish_matching_qc()

    def finish_matching_qc() -> None:
        nonlocal qc_task
        if qc_task is None:
            return
        task, qc_task = qc_task, None
        outcome = task.result()
        record_matching_qc(match_dir, outcome)
        stage_durations_seconds["matching_qc"] = float(outcome["seconds"])
        _log(
            start_seconds,
            f"Matching QC {'completed' if outcome['error'] is None else 'failed'} | "
            f"stage_duration={_format_duration(outcome['seconds'])}",
        )
        if config.require_qc_success and outcome["error"] is not None:
            raise outcome["error"]

    match_cache_dir: Path | None = None
    if config.reuse_matches:
        match_cache_dir = (
            Path(config.match_cache_dir).expanduser().resolve()
            if config.match_cache_dir else run_dir.parent / "matching_cache"
        )
    _log(start_seconds, "Running daywise affine ROI matching")
    spacing = VoxelSpacing(
        z_um=float(config.z_um_per_plane),
        y_um=float(config.xy_um_per_px),
        x_um=float(config.xy_um_per_px),
    )
    run_daywise_graph_matching(
        manifest_path=effective_manifest_path,
        output_dir=match_dir,
        spacing=spacing,
        params=AffineOverlapParams(),
        registration_mode=str(config.registration_mode),
        registration_smoothing_um=float(config.registration_smoothing_um),
        max_pair_gap=int(config.max_pair_gap),
        pair_workers=int(config.pair_workers),
        overwrite=bool(config.overwrite),
        resume=bool(config.resume),
        skip_qc=bool(config.skip_matching_qc),
        qc_output_dir=match_dir / "qc",
        qc_dpi=int(config.qc_dpi),
        qc_max_examples=int(config.qc_max_examples),
        qc_max_total_examples=int(config.qc_max_total_examples),
        qc_random_seed=int(config.qc_random_seed),
        require_qc_success=bool(config.require_qc_success),
        stage_callback=report_matching_stage,
        cache_dir=match_cache_dir,
        qc_starter=start_matching_qc,
    )

    if config.resume:  # only now is it certain that the saved run fits these settings
        _write_acquisition_settings_checks(run_dir, acquisition_rows, acquisition_table, acquisition_qc)

    agreement_stage_start = time.perf_counter()
    _log(start_seconds, "Annotating graph tracks by agreement with balanced affine matches")
    agreement_summary = annotate_graph_affine_agreement(match_dir)
    _log_stage(
        start_seconds,
        agreement_stage_start,
        stage_durations_seconds,
        "graph_affine_agreement_annotation",
        "Graph/affine agreement annotation completed",
    )

    extraction_stage_start = time.perf_counter()
    extraction_config = replace(
        extraction_config,
        manifest=str(effective_manifest_path),
        match_dir=str(match_dir),
        output_root=str(run_dir / "extraction_work"),
    )
    reuse_extraction = config.resume and _has_current_extraction(extraction_dir)
    if reuse_extraction:
        blockers = _extraction_reuse_blockers(extraction_dir, extraction_config, int(config.pair_workers))
        if blockers:
            reuse_extraction = False
            _log(
                start_seconds,
                "Existing extraction does not match this run; extracting again. Changed: "
                + ", ".join(blockers),
            )
    if reuse_extraction:
        _log(start_seconds, f"Reusing existing extraction output: {extraction_dir}")
    else:
        _log(start_seconds, "Extracting graph-policy matched ROI intensities")
        temporary_extraction_dir = run_daywise_matched_roi_pipeline(
            extraction_config, workers=int(config.pair_workers)
        )
        extraction_dir = _relocate_extraction_output(
            Path(temporary_extraction_dir), extraction_dir
        )
    _log_stage(
        start_seconds,
        extraction_stage_start,
        stage_durations_seconds,
        "matched_roi_intensity_extraction",
        "Matched ROI intensity extraction completed",
    )

    annotation_stage_start = time.perf_counter()
    _log(start_seconds, "Propagating consensus and graph-only labels into extraction tables")
    extraction_annotation = annotate_extraction_outputs(
        extraction_dir, match_dir / "tracks_graph.csv", workers=int(config.pair_workers)
    )
    _log_stage(
        start_seconds,
        annotation_stage_start,
        stage_durations_seconds,
        "label_propagation",
        "Label propagation completed",
    )

    graph_plot_dir = plots_dir / "graph"
    quick_plot_task: BackgroundTask | None = None

    def finish_quick_plots() -> None:
        _, seconds = quick_plot_task.result()
        stage_durations_seconds["matched_output_quick_plots"] = float(seconds)
        _log(
            start_seconds,
            f"Matched-output quick plots completed | stage_duration={_format_duration(seconds)}",
        )

    if not config.skip_quick_plots:
        _log(
            start_seconds,
            "Rendering existing matched-output quick plots" + (" in the background" if background else ""),
        )
        quick_plot_task = BackgroundTask(
            _timed_call,
            build_quick_plots,
            dict(
                analysis_dir=extraction_dir,
                start_date=str(manifest_meta["start_date"]),
                top_n=int(config.top_n),
                policy="graph",
                output_dir=plots_dir,
            ),
            background=background,
        )
        cleanups.append(quick_plot_task.wait)
        if not background:
            finish_quick_plots()

    ranked_roi_views_dir: Path | None = None
    ranked_roi_batch_index: Path | None = None
    if not config.skip_ranked_roi_views:
        ranked_stage_start = time.perf_counter()
        _log(
            start_seconds,
            f"Rendering ranked individual ROI views: top/bottom {int(config.top_n)} | render_z_radius={render_z_radius}",
        )
        ranked_roi_views_dir = build_ranked_roi_views(
            run_dir=run_dir,
            policy="graph",
            top_n=int(config.top_n),
            directions=("increasing", "decreasing"),
            z_radius=render_z_radius,
            workers=int(config.pair_workers),
        )
        ranked_roi_batch_index = ranked_roi_views_dir / "ranked_roi_batch_index.csv"
        _log_stage(
            start_seconds,
            ranked_stage_start,
            stage_durations_seconds,
            "ranked_individual_roi_validation",
            f"Ranked individual ROI views completed: {ranked_roi_views_dir}",
        )

    wrapped_stage_start = time.perf_counter()
    _log(start_seconds, "Rendering wrapped daywise red-green linear-fit panels")
    wrapped_plot_path = (
        graph_plot_dir
        / f"daywise_green_red_linear_fit_scatters_wrapped_{int(config.plot_columns)}cols.png"
    )
    plot_wrapped_daywise_linear_relationships(
            metrics_path=extraction_dir / "matched_session_population_roi_metrics.csv",
        fit_summary_path=(
            extraction_dir / "matched_daywise_green_red_linear_fit_summary.csv"
        ),
        output_path=wrapped_plot_path,
        start_date=str(manifest_meta["start_date"]),
        max_columns=int(config.plot_columns),
    )
    _log_stage(
        start_seconds,
        wrapped_stage_start,
        stage_durations_seconds,
        "wrapped_daywise_red_green_fit_panels",
        "Wrapped daywise red-green fit panels completed",
    )
    if background:
        if quick_plot_task is not None:
            finish_quick_plots()
        if qc_task is not None:
            try:
                finish_matching_qc()
            finally:
                if not reuse_extraction:
                    _refresh_match_log_hash(extraction_dir, match_dir)

    finished_utc = datetime.now(timezone.utc).isoformat()
    total_seconds = time.perf_counter() - start_seconds
    stage_durations_seconds["total"] = float(total_seconds)
    extraction_coverage_path = extraction_dir / "session_coverage_fit_qc.csv"
    extraction_window_path = extraction_dir / "longest_supported_window.json"
    extraction_run_log_path = extraction_dir / "run_log.json"
    extraction_coverage = (
        pd.read_csv(extraction_coverage_path).to_dict("records")
        if extraction_coverage_path.is_file() else []
    )
    extraction_window = (
        json.loads(extraction_window_path.read_text(encoding="utf-8"))
        if extraction_window_path.is_file() else None
    )
    extraction_warnings = (
        json.loads(extraction_run_log_path.read_text(encoding="utf-8")).get("warnings", [])
        if extraction_run_log_path.is_file() else []
    )
    outputs = {
        "run_dir": str(run_dir),
        "matching_dir": str(match_dir),
        "matching_qc_dir": str(match_dir / "qc"),
        "matching_cache_dir": str(match_cache_dir) if match_cache_dir is not None else None,
        "extraction_dir": str(extraction_dir),
        "plots_dir": str(plots_dir),
        "wrapped_linear_fit_plot": str(wrapped_plot_path),
        "session_coverage_fit_qc": str(extraction_coverage_path) if extraction_coverage_path.is_file() else None,
        "longest_supported_window": str(extraction_window_path) if extraction_window_path.is_file() else None,
        "longest_supported_window_ranking": str(extraction_dir / "longest_supported_window_ranking.csv") if (extraction_dir / "longest_supported_window_ranking.csv").is_file() else None,
        "longest_supported_window_tracks": str(extraction_dir / "matched_roi_tracks_longest_supported_window.csv") if (extraction_dir / "matched_roi_tracks_longest_supported_window.csv").is_file() else None,
        "longest_supported_window_metrics": str(extraction_dir / "matched_roi_metrics_longest_supported_window.csv") if (extraction_dir / "matched_roi_metrics_longest_supported_window.csv").is_file() else None,
        "acquisition_settings_by_session": str(run_dir / "acquisition_settings_by_session.csv"),
        "acquisition_settings_qc": str(run_dir / "acquisition_settings_qc.json"),
        "ranked_roi_views_dir": (
            str(ranked_roi_views_dir) if ranked_roi_views_dir is not None else None
        ),
        "ranked_roi_batch_index": (
            str(ranked_roi_batch_index) if ranked_roi_batch_index is not None else None
        ),
    }
    if selection.mode != "all":
        outputs["selected_session_manifest"] = str(effective_manifest_path)
        outputs["session_selection"] = str(run_dir / "session_selection.json")
    run_manifest = {
        "master_runner_version": MASTER_RUNNER_VERSION,
        "mode": config.mode,
        "project": config.project_provenance,
        **(config.project_provenance or {}),
        "run_started_local": run_started_local,
        "run_finished_utc": finished_utc,
        "duration_seconds": float(total_seconds),
        "duration_hms": _format_duration(total_seconds),
        "total_duration_seconds": float(total_seconds),
        "total_duration_hms": _format_duration(total_seconds),
        "stage_durations_seconds": stage_durations_seconds,
        "config": {**asdict(config), "render_z_radius": render_z_radius},
        "dataset_dir": str(dataset_dir),
        "manifest_path": str(effective_manifest_path),
        "source_manifest_path": str(source_manifest_path),
        "source_manifest_sha256": source_manifest_sha256,
        "effective_manifest_path": str(effective_manifest_path),
        "effective_manifest_sha256": effective_manifest_sha256,
        "session_selection": selection_provenance,
        "manifest": {
            "path": str(effective_manifest_path),
            "sha256": effective_manifest_sha256,
            "n_sessions": int(selected_meta["n_sessions"]),
            "n_required_sessions": int(selected_meta["n_required_sessions"]),
            "first_date": selected_meta["first_date"].isoformat(),
            "last_date": selected_meta["last_date"].isoformat(),
            "session_ids": selected_meta["session_ids"],
        },
        "agreement": agreement_summary,
        "extraction_annotation": extraction_annotation,
        "extraction_session_coverage_fit_qc": extraction_coverage,
        "longest_supported_window": extraction_window,
        "extraction_warnings": extraction_warnings,
        "outputs": outputs,
        "acquisition_settings_qc": acquisition_qc,
    }
    _write_json(run_dir / "run_manifest.json", run_manifest)
    _write_master_summary(
        run_dir=run_dir,
        config=config,
        source_manifest_path=source_manifest_path,
        effective_manifest_path=effective_manifest_path,
        selection=selection,
        source_meta=source_meta,
        selected_meta=selected_meta,
        agreement_summary=agreement_summary,
        extraction_annotation=extraction_annotation,
        match_dir=match_dir,
        extraction_dir=extraction_dir,
        plots_dir=plots_dir,
        ranked_roi_views_dir=ranked_roi_views_dir,
    )

    _log(start_seconds, f"Master pipeline completed | total_duration={_format_duration(total_seconds)}")
    print(f"output_dir={run_dir}", flush=True)
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="Explicit legacy dataset directory.")
    parser.add_argument("--project-config", default=None)
    parser.add_argument("--mouse-id", default=None)
    parser.add_argument("--laser-nm", type=int, default=None)
    parser.add_argument("--manifest", default=None, help="Explicit legacy daywise session manifest CSV.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: <dataset>/analysis/daywise_master_runs.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Stable run folder name. A dataset/date/session name is generated by default.",
    )
    parser.add_argument(
        "--sessions",
        default=None,
        help="Run only a contiguous subset: first:N or last:N. Default: all sessions.",
    )
    parser.add_argument("--xy-um-per-px", type=float, default=None)
    parser.add_argument("--z-um-per-plane", type=float, default=None)
    parser.add_argument("--max-pair-gap", type=int, default=2)
    parser.add_argument(
        "--pair-workers",
        type=int,
        default=1,
        help=(
            "Worker processes for matching, QC figures, extraction and ranked views (default: 1). "
            "With more than one, QC and quick plots are drawn while later stages run."
        ),
    )
    parser.add_argument("--registration-mode", choices=REGISTRATION_MODES, default=DEFAULT_REGISTRATION_MODE)
    parser.add_argument("--registration-smoothing-um", type=float, default=DEFAULT_LOCAL_SMOOTHING_UM)
    parser.add_argument("--green-dark", type=float, default=319.0)
    parser.add_argument("--red-dark", type=float, default=534.0)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument(
        "--plot-columns",
        type=int,
        default=7,
        help="Maximum number of day panels per row in the wrapped linear-fit plot.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--match-cache-dir", default=None,
        help="Folder with finished session pairs to reuse (default: matching_cache next to the run folders).",
    )
    parser.add_argument(
        "--no-match-cache", action="store_true",
        help="Calculate every session pair again and save none for later runs.",
    )
    parser.add_argument("--skip-matching-qc", action="store_true")
    parser.add_argument("--skip-quick-plots", action="store_true")
    parser.add_argument("--skip-ranked-roi-views", action="store_true")
    parser.add_argument("--render-z-radius", type=int, default=0)
    parser.add_argument("--ranked-roi-z-radius", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--require-qc-success", action="store_true")
    parser.add_argument("--qc-dpi", type=int, default=150)
    parser.add_argument("--qc-max-examples", type=int, default=20)
    parser.add_argument("--qc-max-total-examples", type=int, default=100)
    parser.add_argument("--qc-random-seed", type=int, default=0)
    parser.add_argument(
        "--segmentation-qc-mode",
        default="all_required",
        choices=["all_required", "fraction"],
    )
    parser.add_argument("--min-segmentation-pass-fraction", type=float, default=1.0)
    parser.add_argument("--min-volume-um3", type=float, default=None)
    parser.add_argument("--max-volume-um3", type=float, default=None)
    parser.add_argument("--min-bbox-depth-planes", type=float, default=None)
    parser.add_argument("--max-bbox-depth-planes", type=float, default=None)
    parser.add_argument("--exclude-xy-edge", action="store_true")
    parser.add_argument("--exclude-z-edge", action="store_true")
    parser.add_argument("--max-volume-ratio-from-track-median", type=float, default=None)
    parser.add_argument("--trajectory-min-sessions", type=int, default=2)
    parser.add_argument("--trajectory-min-session-fraction", type=float, default=None)
    parser.add_argument("--trajectory-max-internal-missing-sessions", type=int, default=None)
    parser.add_argument("--trajectory-require-first-session", action="store_true")
    parser.add_argument("--trajectory-require-last-session", action="store_true")
    parser.add_argument("--require-acquisition-settings-consistent", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    draw_off_screen()
    context = resolve_selection(dataset=args.dataset, project_config=args.project_config, mouse_id=args.mouse_id, laser_nm=args.laser_nm, output_root=args.output_root)
    requested_manifest=args.manifest
    requested_xy=args.xy_um_per_px
    requested_z=args.z_um_per_plane
    if context.project_config is not None:
        if requested_manifest is not None: raise ValueError("Project mode selects its validated manifest automatically; do not pass --manifest.")
        args.dataset = str(context.dataset_dir)
        args.manifest = str(manifest_plan_path(context) if args.sessions else ready_manifest_path(context))
        args.output_root = str(context.analysis_dir)
        catalog_x, catalog_y, catalog_z = catalog_spacing(context)
        if catalog_x != catalog_y: raise ValueError("Master pipeline currently requires equal catalog X/Y spacing")
        catalog_xy=catalog_x
        mouse_meta=selected_mouse_metadata(context)
        selected_rows=selected_catalog_rows(context)
        source_catalog=catalog_path(context)
        companion=Path(args.manifest).with_name("manifest_metadata.json")
        catalog_selected_session_ids = [row["session_id"] for row in selected_rows]
        catalog_selected_acquisition_ids = [row["acquisition_id"] for row in selected_rows]
        project_provenance={"mouse_id":context.mouse_id,"experimental_group":mouse_meta.get("experimental_group"),"cohort":mouse_meta.get("cohort"),"viral_constructs":mouse_meta.get("viral_constructs"),"laser_nm":context.laser_nm,"source_catalog_path":str(source_catalog),"source_catalog_sha256":file_sha256(source_catalog),"source_catalog_version":json.loads((source_catalog.parent / "validation_report.json").read_text(encoding="utf-8")).get("catalog_version") if (source_catalog.parent / "validation_report.json").is_file() else None,"source_manifest_path":str(args.manifest),"manifest_metadata_path":str(companion),"selected_session_ids":catalog_selected_session_ids,"selected_acquisition_ids":catalog_selected_acquisition_ids,"catalog_selected_session_ids":catalog_selected_session_ids,"catalog_selected_acquisition_ids":catalog_selected_acquisition_ids,"catalog_spacing_um":{"x":catalog_x,"y":catalog_y,"z":catalog_z},"spacing_overrides_um":{"xy":requested_xy,"z":requested_z}}
        args.xy_um_per_px = catalog_xy if args.xy_um_per_px is None else args.xy_um_per_px
        args.z_um_per_plane = catalog_z if args.z_um_per_plane is None else args.z_um_per_plane
        project_provenance["effective_spacing_um"]={"x":args.xy_um_per_px,"y":args.xy_um_per_px,"z":args.z_um_per_plane}
    elif args.xy_um_per_px is None or args.z_um_per_plane is None:
        args.xy_um_per_px = 710.0 / 1024.0 if args.xy_um_per_px is None else args.xy_um_per_px
        args.z_um_per_plane = 5.0 if args.z_um_per_plane is None else args.z_um_per_plane
    if context.project_config is None and not args.manifest:
        raise ValueError("Legacy mode requires explicit --dataset and --manifest paths.")
    if args.overwrite and args.resume:
        raise ValueError("Choose only one of --overwrite or --resume.")
    if int(args.plot_columns) < 1:
        raise ValueError("--plot-columns must be at least 1.")
    if int(args.render_z_radius) < 0:
        raise ValueError("--render-z-radius must be at least 0.")
    if int(args.ranked_roi_z_radius) < 0:
        raise ValueError("--ranked-roi-z-radius must be at least 0.")
    config = MasterPipelineConfig(
        dataset=args.dataset,
        manifest=args.manifest,
        output_root=args.output_root,
        run_name=args.run_name,
        sessions=args.sessions,
        mode=context.mode,
        project_provenance=project_provenance if context.mode == "project" else None,
        xy_um_per_px=args.xy_um_per_px,
        z_um_per_plane=args.z_um_per_plane,
        max_pair_gap=args.max_pair_gap,
        pair_workers=args.pair_workers,
        registration_mode=str(args.registration_mode),
        registration_smoothing_um=float(args.registration_smoothing_um),
        green_dark=args.green_dark,
        red_dark=args.red_dark,
        epsilon=args.epsilon,
        top_n=args.top_n,
        plot_columns=args.plot_columns,
        overwrite=bool(args.overwrite),
        resume=bool(args.resume),
        skip_matching_qc=bool(args.skip_matching_qc),
        skip_quick_plots=bool(args.skip_quick_plots),
        skip_ranked_roi_views=bool(args.skip_ranked_roi_views),
        ranked_roi_z_radius=int(args.ranked_roi_z_radius),
        render_z_radius=int(args.render_z_radius),
        require_qc_success=bool(args.require_qc_success),
        qc_dpi=args.qc_dpi,
        qc_max_examples=args.qc_max_examples,
        qc_max_total_examples=args.qc_max_total_examples,
        qc_random_seed=args.qc_random_seed,
        segmentation_qc_mode=args.segmentation_qc_mode,
        min_segmentation_pass_fraction=args.min_segmentation_pass_fraction,
        min_volume_um3=args.min_volume_um3,
        max_volume_um3=args.max_volume_um3,
        min_bbox_depth_planes=args.min_bbox_depth_planes,
        max_bbox_depth_planes=args.max_bbox_depth_planes,
        exclude_xy_edge=bool(args.exclude_xy_edge),
        exclude_z_edge=bool(args.exclude_z_edge),
        max_volume_ratio_from_track_median=args.max_volume_ratio_from_track_median,
        trajectory_min_sessions=args.trajectory_min_sessions,
        trajectory_min_session_fraction=args.trajectory_min_session_fraction,
        trajectory_max_internal_missing_sessions=args.trajectory_max_internal_missing_sessions,
        trajectory_require_first_session=bool(args.trajectory_require_first_session),
        trajectory_require_last_session=bool(args.trajectory_require_last_session),
        require_acquisition_settings_consistent=bool(args.require_acquisition_settings_consistent),
        acquisition_settings_rows=tuple(selected_rows) if context.mode == "project" else (),
        reuse_matches=not bool(args.no_match_cache),
        match_cache_dir=args.match_cache_dir,
    )
    return run_master_pipeline(config)


if __name__ == "__main__":
    main()
