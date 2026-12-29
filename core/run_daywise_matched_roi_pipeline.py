"""Run daywise matched ROI extraction from daily masks and registered images."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _import_dir in (_REPO_ROOT / "core", _REPO_ROOT / "matching"):
    _import_dir_str = str(_import_dir)
    if _import_dir_str not in sys.path:
        sys.path.append(_import_dir_str)

from analysis_paths import get_dataset_analysis_dir, resolve_dataset_dir
from project_cli import add_project_selector, ready_manifest_path, resolve_selection
from roi_log_ratio_analysis import (
    apply_channel_dark_correction,
    compute_green_red_fit_residuals,
    compute_log_ratio_metrics,
    filter_complete_rois,
    summarize_daily_green_red_linear_fits_tolerant,
    summarize_residual_sign_changes,
    wide_table_from_long_table,
)
from parallel_tasks import run_tasks
from session_manifest import SessionRecord, load_session_manifest, validate_manifest_for_intensity
from session_population_normalization import (
    FIT_POPULATION_NAME,
    extract_session_population,
    fit_session_population,
    measure_sessions,
    summarize_signal_qc,
)
from longest_supported_window import select_longest_supported_window
from trajectory_eligibility import TrajectoryEligibilityConfig, build_trajectory_eligibility, build_trajectory_matrices
from match_policy_registry import DEFAULT_ANALYSIS_POLICIES, SUPPORTED_MATCH_POLICIES, resolve_requested_policies

ANALYSIS_VERSION = "0.3.4"


@dataclass(frozen=True)
class SegmentationQCConfig:
    mode: str = "all_required"
    min_volume_um3: float | None = None
    max_volume_um3: float | None = None
    min_bbox_depth_planes: float | None = None
    max_bbox_depth_planes: float | None = None
    exclude_xy_edge: bool = False
    exclude_z_edge: bool = False
    max_volume_ratio_from_track_median: float | None = None
    min_segmentation_pass_fraction: float = 1.0

    @property
    def is_configured(self) -> bool:
        return any(
            value is not None
            for value in [
                self.min_volume_um3,
                self.max_volume_um3,
                self.min_bbox_depth_planes,
                self.max_bbox_depth_planes,
                self.max_volume_ratio_from_track_median,
            ]
        ) or self.exclude_xy_edge or self.exclude_z_edge

    def __post_init__(self) -> None:
        if self.mode not in {"all_required", "fraction"}:
            raise ValueError("mode must be either 'all_required' or 'fraction'.")
        if not 0.0 < float(self.min_segmentation_pass_fraction) <= 1.0:
            raise ValueError("min_segmentation_pass_fraction must be within (0, 1].")
        if self.max_volume_ratio_from_track_median is not None and float(self.max_volume_ratio_from_track_median) <= 0:
            raise ValueError("max_volume_ratio_from_track_median must be positive when provided.")


@dataclass(frozen=True)
class DaywiseMatchedPipelineConfig:
    dataset: str
    manifest: str
    match_dir: str
    output_root: str | None = None
    policies: tuple[str, ...] = ("high", "balanced")
    green_dark: float = 319.0
    red_dark: float = 534.0
    epsilon: float = 1.0
    segmentation_qc_mode: str = "all_required"
    min_segmentation_pass_fraction: float = 1.0
    min_volume_um3: float | None = None
    max_volume_um3: float | None = None
    min_bbox_depth_planes: float | None = None
    max_bbox_depth_planes: float | None = None
    exclude_xy_edge: bool = False
    exclude_z_edge: bool = False
    max_volume_ratio_from_track_median: float | None = None
    trajectory_min_sessions: int = 2
    trajectory_min_session_fraction: float | None = None
    trajectory_max_internal_missing_sessions: int | None = None
    trajectory_require_first_session: bool = False
    trajectory_require_last_session: bool = False

    def segmentation_qc(self) -> SegmentationQCConfig:
        return SegmentationQCConfig(
            mode=self.segmentation_qc_mode,
            min_volume_um3=self.min_volume_um3,
            max_volume_um3=self.max_volume_um3,
            min_bbox_depth_planes=self.min_bbox_depth_planes,
            max_bbox_depth_planes=self.max_bbox_depth_planes,
            exclude_xy_edge=self.exclude_xy_edge,
            exclude_z_edge=self.exclude_z_edge,
            max_volume_ratio_from_track_median=self.max_volume_ratio_from_track_median,
            min_segmentation_pass_fraction=self.min_segmentation_pass_fraction,
        )

    def trajectory_eligibility(self) -> TrajectoryEligibilityConfig:
        return TrajectoryEligibilityConfig(
            min_sessions=self.trajectory_min_sessions,
            min_session_fraction=self.trajectory_min_session_fraction,
            max_internal_missing_sessions=self.trajectory_max_internal_missing_sessions,
            require_first_session=self.trajectory_require_first_session,
            require_last_session=self.trajectory_require_last_session,
        )


def format_duration_seconds(duration_seconds: float) -> str:
    total_seconds = max(0, int(duration_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def log_stage_start(stage_label: str, pipeline_start_seconds: float) -> float:
    elapsed = time.perf_counter() - pipeline_start_seconds
    print(f"[{format_duration_seconds(elapsed)}] {stage_label}...", flush=True)
    return time.perf_counter()


def log_stage_end(
    stage_label: str,
    pipeline_start_seconds: float,
    stage_start_seconds: float,
    stage_durations_seconds: dict[str, float],
    stage_key: str,
    detail: str | None = None,
) -> None:
    stage_duration = time.perf_counter() - stage_start_seconds
    stage_durations_seconds[stage_key] = float(stage_duration)
    elapsed = time.perf_counter() - pipeline_start_seconds
    detail_suffix = "" if not detail else f" | {detail}"
    print(
        f"[{format_duration_seconds(elapsed)}] Finished {stage_label} "
        f"({stage_duration:.1f}s){detail_suffix}",
        flush=True,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_session_inputs(records: list[SessionRecord], workers: int = 1) -> dict[str, dict[str, str]]:
    """Hash the files each session is measured from, keyed by session ID and file kind."""

    files = [
        (str(record.session_id), kind, path)
        for record in records
        for kind, path in (("mask", record.mask_path), ("red", record.red_image_path), ("green", record.green_image_path))
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        digests = executor.map(_sha256_file, [path for _, _, path in files])
        hashes: dict[str, dict[str, str]] = {}
        for (session_id, kind, _), digest in zip(files, digests):
            hashes.setdefault(session_id, {})[kind] = digest
    return hashes


def _masks_changed_since_matching(match_log_path: Path, input_sha256: dict[str, dict[str, str]]) -> list[str]:
    """Name the sessions whose mask is not the one that was matched, as far as that was recorded."""

    fingerprint = json.loads(match_log_path.read_text(encoding="utf-8")).get("run_fingerprint") or {}
    matched = fingerprint.get("mask_hashes") or {}
    return [
        session_id for session_id, hashes in input_sha256.items()
        if session_id in matched and matched[session_id] != hashes["mask"]
    ]


def _safe_package_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _package_versions() -> dict[str, str | None]:
    return {
        "numpy": _safe_package_version("numpy"),
        "pandas": _safe_package_version("pandas"),
        "scipy": _safe_package_version("scipy"),
        "scikit-image": _safe_package_version("scikit-image"),
        "tifffile": _safe_package_version("tifffile"),
    }


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def _manifest_dataframe(records: list[SessionRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "session_index": int(record.session_index),
                "session_id": str(record.session_id),
                "acquisition_date": record.acquisition_date.isoformat(),
                "mask_path": str(record.mask_path),
                "red_image_path": str(record.red_image_path) if record.red_image_path is not None else "",
                "green_image_path": str(record.green_image_path) if record.green_image_path is not None else "",
                "required": bool(record.required),
            }
        )
    return pd.DataFrame(rows)


def _normalize_manifest_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    if output.empty:
        return output
    output["session_index"] = pd.to_numeric(output["session_index"], errors="raise").astype(int)
    output["session_id"] = output["session_id"].astype(str)
    output["acquisition_date"] = output["acquisition_date"].astype(str)
    for column in ["mask_path", "red_image_path", "green_image_path"]:
        if column in output.columns:
            output[column] = output[column].fillna("").astype(str)
    if "required" in output.columns:
        output["required"] = output["required"].map(lambda value: str(value).strip().lower() == "true")
    return output.sort_values("session_index").reset_index(drop=True)


def session_manifest_matches(path: Path, records: list[SessionRecord]) -> bool:
    """Whether a saved ``session_manifest_resolved.csv`` describes exactly these sessions."""

    expected = _normalize_manifest_dataframe(_manifest_dataframe(records))
    saved = _normalize_manifest_dataframe(pd.read_csv(path, dtype={"session_id": str}))
    return list(saved.columns) == list(expected.columns) and saved.equals(expected)


def _elapsed_days_lookup(records: list[SessionRecord]) -> dict[str, int]:
    required_dates = [record.acquisition_date for record in records if record.required]
    if not required_dates:
        return {str(record.session_id): 0 for record in records}
    start_date = min(required_dates)
    return {str(record.session_id): int((record.acquisition_date - start_date).days) for record in records}


def _load_match_dir(match_dir: Path) -> dict[str, Path]:
    required = {
        "session_manifest_resolved": match_dir / "session_manifest_resolved.csv",
        "roi_features": match_dir / "roi_features.csv",
        "run_log": match_dir / "run_log.json",
    }
    optional = {
        "tracks_high": match_dir / "tracks_high.csv",
        "tracks_balanced": match_dir / "tracks_balanced.csv",
        "tracks_graph": match_dir / "tracks_graph.csv",
    }
    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing matcher output file {name!r}: {path}")
    for name, path in optional.items():
        if path.exists():
            required[name] = path
    return required


def _track_lookup(tracks_table: pd.DataFrame, policy: str, records: list[SessionRecord]) -> pd.DataFrame:
    """One row per track and session in which the track has an ROI."""

    elapsed_days_by_session = _elapsed_days_lookup(records)
    sessions = [
        (
            tracks_table[column].tolist(),
            {
                "session_index": int(record.session_index),
                "day": int(record.session_index),
                "session_id": str(record.session_id),
                "acquisition_date": record.acquisition_date.isoformat(),
                "elapsed_days": int(elapsed_days_by_session[str(record.session_id)]),
            },
            bool(record.required),
        )
        for record in records
        if (column := f"{record.session_id}_roi") in tracks_table
    ]
    rows: list[dict[str, object]] = []
    for position, (cluster_id, track_uid) in enumerate(zip(tracks_table["cluster_id"], tracks_table["track_uid"])):
        for labels, session_fields, required in sessions:
            label = labels[position]
            if pd.isna(label):
                continue
            rows.append(
                {
                    "match_policy": policy,
                    "roi_id": int(cluster_id),
                    "track_uid": str(track_uid),
                    "cluster_id": int(cluster_id),
                    **session_fields,
                    "mask_label": int(label),
                    "session_roi_label": int(label),
                    "required": required,
                }
            )
    return pd.DataFrame(rows)


def _extract_policy_raw_table(
    *,
    observation_lookup: pd.DataFrame,
    records: list[SessionRecord],
    measurements: dict[str, dict[str, object]],
    green_dark: float,
    red_dark: float,
) -> pd.DataFrame:
    if observation_lookup.empty:
        return pd.DataFrame(
            columns=[
                "match_policy",
                "roi_id",
                "track_uid",
                "cluster_id",
                "session_index",
                "day",
                "session_id",
                "acquisition_date",
                "elapsed_days",
                "mask_label",
                "session_roi_label",
                "required",
                "channel",
                "mean_intensity",
                "image",
                "image_path",
                "mask_path",
                "zero_hit_pass",
                "dark_value",
            ]
        )

    rows: list[pd.DataFrame] = []
    for record in records:
        session_observations = observation_lookup.loc[observation_lookup["session_id"] == record.session_id].copy()
        if session_observations.empty:
            continue
        for channel, dark_value in (("red", red_dark), ("green", green_dark)):
            image_path = record.red_image_path if channel == "red" else record.green_image_path
            assert image_path is not None
            extracted_table = measurements[str(record.session_id)][channel].rename(columns={"roi_id": "mask_label"})
            merged = session_observations.merge(
                extracted_table,
                on="mask_label",
                how="left",
                validate="many_to_one",
            )
            merged["channel"] = channel
            merged["mean_intensity"] = merged["mean_intensity"].astype(float)
            merged["zero_hit_pass"] = merged["mean_intensity"].notna()
            merged["image"] = image_path.name
            merged["image_path"] = str(image_path)
            merged["mask_path"] = str(record.mask_path)
            merged["dark_value"] = float(dark_value)
            rows.append(merged)

    raw_table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not raw_table.empty:
        raw_table = raw_table.sort_values(
            ["match_policy", "roi_id", "day", "channel"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
    return raw_table


def _build_roi_day_table(corrected_table: pd.DataFrame, track_lookup: pd.DataFrame) -> pd.DataFrame:
    wide_table = wide_table_from_long_table(
        corrected_table,
        intensity_column="mean_intensity_corrected",
    )
    metadata = track_lookup.loc[
        :, [
            "roi_id",
            "day",
            "track_uid",
            "cluster_id",
            "match_policy",
            "session_index",
            "session_id",
            "acquisition_date",
            "elapsed_days",
            "session_roi_label",
            "mask_label",
            "required",
        ]
    ].drop_duplicates()
    roi_day_table = wide_table.merge(
        metadata,
        on=["roi_id", "day"],
        how="left",
        validate="one_to_one",
    )
    return roi_day_table.sort_values(["match_policy", "roi_id", "day"]).reset_index(drop=True)


def _apply_geometry_qc(geometry_long: pd.DataFrame, qc_config: SegmentationQCConfig) -> pd.DataFrame:
    table = geometry_long.copy()
    if table.empty:
        table["segmentation_qc_status"] = pd.Series(dtype=str)
        table["track_median_volume_um3"] = pd.Series(dtype=float)
        table["volume_ratio_to_track_median"] = pd.Series(dtype=float)
        table["volume_fold_change_to_track_median"] = pd.Series(dtype=float)
        table["geometry_qc_pass"] = pd.Series(dtype="boolean")
        for column in [
            "geometry_min_volume_pass",
            "geometry_max_volume_pass",
            "geometry_min_bbox_depth_pass",
            "geometry_max_bbox_depth_pass",
            "geometry_xy_edge_pass",
            "geometry_z_edge_pass",
            "geometry_volume_ratio_pass",
        ]:
            table[column] = pd.Series(dtype="boolean")
        return table

    table["track_median_volume_um3"] = table.groupby("roi_id")["volume_um3"].transform("median")
    table["volume_ratio_to_track_median"] = table["volume_um3"] / table["track_median_volume_um3"]
    table["volume_fold_change_to_track_median"] = np.maximum(
        table["volume_ratio_to_track_median"],
        1.0 / table["volume_ratio_to_track_median"],
    )
    table["segmentation_qc_status"] = "configured" if qc_config.is_configured else "not_configured"
    if not qc_config.is_configured:
        table["geometry_qc_pass"] = pd.NA
        for column in [
            "geometry_min_volume_pass",
            "geometry_max_volume_pass",
            "geometry_min_bbox_depth_pass",
            "geometry_max_bbox_depth_pass",
            "geometry_xy_edge_pass",
            "geometry_z_edge_pass",
            "geometry_volume_ratio_pass",
        ]:
            table[column] = pd.NA
        return table

    table["geometry_min_volume_pass"] = True
    table["geometry_max_volume_pass"] = True
    table["geometry_min_bbox_depth_pass"] = True
    table["geometry_max_bbox_depth_pass"] = True
    table["geometry_xy_edge_pass"] = True
    table["geometry_z_edge_pass"] = True
    table["geometry_volume_ratio_pass"] = True

    if qc_config.min_volume_um3 is not None:
        table["geometry_min_volume_pass"] = table["volume_um3"] >= float(qc_config.min_volume_um3)
    if qc_config.max_volume_um3 is not None:
        table["geometry_max_volume_pass"] = table["volume_um3"] <= float(qc_config.max_volume_um3)
    if qc_config.min_bbox_depth_planes is not None:
        table["geometry_min_bbox_depth_pass"] = table["bbox_depth_planes"] >= float(qc_config.min_bbox_depth_planes)
    if qc_config.max_bbox_depth_planes is not None:
        table["geometry_max_bbox_depth_pass"] = table["bbox_depth_planes"] <= float(qc_config.max_bbox_depth_planes)
    if qc_config.exclude_xy_edge:
        table["geometry_xy_edge_pass"] = ~table["touches_xy_edge"].astype(bool)
    if qc_config.exclude_z_edge:
        table["geometry_z_edge_pass"] = ~table["touches_z_edge"].astype(bool)
    if qc_config.max_volume_ratio_from_track_median is not None:
        threshold = float(qc_config.max_volume_ratio_from_track_median)
        table["geometry_volume_ratio_pass"] = table["volume_fold_change_to_track_median"] <= threshold

    geometry_columns = [
        "geometry_min_volume_pass",
        "geometry_max_volume_pass",
        "geometry_min_bbox_depth_pass",
        "geometry_max_bbox_depth_pass",
        "geometry_xy_edge_pass",
        "geometry_z_edge_pass",
        "geometry_volume_ratio_pass",
    ]
    table["geometry_qc_pass"] = table[geometry_columns].all(axis=1)
    return table


def _track_geometry_summary(geometry_long: pd.DataFrame, qc_config: SegmentationQCConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    required = geometry_long["required"].to_numpy(dtype=bool)
    session_codes = pd.factorize(geometry_long["session_id"])[0]
    statuses = geometry_long["segmentation_qc_status"].tolist()
    touches_edge = (geometry_long["touches_xy_edge"].astype(bool) | geometry_long["touches_z_edge"].astype(bool)).to_numpy()
    all_volumes = pd.to_numeric(geometry_long["volume_um3"], errors="coerce").to_numpy(dtype=float)
    geometry_pass = (
        geometry_long["geometry_qc_pass"].eq(True).to_numpy(dtype=bool, na_value=False)
        if "geometry_qc_pass" in geometry_long else np.zeros(len(geometry_long), dtype=bool)
    )
    for roi_id, positions in sorted(geometry_long.groupby("roi_id").indices.items()):
        required_positions = positions[required[positions]]
        n_required_sessions = len(set(session_codes[required_positions].tolist()) - {-1})
        status = str(statuses[positions[0]])
        if status == "not_configured":
            n_geometry_qc_pass = np.nan
            pass_fraction = np.nan
            segmentation_qc_pass_all_required_days = pd.NA
        else:
            n_geometry_qc_pass = int(geometry_pass[required_positions].sum())
            pass_fraction = float(n_geometry_qc_pass / n_required_sessions) if n_required_sessions > 0 else np.nan
            if qc_config.mode == "fraction":
                segmentation_qc_pass_all_required_days = bool(pass_fraction >= float(qc_config.min_segmentation_pass_fraction))
            else:
                segmentation_qc_pass_all_required_days = bool(n_required_sessions > 0 and n_geometry_qc_pass == n_required_sessions)
        n_edge_sessions = int(touches_edge[positions].sum())
        volumes = all_volumes[positions]
        volumes = volumes[~np.isnan(volumes)]
        max_volume_fold_change = float(volumes.max() / volumes.min()) if len(volumes) >= 2 and volumes.min() > 0 else np.nan
        rows.append(
            {
                "roi_id": int(roi_id),
                "segmentation_qc_status": status,
                "n_required_sessions": n_required_sessions,
                "n_geometry_qc_pass": n_geometry_qc_pass,
                "segmentation_qc_pass_fraction": pass_fraction,
                "segmentation_qc_pass_all_required_days": segmentation_qc_pass_all_required_days,
                "n_edge_sessions": n_edge_sessions,
                "max_volume_fold_change": max_volume_fold_change,
                "track_median_volume_um3": float(np.median(volumes)) if len(volumes) else np.nan,
                "min_volume_um3": float(volumes.min()) if len(volumes) else np.nan,
                "max_volume_um3": float(volumes.max()) if len(volumes) else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values("roi_id").reset_index(drop=True)
    return summary


def _compute_centroid_steps(geometry_long: pd.DataFrame) -> pd.DataFrame:
    table = geometry_long.sort_values(["roi_id", "session_index"]).copy()
    centroids = table[["centroid_z_um", "centroid_y_um", "centroid_x_um"]].to_numpy(dtype=float)
    roi_ids = table["roi_id"].to_numpy()
    steps = np.full(len(table), np.nan)
    for row in np.flatnonzero(roi_ids[1:] == roi_ids[:-1]) + 1:
        steps[row] = np.linalg.norm(centroids[row] - centroids[row - 1])
    table["centroid_step_um_from_previous_observed_session"] = steps
    return table


def _roi_presence_summary(roi_day_table: pd.DataFrame, required_days: list[int]) -> pd.DataFrame:
    if roi_day_table.empty:
        return pd.DataFrame(
            columns=[
                "roi_id",
                "n_required_sessions_present",
                "n_required_sessions_missing",
                "missing_required_internal_days",
                "all_required_sessions_present",
                "exactly_one_required_session_missing",
            ]
        )

    valid_rows = roi_day_table.dropna(subset=["red", "green"]).copy()
    required_days = [int(day) for day in required_days]
    total_required = int(len(required_days))
    day_positions = {day: position for position, day in enumerate(required_days)}
    rows: list[dict[str, object]] = []
    days = valid_rows["day"].astype(int).tolist()
    is_required = valid_rows["required"].astype(bool).tolist()
    for roi_id, positions in sorted(valid_rows.groupby("roi_id").indices.items()):
        present_set = {days[row] for row in positions if is_required[row] and days[row] in day_positions}
        n_present = len(present_set)
        n_missing = total_required - n_present
        missing_internal = 0
        if n_present > 0:
            positions = [day_positions[day] for day in present_set]
            first_pos = min(positions)
            last_pos = max(positions)
            missing_internal = sum(1 for day in required_days[first_pos : last_pos + 1] if day not in present_set)
        rows.append(
            {
                "roi_id": int(roi_id),
                "n_required_sessions_present": n_present,
                "n_required_sessions_missing": n_missing,
                "missing_required_internal_days": int(missing_internal),
                "all_required_sessions_present": bool(n_missing == 0),
                "exactly_one_required_session_missing": bool(n_missing == 1),
            }
        )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values("roi_id").reset_index(drop=True)
    return summary


def _merge_reasons(existing: Any, additions: list[str]) -> str:
    reasons: list[str] = []
    if existing is not None and not pd.isna(existing):
        for reason in str(existing).split(","):
            reason = reason.strip()
            if reason:
                reasons.append(reason)
    for reason in additions:
        if reason and reason not in reasons:
            reasons.append(reason)
    return ",".join(reasons)


def _policy_analysis(
    *,
    policy: str,
    tracks_table: pd.DataFrame,
    records: list[SessionRecord],
    roi_features: pd.DataFrame,
    green_dark: float,
    red_dark: float,
    epsilon: float,
    required_days: list[int],
    qc_config: SegmentationQCConfig,
    measurements: dict[str, dict[str, object]],
) -> dict[str, Any]:
    tracks_table = tracks_table.copy()
    tracks_table["roi_id"] = pd.to_numeric(tracks_table["cluster_id"], errors="raise").astype(int)
    track_lookup = _track_lookup(tracks_table, policy, records)
    raw_table = _extract_policy_raw_table(
        observation_lookup=track_lookup,
        records=records,
        measurements=measurements,
        green_dark=green_dark,
        red_dark=red_dark,
    )
    empty_roi_day = pd.DataFrame({
        "roi_id": pd.Series(dtype=int), "day": pd.Series(dtype=int),
        "red": pd.Series(dtype=float), "green": pd.Series(dtype=float),
        "track_uid": pd.Series(dtype=str), "cluster_id": pd.Series(dtype=int),
        "match_policy": pd.Series(dtype=str), "session_index": pd.Series(dtype=int),
        "session_id": pd.Series(dtype=str), "acquisition_date": pd.Series(dtype=str),
        "elapsed_days": pd.Series(dtype=int), "session_roi_label": pd.Series(dtype=int),
        "mask_label": pd.Series(dtype=int), "required": pd.Series(dtype=bool),
    })
    empty_metrics = compute_log_ratio_metrics(empty_roi_day, epsilon=epsilon, baseline_day=min(required_days))
    empty_result = {
        "raw_table": raw_table,
        "corrected_table": raw_table,
        "roi_day_table": empty_roi_day,
        "complete_table": empty_roi_day.copy(),
        "metrics_table": empty_metrics.copy(),
        "all_metrics_table": empty_metrics.copy(),
        "fit_summary": summarize_daily_green_red_linear_fits_tolerant(
            empty_metrics, expected_days=required_days,
            not_run_reason="no_full_manifest_complete_tracks",
        ).assign(match_policy=policy),
        "residual_table": compute_green_red_fit_residuals(
            empty_metrics, fit_summary=summarize_daily_green_red_linear_fits_tolerant(
                empty_metrics, expected_days=required_days,
                not_run_reason="no_full_manifest_complete_tracks",
            ), baseline_day=min(required_days), allow_missing_fits=True,
        ),
        "residual_summary": pd.DataFrame(),
        "geometry_long": pd.DataFrame(),
        "track_summary": pd.DataFrame(),
        "matched_tracks": pd.DataFrame(),
        "filter_counts": pd.DataFrame(),
        "primary_matching": pd.DataFrame(),
        "primary_full_qc": pd.DataFrame(),
        "sensitivity_complete": pd.DataFrame(),
        "one_gap": pd.DataFrame(),
        "review_flagged": pd.DataFrame(),
        "complete_track_set": pd.DataFrame(),
        "one_gap_track_set": pd.DataFrame(),
        "primary_final": pd.DataFrame(),
        "primary_final_strict": pd.DataFrame(),
    }
    if raw_table.empty:
        return empty_result

    corrected_table = apply_channel_dark_correction(
        intensity_table=raw_table,
        green_dark=green_dark,
        red_dark=red_dark,
        intensity_column="mean_intensity",
        corrected_column="mean_intensity_corrected",
        clip_floor=None,
    )

    roi_day_table = _build_roi_day_table(corrected_table, track_lookup)
    complete_table = filter_complete_rois(roi_day_table, required_days=required_days)

    metrics_table = pd.DataFrame()
    fit_summary = pd.DataFrame()
    residual_table = pd.DataFrame()
    residual_summary = pd.DataFrame()
    baseline_day = min(required_days)
    all_metrics_table = compute_log_ratio_metrics(roi_day_table, epsilon=epsilon, baseline_day=baseline_day)
    if not complete_table.empty:
        metrics_table = compute_log_ratio_metrics(complete_table, epsilon=epsilon, baseline_day=baseline_day)
        fit_summary = summarize_daily_green_red_linear_fits_tolerant(
            metrics_table, expected_days=required_days,
        )
        fit_summary.insert(0, "match_policy", policy)
        residual_table = compute_green_red_fit_residuals(
            metrics_table,
            fit_summary=fit_summary.drop(columns=["match_policy"]),
            baseline_day=baseline_day,
            allow_missing_fits=True,
        )
        residual_summary = summarize_residual_sign_changes(residual_table)
        residual_summary = residual_summary.merge(
            track_lookup.loc[:, ["roi_id", "track_uid", "cluster_id", "match_policy"]].drop_duplicates("roi_id"),
            on="roi_id",
            how="left",
            validate="one_to_one",
        )
    else:
        metrics_table = compute_log_ratio_metrics(
            complete_table, epsilon=epsilon, baseline_day=baseline_day,
        )
        fit_summary = summarize_daily_green_red_linear_fits_tolerant(
            metrics_table,
            expected_days=required_days,
            not_run_reason="no_full_manifest_complete_tracks",
        )
        fit_summary.insert(0, "match_policy", policy)
        residual_table = compute_green_red_fit_residuals(
            metrics_table,
            fit_summary=fit_summary.drop(columns=["match_policy"]),
            baseline_day=baseline_day,
            allow_missing_fits=True,
        )

    geometry_long = track_lookup.merge(
        roi_features,
        left_on=["session_id", "mask_label"],
        right_on=["session_id", "label"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_feature"),
    )
    geometry_long = _compute_centroid_steps(geometry_long)
    geometry_long = _apply_geometry_qc(geometry_long, qc_config)
    track_summary = _track_geometry_summary(geometry_long, qc_config)
    matched_tracks = tracks_table.copy().merge(track_summary, on="roi_id", how="left", validate="one_to_one")
    presence_summary = _roi_presence_summary(roi_day_table, required_days)
    matched_tracks = matched_tracks.merge(presence_summary, on="roi_id", how="left", validate="one_to_one")

    matched_tracks["n_required_sessions_present"] = matched_tracks["n_required_sessions_present"].fillna(0).astype(int)
    matched_tracks["n_required_sessions_missing"] = matched_tracks["n_required_sessions_missing"].fillna(len(required_days)).astype(int)
    matched_tracks["missing_required_internal_days"] = matched_tracks["missing_required_internal_days"].fillna(0).astype(int)
    matched_tracks["all_required_sessions_present"] = matched_tracks["all_required_sessions_present"].fillna(False).astype(bool)
    matched_tracks["exactly_one_required_session_missing"] = matched_tracks["exactly_one_required_session_missing"].fillna(False).astype(bool)
    matched_tracks["segmentation_failure"] = (
        matched_tracks["segmentation_qc_status"].astype(str) == "configured"
    ) & (~matched_tracks["segmentation_qc_pass_all_required_days"].eq(True))
    matched_tracks["edge_heavy"] = matched_tracks["n_edge_sessions"].fillna(0).astype(int) > 0
    matched_tracks["review_required"] = matched_tracks["review_required"].fillna(False).astype(bool)
    matched_tracks["review_required"] = matched_tracks["review_required"] | matched_tracks["segmentation_failure"] | matched_tracks["edge_heavy"]
    matched_tracks["review_reasons"] = matched_tracks.apply(
        lambda row: _merge_reasons(
            row.get("review_reasons", ""),
            [
                "segmentation_failure" if bool(row.get("segmentation_failure", False)) else "",
                "edge_heavy" if bool(row.get("edge_heavy", False)) else "",
            ],
        ),
        axis=1,
    )

    total_required = len(required_days)
    complete_required = matched_tracks.loc[
        (matched_tracks["n_required_sessions_present"] >= total_required)
        & (matched_tracks["missing_required_internal_days"] == 0)
    ].copy()
    zero_hit_complete = complete_required.copy()
    cycle_qc = zero_hit_complete.loc[~zero_hit_complete["has_cycle_conflict"].fillna(False).astype(bool)].copy()
    if qc_config.is_configured:
        segmentation_qc = cycle_qc.loc[cycle_qc["segmentation_qc_pass_all_required_days"].fillna(False).astype(bool)].copy()
    else:
        segmentation_qc = cycle_qc.copy()
    one_gap_candidates = matched_tracks.loc[
        (matched_tracks["n_required_sessions_present"] == max(total_required - 1, 0))
        & (matched_tracks["missing_required_internal_days"] == 1)
        & (matched_tracks["n_days_present"].astype(int) >= 2)
    ].copy()
    one_gap_track_set = one_gap_candidates.loc[~one_gap_candidates["has_cycle_conflict"].fillna(False).astype(bool)].copy()

    primary_matching = cycle_qc.loc[cycle_qc["match_policy"].eq("high")].copy() if policy == "high" else cycle_qc.iloc[0:0].copy()
    sensitivity_complete = cycle_qc.loc[cycle_qc["match_policy"].eq("balanced")].copy() if policy == "balanced" else cycle_qc.iloc[0:0].copy()
    if policy == "high":
        primary_full_qc = primary_matching.loc[primary_matching["roi_id"].isin(segmentation_qc["roi_id"])].copy()
    else:
        primary_full_qc = primary_matching.iloc[0:0].copy()

    if policy == "high":
        primary_final = primary_full_qc if not primary_full_qc.empty else segmentation_qc.loc[segmentation_qc["match_policy"].eq("high")].copy()
    else:
        primary_final = segmentation_qc.copy()
    primary_final_strict = primary_final.loc[
        ~primary_final["review_required"].fillna(False).astype(bool)
    ].copy()

    review_flagged = matched_tracks.loc[
        matched_tracks["review_required"].fillna(False).astype(bool)
        | matched_tracks["segmentation_failure"].fillna(False).astype(bool)
        | matched_tracks["edge_heavy"].fillna(False).astype(bool)
    ].copy()

    filter_rows = [
        {"match_policy": policy, "step_order": 0, "step": "all_tracks", "count": int(len(matched_tracks)), "step_status": "applied"},
        {"match_policy": policy, "step_order": 1, "step": "at_least_two_sessions", "count": int(len(matched_tracks.loc[matched_tracks["n_days_present"].astype(int) >= 2])), "step_status": "applied"},
        {"match_policy": policy, "step_order": 2, "step": "complete_required_sessions", "count": int(len(complete_required)), "step_status": "applied"},
        {"match_policy": policy, "step_order": 3, "step": "zero_hit_complete", "count": int(len(zero_hit_complete)), "step_status": "applied"},
        {"match_policy": policy, "step_order": 4, "step": "cycle_qc", "count": int(len(cycle_qc)), "step_status": "applied"},
        {
            "match_policy": policy,
            "step_order": 5,
            "step": "segmentation_qc",
            "count": int(len(segmentation_qc)),
            "step_status": "applied" if qc_config.is_configured else "bypassed_not_configured",
        },
        {"match_policy": policy, "step_order": 6, "step": "primary_final", "count": int(len(primary_final)), "step_status": "applied"},
        {"match_policy": policy, "step_order": 7, "step": "one_internal_gap", "count": int(len(one_gap_track_set)), "step_status": "applied"},
    ]
    filter_counts = pd.DataFrame(filter_rows)
    if not filter_counts.empty:
        starting_count = float(filter_counts.loc[filter_counts["step_order"] == 0, "count"].iloc[0])
        filter_counts["pct_of_start"] = np.where(starting_count > 0, 100.0 * filter_counts["count"].astype(float) / starting_count, 0.0)
        previous_counts = filter_counts["count"].shift(1, fill_value=starting_count).astype(float)
        filter_counts["pct_of_previous"] = np.where(previous_counts > 0, 100.0 * filter_counts["count"].astype(float) / previous_counts, 0.0)
    else:
        filter_counts["pct_of_start"] = []
        filter_counts["pct_of_previous"] = []

    return {
        "raw_table": raw_table,
        "corrected_table": corrected_table,
        "roi_day_table": roi_day_table,
        "complete_table": complete_table,
        "metrics_table": metrics_table,
        "all_metrics_table": all_metrics_table,
        "fit_summary": fit_summary,
        "residual_table": residual_table,
        "residual_summary": residual_summary,
        "geometry_long": geometry_long,
        "track_summary": track_summary,
        "matched_tracks": matched_tracks,
        "filter_counts": filter_counts,
        "primary_matching": primary_matching,
        "primary_full_qc": primary_full_qc,
        "sensitivity_complete": sensitivity_complete,
        "one_gap": one_gap_track_set,
        "review_flagged": review_flagged,
        "complete_track_set": cycle_qc,
        "one_gap_track_set": one_gap_track_set,
        "primary_final": primary_final,
        "primary_final_strict": primary_final_strict,
    }


def _write_summary_markdown(
    output_dir: Path,
    config: DaywiseMatchedPipelineConfig,
    qc_config: SegmentationQCConfig,
    segmentation_qc_status: str,
    filter_counts: pd.DataFrame,
    fit_summary: pd.DataFrame,
    manifest_records: list[SessionRecord],
    primary_matching: pd.DataFrame,
    primary_full_qc: pd.DataFrame,
    sensitivity_complete: pd.DataFrame,
    one_gap_high: pd.DataFrame,
    one_gap_balanced: pd.DataFrame,
    signal_qc_summary: pd.DataFrame,
    policy_status: pd.DataFrame,
    canonical_policy: str,
    primary_final: pd.DataFrame,
    primary_final_strict: pd.DataFrame,
    session_coverage_qc: pd.DataFrame,
    window_selection: dict[str, object],
) -> None:
    summary_lines = [
        "# Daywise Matched ROI Pipeline",
        "",
        "Goal: measure matched ROI clusters across daily Cellpose-SAM masks using",
        "daywise registered image stacks, then apply the same zero-hit and",
        "complete-day filtering used in the registered ROI workflow.",
        "",
        "Key analysis choices:",
        f"- Segmentation QC mode: `{qc_config.mode}`",
        f"- Segmentation QC status: `{segmentation_qc_status}`",
        f"- Dark values: green `{config.green_dark}`, red `{config.red_dark}`; epsilon `{config.epsilon}`",
        "",
        "Sessions:",
    ]
    for record in manifest_records:
        summary_lines.append(
            f"- {record.session_id}: day {record.session_index} ({record.acquisition_date.isoformat()})"
        )
    summary_lines.extend(["", "Filter summary:"])
    for _, row in filter_counts.sort_values(["match_policy", "step_order"]).iterrows():
        summary_lines.append(
            f"- {row['match_policy']} / {row['step']}: `{int(row['count'])}` "
            f"({float(row['pct_of_start']):.1f}% of start)"
        )
    summary_lines.extend(
        [
            "",
            "Policy status:",
        ]
    )
    for _, row in policy_status.iterrows():
        detail = "not requested" if not bool(row["requested"]) else (
            f"evaluated; tracks={int(row['n_tracks'])}, complete={int(row['n_complete_tracks'])}"
        )
        summary_lines.append(f"- {row['policy']}: {detail}")
    summary_lines.extend([
        "",
        f"Canonical final population: `{canonical_policy}`",
        f"- primary_final: `{len(primary_final)}`",
        f"- primary_final_strict (not review_required): `{len(primary_final_strict)}`",
    ])
    if "high" in set(policy_status.loc[policy_status["requested"].eq(True), "policy"]):
        summary_lines.extend([
            "",
            "Primary / sensitivity counts:",
            f"- high complete matching: `{len(primary_matching)}`",
            f"- high complete full QC: `{len(primary_full_qc)}`",
            f"- balanced complete: `{len(sensitivity_complete)}`" if "balanced" in set(policy_status.loc[policy_status["requested"].eq(True), "policy"]) else "- balanced complete: not requested",
            f"- high one-gap sensitivity: `{len(one_gap_high)}`",
            f"- balanced one-gap sensitivity: `{len(one_gap_balanced)}`" if "balanced" in set(policy_status.loc[policy_status["requested"].eq(True), "policy"]) else "- balanced one-gap sensitivity: not requested",
        ])
    if not signal_qc_summary.empty:
        summary_lines.extend(["", "Session signal QC:"])
        for _, row in signal_qc_summary.sort_values("session_index").iterrows():
            summary_lines.append(
                f"- {row['session_id']}: `{int(row['n_ratio_valid'])} / {int(row['n_native_rois'])}` ratio-valid native ROIs"
            )
    if not fit_summary.empty:
        summary_lines.extend(["", "Green-vs-red fit summary:"])
        for _, row in fit_summary.sort_values("day").iterrows():
            if row.get("fit_status") == "valid":
                detail = f"slope `{row['slope']:.3f}`, intercept `{row['intercept']:.1f}`, R² `{row['r_squared']:.3f}`"
            else:
                detail = f"fit unavailable ({row.get('fit_reason') or row.get('fit_status')})"
            summary_lines.append(f"- day {int(row['day'])}: {detail}")
    summary_lines.extend(["", "Session coverage and fit QC:"])
    for _, row in session_coverage_qc.sort_values("session_index").iterrows():
        if bool(row["required"]):
            coverage_counts = (
                f"native ROIs={int(row['n_native_rois'])}, native signal-valid={int(row['n_native_signal_valid'])}, "
                f"tracked observed={int(row['n_tracked_observed'])}, full-manifest complete="
                f"{int(row['n_complete_full_manifest'])}"
            )
        else:
            coverage_counts = "not required for fit/extraction population"
        summary_lines.append(
            f"- {row['session_id']} (session {int(row['session_index'])}): {coverage_counts}; "
            f"native fit={row['native_fit_status']}, "
            f"sensitivity fit={row['sensitivity_fit_status']}"
            + (f" ({row['reason']})" if row["reason"] else "")
        )
    summary_lines.extend([
        "", "Longest supported contiguous window:",
        f"- Status: `{window_selection['status']}`",
        f"- Sessions: `{', '.join(window_selection.get('window_session_ids', [])) or 'none'}`",
        f"- Complete tracked ROIs: `{int(window_selection.get('n_complete_tracks', 0))}`",
    ])
    (output_dir / "SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")


def _write_table(task: tuple[Path, pd.DataFrame]) -> None:
    path, table = task
    table.to_csv(path, index=False)


def run_daywise_matched_roi_pipeline(config: DaywiseMatchedPipelineConfig, *, workers: int = 1) -> Path:
    """Run extraction; ``workers`` processes measure sessions and write tables.

    Results do not depend on ``workers``.
    """

    pipeline_start_seconds = time.perf_counter()
    stage_durations_seconds: dict[str, float] = {}
    run_started_utc = datetime.now(timezone.utc).isoformat()

    resolve_dataset_dir(config.dataset)
    match_dir = Path(config.match_dir).resolve()
    if not match_dir.exists():
        raise FileNotFoundError(f"match_dir was not found: {match_dir}")

    manifest_records = load_session_manifest(config.manifest)
    validate_manifest_for_intensity(manifest_records)
    required_manifest_records = [record for record in manifest_records if record.required]
    required_days = [int(record.session_index) for record in required_manifest_records]
    match_paths = _load_match_dir(match_dir)

    if not session_manifest_matches(match_paths["session_manifest_resolved"], manifest_records):
        raise ValueError("The resolved manifest in match_dir does not match the provided manifest.")

    # Hashed before measuring: a file replaced meanwhile then no longer matches on resume.
    input_sha256 = hash_session_inputs(manifest_records, workers)
    changed_masks = _masks_changed_since_matching(match_paths["run_log"], input_sha256)
    if changed_masks:
        raise ValueError(
            f"The masks of {', '.join(changed_masks)} changed after matching, so the matched labels "
            "no longer describe them. Run the matching again first."
        )

    output_root = Path(config.output_root).expanduser().resolve() if config.output_root else get_dataset_analysis_dir(config.dataset)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / f"daywise_matched_roi_pipeline_{match_dir.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    print(
        f"[{format_duration_seconds(0.0)}] Pipeline start | dataset={config.dataset} | "
        f"manifest={config.manifest} | match_dir={match_dir.name}",
        flush=True,
    )
    print(f"[{format_duration_seconds(0.0)}] Output directory: {output_dir}", flush=True)

    resolved_manifest = _manifest_dataframe(manifest_records)
    resolved_manifest.to_csv(output_dir / "session_manifest_resolved.csv", index=False)

    roi_features = pd.read_csv(match_paths["roi_features"])
    if "session_id" in roi_features.columns:
        roi_features["session_id"] = roi_features["session_id"].astype(str)
    requested_policies = resolve_requested_policies(config.policies, match_dir)
    policy_inputs: dict[str, pd.DataFrame] = {}
    for policy in requested_policies:
        tracks_path = match_paths.get(f"tracks_{policy}")
        if tracks_path is None:
            raise FileNotFoundError(f"Requested policy {policy!r} is not available in {match_dir}.")
        policy_inputs[policy] = pd.read_csv(tracks_path)

    qc_config = config.segmentation_qc()
    trajectory_config = config.trajectory_eligibility()

    measurements = measure_sessions(manifest_records, workers)
    session_population = extract_session_population(
        required_manifest_records,
        measurements=measurements,
        green_dark=config.green_dark,
        red_dark=config.red_dark,
        epsilon=config.epsilon,
    )
    fit_summary = fit_session_population(session_population, records=required_manifest_records)
    signal_qc_summary = summarize_signal_qc(session_population, records=required_manifest_records)

    policy_results: dict[str, dict[str, Any]] = {}
    for policy in requested_policies:
        stage_start_seconds = log_stage_start(
            stage_label=f"Extract matched intensities for {policy}",
            pipeline_start_seconds=pipeline_start_seconds,
        )
        policy_result = _policy_analysis(
            policy=policy,
            tracks_table=policy_inputs[policy],
            records=manifest_records,
            roi_features=roi_features,
            green_dark=config.green_dark,
            red_dark=config.red_dark,
            epsilon=config.epsilon,
            required_days=required_days,
            qc_config=qc_config,
            measurements=measurements,
        )
        policy_results[policy] = policy_result
        log_stage_end(
            stage_label=f"Extract matched intensities for {policy}",
            pipeline_start_seconds=pipeline_start_seconds,
            stage_start_seconds=stage_start_seconds,
            stage_durations_seconds=stage_durations_seconds,
            stage_key=f"{policy}_analysis",
            detail=f"{len(policy_result['complete_table'])} complete ROI/day rows",
        )

    def _concat(policy_key: str) -> pd.DataFrame:
        tables = [policy_results[policy][policy_key] for policy in requested_policies if policy in policy_results]
        if not tables:
            return pd.DataFrame()
        return pd.concat(tables, ignore_index=True)

    raw_table = _concat("raw_table")
    corrected_table = _concat("corrected_table")
    roi_day_table = _concat("roi_day_table")
    complete_table = _concat("complete_table")
    metrics_table = _concat("metrics_table")
    all_metrics_table = _concat("all_metrics_table")
    sensitivity_fit_summary = _concat("fit_summary")
    fit_metadata = fit_summary[["day", "session_index", "session_id", "acquisition_date", "elapsed_days"]].drop_duplicates("day")
    sensitivity_fit_summary = sensitivity_fit_summary.merge(
        fit_metadata, on="day", how="left", validate="many_to_one"
    )
    sensitivity_residual_table = _concat("residual_table")
    geometry_long = _concat("geometry_long")
    matched_tracks = _concat("matched_tracks")
    filter_counts = _concat("filter_counts")
    primary_matching = _concat("primary_matching")
    primary_full_qc = _concat("primary_full_qc")
    sensitivity_complete = _concat("sensitivity_complete")
    one_gap_high = policy_results.get("high", {}).get("one_gap", pd.DataFrame())
    one_gap_balanced = policy_results.get("balanced", {}).get("one_gap", pd.DataFrame())
    review_flagged = _concat("review_flagged")

    policy_status_rows = []
    for policy in SUPPORTED_MATCH_POLICIES:
        if policy not in policy_results:
            policy_status_rows.append({
                "policy": policy,
                "requested": False,
                "status": "not_requested",
                "n_tracks": pd.NA,
                "n_complete_tracks": pd.NA,
                "n_cycle_qc_tracks": pd.NA,
                "n_primary_final_tracks": pd.NA,
            })
            continue
        result = policy_results[policy]
        n_tracks = len(result["matched_tracks"])
        n_complete_tracks = int(result["complete_table"]["roi_id"].nunique()) if not result["complete_table"].empty else 0
        policy_status_rows.append({
            "policy": policy,
            "requested": True,
            "status": "evaluated" if n_tracks else "evaluated_zero",
            "n_tracks": n_tracks,
            "n_complete_tracks": n_complete_tracks,
            "n_cycle_qc_tracks": len(result["complete_track_set"]),
            "n_primary_final_tracks": len(result["primary_final"]),
        })
    policy_status = pd.DataFrame(policy_status_rows)
    canonical_policy = next(
        (policy for policy in ("graph", "high", "balanced") if policy in policy_results),
        requested_policies[0],
    )
    canonical_result = policy_results[canonical_policy]
    primary_final = canonical_result["primary_final"].copy()
    primary_final_strict = canonical_result["primary_final_strict"].copy()

    def _canonical_metrics(track_table: pd.DataFrame) -> pd.DataFrame:
        if metrics_table.empty or track_table.empty:
            return metrics_table.iloc[0:0].copy()
        track_ids = set(track_table["track_uid"].astype(str))
        return metrics_table.loc[
            metrics_table["match_policy"].astype(str).eq(canonical_policy)
            & metrics_table["track_uid"].astype(str).isin(track_ids)
        ].copy()

    primary_final_metrics = _canonical_metrics(primary_final)
    primary_final_strict_metrics = _canonical_metrics(primary_final_strict)

    residual_all_observed = pd.concat(
        [compute_green_red_fit_residuals(policy_results[policy]["all_metrics_table"], fit_summary, baseline_day=min(required_days), allow_missing_fits=True) for policy in requested_policies],
        ignore_index=True,
    )
    complete_ids = complete_table[["match_policy", "roi_id", "day"]].drop_duplicates()
    residual_table = residual_all_observed.merge(
        complete_ids, on=["match_policy", "roi_id", "day"], how="inner", validate="one_to_one"
    )
    # ROI numbers repeat between policies, so each summary row names its policy and track.
    residual_summary = pd.concat(
        [
            summarize_residual_sign_changes(group).merge(
                group[["roi_id", "track_uid", "cluster_id", "match_policy"]].drop_duplicates(),
                on="roi_id", how="left", validate="one_to_one",
            )
            for _, group in residual_table.groupby("match_policy", sort=False)
        ],
        ignore_index=True,
    ) if not residual_table.empty else pd.DataFrame()
    primary_final_residuals = residual_table.loc[
        residual_table["track_uid"].astype(str).isin(set(primary_final["track_uid"].astype(str)))
        & residual_table["match_policy"].astype(str).eq(canonical_policy)
    ].copy() if not residual_table.empty and not primary_final.empty else residual_table.iloc[0:0].copy()

    def _sort_if_present(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        if table.empty:
            return table
        existing_columns = [column for column in columns if column in table.columns]
        if not existing_columns:
            return table.reset_index(drop=True)
        return table.sort_values(existing_columns).reset_index(drop=True)

    raw_table = _sort_if_present(raw_table, ["match_policy", "roi_id", "day", "channel"])
    corrected_table = _sort_if_present(corrected_table, ["match_policy", "roi_id", "day", "channel"])
    roi_day_table = _sort_if_present(roi_day_table, ["match_policy", "roi_id", "day"])
    complete_table = _sort_if_present(complete_table, ["match_policy", "roi_id", "day"])
    metrics_table = _sort_if_present(metrics_table, ["match_policy", "roi_id", "day", "channel"])
    fit_summary = _sort_if_present(fit_summary, ["day"])
    sensitivity_fit_summary = _sort_if_present(sensitivity_fit_summary, ["match_policy", "day"])
    residual_table = _sort_if_present(residual_table, ["match_policy", "roi_id", "day", "channel"])
    residual_summary = _sort_if_present(residual_summary, ["match_policy", "roi_id"])
    geometry_long = _sort_if_present(geometry_long, ["match_policy", "track_uid", "session_index"])
    matched_tracks = _sort_if_present(matched_tracks, ["match_policy", "cluster_id"])
    filter_counts = _sort_if_present(filter_counts, ["match_policy", "step_order"])
    primary_matching = _sort_if_present(primary_matching, ["match_policy", "cluster_id"])
    primary_full_qc = _sort_if_present(primary_full_qc, ["match_policy", "cluster_id"])
    sensitivity_complete = _sort_if_present(sensitivity_complete, ["match_policy", "cluster_id"])
    one_gap_high = _sort_if_present(one_gap_high, ["match_policy", "cluster_id"])
    one_gap_balanced = _sort_if_present(one_gap_balanced, ["match_policy", "cluster_id"])
    review_flagged = _sort_if_present(review_flagged, ["match_policy", "cluster_id"])
    primary_final = _sort_if_present(primary_final, ["match_policy", "cluster_id"])
    primary_final_strict = _sort_if_present(primary_final_strict, ["match_policy", "cluster_id"])
    primary_final_metrics = _sort_if_present(primary_final_metrics, ["match_policy", "roi_id", "day"])
    primary_final_strict_metrics = _sort_if_present(primary_final_strict_metrics, ["match_policy", "roi_id", "day"])
    primary_final_residuals = _sort_if_present(primary_final_residuals, ["match_policy", "roi_id", "day", "channel"])

    geometry_flags = geometry_long.reindex(columns=["match_policy", "roi_id", "session_index", "geometry_qc_pass"]).drop_duplicates()
    trajectory_observations = residual_all_observed.merge(
        geometry_flags, on=["match_policy", "roi_id", "session_index"], how="left", validate="one_to_one"
    )
    trajectory_eligibility, eligible_observations = build_trajectory_eligibility(
        trajectory_observations,
        matched_tracks,
        [str(record.session_id) for record in required_manifest_records],
        trajectory_config,
    )
    matrices = build_trajectory_matrices(
        eligible_observations,
        [str(record.session_id) for record in required_manifest_records],
    )

    canonical_all_metrics = canonical_result["all_metrics_table"].copy()
    window_selection, window_ranking, window_metrics = select_longest_supported_window(
        canonical_all_metrics,
        session_population,
        required_manifest_records,
    )
    if not window_metrics.empty:
        window_metrics = window_metrics.merge(
            residual_all_observed.loc[
                residual_all_observed["match_policy"].astype(str).eq(canonical_policy),
                ["match_policy", "roi_id", "day", "fit_status", "fit_reason", "green_fit_residual", "green_fit_signed_distance"],
            ],
            on=["match_policy", "roi_id", "day"],
            how="left",
            validate="one_to_one",
        )
        window_track_uids = set(window_metrics["track_uid"].astype(str))
        window_tracks = canonical_result["matched_tracks"].loc[
            canonical_result["matched_tracks"]["track_uid"].astype(str).isin(window_track_uids)
        ].copy()
    else:
        window_tracks = canonical_result["matched_tracks"].iloc[0:0].copy()
    if not window_ranking.empty:
        window_ranking["day_fit_statuses"] = window_ranking["day_fit_statuses"].map(
            lambda value: json.dumps(value, sort_keys=True)
        )

    signal_qc_by_day = signal_qc_summary.set_index("session_index", drop=False)
    native_fit_by_day = fit_summary.set_index("session_index", drop=False)
    sensitivity_fit_by_day = sensitivity_fit_summary.loc[
        sensitivity_fit_summary["match_policy"].astype(str).eq(canonical_policy)
    ].set_index("session_index", drop=False)
    canonical_metrics_by_day = {
        int(day): group for day, group in canonical_all_metrics.groupby("session_index", sort=False)
    } if not canonical_all_metrics.empty else {}
    canonical_complete = canonical_result["complete_table"]
    coverage_rows = []
    for record in manifest_records:
        day = int(record.session_index)
        is_required = bool(record.required)
        native_row = signal_qc_by_day.loc[day] if is_required and day in signal_qc_by_day.index else None
        native_fit_row = native_fit_by_day.loc[day] if is_required and day in native_fit_by_day.index else None
        sensitivity_row = sensitivity_fit_by_day.loc[day] if is_required and day in sensitivity_fit_by_day.index else None
        day_metrics = canonical_metrics_by_day.get(day, canonical_all_metrics.iloc[0:0])
        complete_day = canonical_complete.loc[canonical_complete["day"].eq(day)] if not canonical_complete.empty else canonical_complete
        geometry_day = geometry_long.loc[
            geometry_long["match_policy"].astype(str).eq(canonical_policy)
            & geometry_long["session_index"].eq(day)
        ] if not geometry_long.empty else geometry_long
        geometry_pass = int(geometry_day["geometry_qc_pass"].eq(True).sum()) if "geometry_qc_pass" in geometry_day else 0
        geometry_fail = int(geometry_day["geometry_qc_pass"].eq(False).sum()) if "geometry_qc_pass" in geometry_day else 0
        geometry_unassessed = int(geometry_day["geometry_qc_pass"].isna().sum()) if "geometry_qc_pass" in geometry_day else int(len(geometry_day))
        native_status = str(native_fit_row["fit_status"]) if native_fit_row is not None else "not_run"
        native_reason = str(native_fit_row["fit_reason"] or "") if native_fit_row is not None else "session_not_required"
        sensitivity_status = str(sensitivity_row["fit_status"]) if sensitivity_row is not None else "not_run"
        sensitivity_reason = str(sensitivity_row["fit_reason"] or "") if sensitivity_row is not None else "session_not_required"
        reasons = []
        if not is_required:
            reasons.append("session_not_required")
        if is_required and native_status != "valid":
            reasons.append(f"native_fit:{native_reason or native_status}")
        if is_required and sensitivity_status != "valid":
            reasons.append(f"sensitivity_fit:{sensitivity_reason or sensitivity_status}")
        coverage_rows.append({
            "session_index": day, "session_id": str(record.session_id),
            "acquisition_date": record.acquisition_date.isoformat(),
            "required": is_required,
            "n_native_rois": int(native_row["n_native_rois"]) if native_row is not None else np.nan,
            "n_native_signal_valid": int(native_row["n_ratio_valid"]) if native_row is not None else np.nan,
            "n_native_fit_eligible": int(native_row["n_fit_population"]) if native_row is not None else np.nan,
            "n_tracked_observed": int(day_metrics["track_uid"].nunique()) if not day_metrics.empty else 0,
            "n_tracked_signal_valid": int(day_metrics.loc[day_metrics["ratio_qc_pass"].eq(True), "track_uid"].nunique()) if not day_metrics.empty else 0,
            "n_complete_full_manifest": int(complete_day["roi_id"].nunique()) if not complete_day.empty else 0,
            "native_fit_status": native_status, "native_fit_reason": native_reason,
            "sensitivity_fit_status": sensitivity_status, "sensitivity_fit_reason": sensitivity_reason,
            "n_geometry_qc_pass": geometry_pass, "n_geometry_qc_fail": geometry_fail,
            "n_geometry_qc_unassessed": geometry_unassessed,
            "reason": ";".join(reasons),
        })
    session_coverage_qc = pd.DataFrame(coverage_rows)

    (output_dir / "longest_supported_window.json").write_text(
        json.dumps(window_selection, indent=2, sort_keys=True), encoding="utf-8",
    )
    output_tables: dict[str, pd.DataFrame] = {
        "matched_roi_intensity_results_raw.csv": raw_table,
        "matched_roi_intensity_results_dark_corrected.csv": corrected_table,
        "matched_roi_geometry_qc_long.csv": geometry_long,
        "matched_track_qc_summary.csv": matched_tracks,
        "matched_roi_day_table_all.csv": roi_day_table,
        "matched_roi_day_table_complete.csv": complete_table,
        "matched_roi_log_ratio_metrics_all_observed.csv": all_metrics_table,
        "matched_roi_log_ratio_metrics_complete.csv": metrics_table,
        "matched_session_population_roi_metrics.csv": session_population,
        "matched_session_population_signal_qc_summary.csv": signal_qc_summary,
        "matched_daywise_green_red_linear_fit_summary.csv": fit_summary,
        "session_coverage_fit_qc.csv": session_coverage_qc,
        "longest_supported_window_ranking.csv": window_ranking,
        "matched_roi_tracks_longest_supported_window.csv": window_tracks,
        "matched_roi_metrics_longest_supported_window.csv": window_metrics,
        "matched_daywise_green_red_linear_fit_summary_complete_track_sensitivity.csv": sensitivity_fit_summary,
        "matched_roi_metrics_with_complete_track_fit_residuals_sensitivity.csv": sensitivity_residual_table,
        "matched_roi_metrics_with_session_normalized_residuals_all_observed.csv": residual_all_observed,
        "matched_roi_metrics_with_green_red_fit_residuals.csv": residual_table,
        "matched_roi_residual_sign_change_summary.csv": residual_summary,
        "review_flagged_tracks.csv": review_flagged,
        "filter_step_counts_with_percentages.csv": filter_counts,
        "policy_status.csv": policy_status,
        "primary_final_tracks.csv": primary_final,
        "primary_final_strict_tracks.csv": primary_final_strict,
        "matched_roi_metrics_primary_final.csv": primary_final_metrics,
        "matched_roi_metrics_primary_final_strict.csv": primary_final_strict_metrics,
        "matched_roi_metrics_primary_final_with_green_red_fit_residuals.csv": primary_final_residuals,
        "matched_roi_trajectory_eligibility.csv": trajectory_eligibility,
        "matched_roi_trajectory_observations_eligible.csv": eligible_observations,
    }
    if "high" in requested_policies:
        output_tables.update({
            "primary_high_complete_matching.csv": primary_matching,
            "primary_high_complete_full_qc.csv": primary_full_qc,
            "sensitivity_high_one_internal_gap.csv": one_gap_high,
        })
    if "balanced" in requested_policies:
        output_tables.update({
            "sensitivity_balanced_complete.csv": sensitivity_complete,
            "sensitivity_balanced_one_internal_gap.csv": one_gap_balanced,
        })
    matrix_files = {
        "raw": "matched_roi_trajectory_signed_distance_matrix.csv",
        "mask": "matched_roi_trajectory_observation_mask.csv",
        "missingness": "matched_roi_trajectory_missingness_by_session.csv",
        "centered": "matched_roi_trajectory_signed_distance_matrix_centered_with_nan.csv",
        "centering": "matched_roi_trajectory_centering_summary.csv",
        "complete_raw": "matched_roi_pca_complete_case_raw.csv",
        "complete_centered": "matched_roi_pca_complete_case_centered.csv",
        "complete_centering": "matched_roi_pca_complete_case_centering_summary.csv",
    }
    for key, filename in matrix_files.items():
        output_tables[filename] = matrices[key]
    # Largest first, so that one big table does not start last and hold everything up.
    run_tasks(
        _write_table,
        sorted(((output_dir / name, table) for name, table in output_tables.items()), key=lambda item: -item[1].size),
        workers,
    )

    warnings: list[str] = []
    if not qc_config.is_configured:
        warnings.append("segmentation_qc_not_configured")
    for _, row in session_coverage_qc.iterrows():
        if bool(row["required"]) and row["native_fit_status"] != "valid":
            warnings.append(
                f"session_{int(row['session_index'])}_native_normalization_fit_unavailable:{row['native_fit_reason'] or row['native_fit_status']}"
            )
        if bool(row["required"]) and row["sensitivity_fit_status"] != "valid":
            warnings.append(
                f"session_{int(row['session_index'])}_complete_track_sensitivity_fit_unavailable:{row['sensitivity_fit_reason'] or row['sensitivity_fit_status']}"
            )
    if window_selection["status"] == "no_supported_window":
        warnings.append("no_supported_contiguous_window_with_two_complete_fit_eligible_tracks")

    segmentation_counts = filter_counts.loc[
        filter_counts["step"].eq("segmentation_qc"), "count"
    ]
    cycle_counts = filter_counts.loc[filter_counts["step"].eq("cycle_qc"), "count"]
    if not qc_config.is_configured:
        segmentation_qc_status = "not_configured_bypassed"
    elif not segmentation_counts.empty and segmentation_counts.eq(0).all():
        segmentation_qc_status = (
            "configured_no_upstream_eligible_tracks"
            if not cycle_counts.empty and cycle_counts.eq(0).all()
            else "configured_no_tracks_passed"
        )
    else:
        segmentation_qc_status = "configured_and_applied"

    output_paths = {
        "session_manifest_resolved": str(output_dir / "session_manifest_resolved.csv"),
        "matched_roi_intensity_results_raw": str(output_dir / "matched_roi_intensity_results_raw.csv"),
        "matched_roi_intensity_results_dark_corrected": str(output_dir / "matched_roi_intensity_results_dark_corrected.csv"),
        "matched_roi_geometry_qc_long": str(output_dir / "matched_roi_geometry_qc_long.csv"),
        "matched_track_qc_summary": str(output_dir / "matched_track_qc_summary.csv"),
        "matched_roi_day_table_all": str(output_dir / "matched_roi_day_table_all.csv"),
        "matched_roi_day_table_complete": str(output_dir / "matched_roi_day_table_complete.csv"),
        "matched_roi_log_ratio_metrics_complete": str(output_dir / "matched_roi_log_ratio_metrics_complete.csv"),
        "matched_daywise_green_red_linear_fit_summary": str(output_dir / "matched_daywise_green_red_linear_fit_summary.csv"),
        "session_coverage_fit_qc": str(output_dir / "session_coverage_fit_qc.csv"),
        "longest_supported_window": str(output_dir / "longest_supported_window.json"),
        "longest_supported_window_ranking": str(output_dir / "longest_supported_window_ranking.csv"),
        "matched_roi_tracks_longest_supported_window": str(output_dir / "matched_roi_tracks_longest_supported_window.csv"),
        "matched_roi_metrics_longest_supported_window": str(output_dir / "matched_roi_metrics_longest_supported_window.csv"),
        "matched_roi_metrics_with_green_red_fit_residuals": str(output_dir / "matched_roi_metrics_with_green_red_fit_residuals.csv"),
        "matched_roi_residual_sign_change_summary": str(output_dir / "matched_roi_residual_sign_change_summary.csv"),
        "policy_status": str(output_dir / "policy_status.csv"),
        "primary_final_tracks": str(output_dir / "primary_final_tracks.csv"),
        "primary_final_strict_tracks": str(output_dir / "primary_final_strict_tracks.csv"),
        "matched_roi_metrics_primary_final": str(output_dir / "matched_roi_metrics_primary_final.csv"),
        "matched_roi_metrics_primary_final_strict": str(output_dir / "matched_roi_metrics_primary_final_strict.csv"),
        "matched_roi_metrics_primary_final_with_green_red_fit_residuals": str(output_dir / "matched_roi_metrics_primary_final_with_green_red_fit_residuals.csv"),
        "review_flagged_tracks": str(output_dir / "review_flagged_tracks.csv"),
        "filter_step_counts_with_percentages": str(output_dir / "filter_step_counts_with_percentages.csv"),
    }
    if "high" in requested_policies:
        output_paths.update({
            "primary_high_complete_matching": str(output_dir / "primary_high_complete_matching.csv"),
            "primary_high_complete_full_qc": str(output_dir / "primary_high_complete_full_qc.csv"),
            "sensitivity_high_one_internal_gap": str(output_dir / "sensitivity_high_one_internal_gap.csv"),
        })
    if "balanced" in requested_policies:
        output_paths.update({
            "sensitivity_balanced_complete": str(output_dir / "sensitivity_balanced_complete.csv"),
            "sensitivity_balanced_one_internal_gap": str(output_dir / "sensitivity_balanced_one_internal_gap.csv"),
        })
    for filename in [
        "matched_session_population_roi_metrics.csv", "matched_session_population_signal_qc_summary.csv",
        "matched_daywise_green_red_linear_fit_summary_complete_track_sensitivity.csv",
        "matched_roi_metrics_with_complete_track_fit_residuals_sensitivity.csv",
        "matched_roi_metrics_with_session_normalized_residuals_all_observed.csv",
        "matched_roi_log_ratio_metrics_all_observed.csv", "matched_roi_trajectory_eligibility.csv",
        "matched_roi_trajectory_observations_eligible.csv", *matrix_files.values(),
    ]:
        output_paths[Path(filename).stem] = str(output_dir / filename)
    if "high" in requested_policies:
        output_paths["primary_high_complete_full_qc_status"] = "configured" if qc_config.is_configured else "not_configured"

    row_counts = {
        "matched_roi_intensity_results_raw": int(len(raw_table)),
        "matched_roi_intensity_results_dark_corrected": int(len(corrected_table)),
        "matched_roi_geometry_qc_long": int(len(geometry_long)),
        "matched_track_qc_summary": int(len(matched_tracks)),
        "matched_roi_day_table_all": int(len(roi_day_table)),
        "matched_roi_day_table_complete": int(len(complete_table)),
        "matched_roi_log_ratio_metrics_all_observed": int(len(all_metrics_table)),
        "matched_roi_log_ratio_metrics_complete": int(len(metrics_table)),
        "matched_daywise_green_red_linear_fit_summary": int(len(fit_summary)),
        "session_coverage_fit_qc": int(len(session_coverage_qc)),
        "longest_supported_window_ranking": int(len(window_ranking)),
        "matched_roi_tracks_longest_supported_window": int(len(window_tracks)),
        "matched_roi_metrics_longest_supported_window": int(len(window_metrics)),
        "matched_daywise_green_red_linear_fit_summary_complete_track_sensitivity": int(len(sensitivity_fit_summary)),
        "matched_roi_metrics_with_green_red_fit_residuals": int(len(residual_table)),
        "matched_roi_residual_sign_change_summary": int(len(residual_summary)),
        "review_flagged_tracks": int(len(review_flagged)),
        "filter_step_counts_with_percentages": int(len(filter_counts)),
        "policy_status": int(len(policy_status)),
        "primary_final_tracks": int(len(primary_final)),
        "primary_final_strict_tracks": int(len(primary_final_strict)),
        "matched_roi_metrics_primary_final": int(len(primary_final_metrics)),
        "matched_roi_metrics_primary_final_strict": int(len(primary_final_strict_metrics)),
        "matched_roi_metrics_primary_final_with_green_red_fit_residuals": int(len(primary_final_residuals)),
        **{Path(filename).stem: int(len(matrices[key])) for key, filename in matrix_files.items()},
        "matched_session_population_roi_metrics": int(len(session_population)),
        "matched_session_population_signal_qc_summary": int(len(signal_qc_summary)),
        "matched_roi_metrics_with_complete_track_fit_residuals_sensitivity": int(len(sensitivity_residual_table)),
        "matched_roi_metrics_with_session_normalized_residuals_all_observed": int(len(residual_all_observed)),
        "matched_roi_trajectory_eligibility": int(len(trajectory_eligibility)),
        "matched_roi_trajectory_observations_eligible": int(len(eligible_observations)),
    }
    if "high" in requested_policies:
        row_counts.update({
            "primary_high_complete_matching": int(len(primary_matching)),
            "primary_high_complete_full_qc": int(len(primary_full_qc)),
            "sensitivity_high_one_internal_gap": int(len(one_gap_high)),
        })
    if "balanced" in requested_policies:
        row_counts.update({
            "sensitivity_balanced_complete": int(len(sensitivity_complete)),
            "sensitivity_balanced_one_internal_gap": int(len(one_gap_balanced)),
        })

    total_duration_seconds = time.perf_counter() - pipeline_start_seconds
    run_finished_utc = datetime.now(timezone.utc).isoformat()
    run_log_payload = {
        "analysis_version": ANALYSIS_VERSION,
        "run_started_utc": run_started_utc,
        "run_finished_utc": run_finished_utc,
        "config": asdict(config),
        "segmentation_qc_config": asdict(qc_config),
        "segmentation_qc_status": segmentation_qc_status,
        "normalization": {"population": FIT_POPULATION_NAME, "regression": "OLS_with_intercept", "fit_population_rule": fit_summary["fit_population_rule"].iloc[0] if not fit_summary.empty and "fit_population_rule" in fit_summary.columns else None, "signal_validity_rule": "corrected_green_gt_0_and_corrected_red_gt_0", "epsilon": config.epsilon, "green_dark": config.green_dark, "red_dark": config.red_dark, "missing_fit_semantics": "unestimable session coefficients and normalized residuals remain NaN; status/reason are recorded in fit and coverage tables"},
        "canonical_population": {"policy": canonical_policy, "n_primary_final_tracks": int(len(primary_final)), "n_primary_final_strict_tracks": int(len(primary_final_strict))},
        "longest_supported_window": window_selection,
        "session_coverage_fit_qc": session_coverage_qc.to_dict("records"),
        "policy_status": policy_status.to_dict("records"),
        "trajectory_eligibility": asdict(trajectory_config),
        "pca_preparation": {"feature": "green_fit_signed_distance", "missing_values": "preserved_as_nan", "imputation": "none", "scaling": "none", "centered_complete_case": True},
        "manifest_path": str(config.manifest),
        "match_dir": str(match_dir),
        "manifest_sha256": _sha256_file(Path(config.manifest).resolve()),
        "input_sha256": input_sha256,
        "match_run_log_sha256": _sha256_file(match_paths["run_log"]),
        "match_roi_features_sha256": _sha256_file(match_paths["roi_features"]),
        "match_tracks_sha256": {
            policy: _sha256_file(match_paths[f"tracks_{policy}"]) for policy in requested_policies
        },
        "package_versions": _package_versions(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "warnings": warnings,
        "stage_durations_seconds": stage_durations_seconds,
        "total_duration_seconds": float(total_duration_seconds),
        "total_duration_hms": format_duration_seconds(total_duration_seconds),
        "row_counts": row_counts,
        "output_paths": output_paths,
        "output_tables": ["session_manifest_resolved.csv", *output_tables],
    }
    (output_dir / "run_log.json").write_text(json.dumps(run_log_payload, indent=2, sort_keys=True), encoding="utf-8")

    _write_summary_markdown(
        output_dir=output_dir,
        config=config,
        qc_config=qc_config,
        segmentation_qc_status=segmentation_qc_status,
        filter_counts=filter_counts,
        fit_summary=fit_summary,
        manifest_records=manifest_records,
        primary_matching=primary_matching,
        primary_full_qc=primary_full_qc,
        sensitivity_complete=sensitivity_complete,
        one_gap_high=one_gap_high,
        one_gap_balanced=one_gap_balanced,
        signal_qc_summary=signal_qc_summary,
        policy_status=policy_status,
        canonical_policy=canonical_policy,
        primary_final=primary_final,
        primary_final_strict=primary_final_strict,
        session_coverage_qc=session_coverage_qc,
        window_selection=window_selection,
    )

    print(f"[{format_duration_seconds(total_duration_seconds)}] Pipeline completed", flush=True)
    print(f"output_dir={output_dir}", flush=True)
    return output_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_selector(parser)
    parser.add_argument("--manifest", default=None, help="Manifest CSV used for matching and extraction.")
    parser.add_argument("--match-dir", required=True, help="Output directory from matching/run_daywise_roi_matching.py.")
    parser.add_argument("--policies", nargs="+", default=["high", "balanced"], help="Policies to analyze.")
    parser.add_argument("--green-dark", type=float, default=319.0, help="Green-channel dark offset.")
    parser.add_argument("--red-dark", type=float, default=534.0, help="Red-channel dark offset.")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Positive offset used for log-ratio metrics.")
    parser.add_argument("--segmentation-qc-mode", default="all_required", choices=["all_required", "fraction"])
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    context=resolve_selection(dataset=args.dataset,project_config=args.project_config,mouse_id=args.mouse_id,laser_nm=args.laser_nm)
    if context.mode == "project":
        if args.manifest is not None: raise ValueError("Project mode selects its validated manifest automatically; do not pass --manifest.")
        args.dataset=str(context.dataset_dir); args.manifest=str(ready_manifest_path(context)); args.output_root=str(context.analysis_dir)
    else:
        if not args.manifest: raise ValueError("Legacy mode requires explicit --manifest.")
        args.output_root=None
    config = DaywiseMatchedPipelineConfig(
        dataset=args.dataset,
        manifest=args.manifest,
        match_dir=args.match_dir,
        output_root=args.output_root,
        policies=tuple(args.policies),
        green_dark=args.green_dark,
        red_dark=args.red_dark,
        epsilon=args.epsilon,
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
    )
    return run_daywise_matched_roi_pipeline(config)


if __name__ == "__main__":
    main()
