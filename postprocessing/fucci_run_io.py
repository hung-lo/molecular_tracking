"""Safe IO helpers for explicit Fucci master-run postprocessing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePath
import shutil
from typing import Any

import pandas as pd


MIN_EXTRACTION_VERSION = (0, 3, 1)
# Names the ROIs behind the extraction's own OLS fit: every signal-valid ROI, and since
# analysis version 0.3.2 without extreme green outliers. The Fucci tools do their own fit
# from the native table, which holds every ROI either way, so both names are fine here.
ACCEPTED_FIT_POPULATIONS = ("all_valid_session_rois", "fit_clean_signal_valid_session_rois")
SESSION_POPULATION_NAME = "matched_session_population_roi_metrics.csv"
MATCHED_OBSERVATIONS_NAME = "matched_roi_log_ratio_metrics_all_observed.csv"
GEOMETRY_NAME = "matched_roi_geometry_qc_long.csv"
TRACK_SUMMARY_NAME = "matched_track_qc_summary.csv"
SESSION_MANIFEST_NAME = "session_manifest_resolved.csv"


@dataclass(frozen=True)
class FucciMasterRunInputs:
    run_dir: Path
    extraction_dir: Path
    run_manifest_path: Path
    extraction_run_log_path: Path
    session_population_path: Path
    matched_observations_path: Path | None
    geometry_path: Path | None
    track_summary_path: Path | None
    mouse_id: str
    laser_nm: int | None
    session_ids: tuple[str, ...]
    optional_session_ids: tuple[str, ...]
    run_manifest: dict[str, Any]
    extraction_run_log: dict[str, Any]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_session_table(path: str | Path) -> pd.DataFrame:
    """Read a table with its session IDs as text, so that ``20260511`` does not become a number."""

    return pd.read_csv(path, dtype={"session_id": str})


@contextmanager
def staged_output(output: Path) -> Iterator[Path]:
    """Yield a folder beside ``output`` that replaces it once everything is written.

    An earlier output is only deleted after the new one is in place.
    """

    staging = output.with_name(f".{output.name}.partial-{os.getpid()}")
    earlier = output.with_name(f".{output.name}.earlier-{os.getpid()}")
    staging.mkdir(parents=True)
    try:
        yield staging
        if output.exists():
            output.rename(earlier)
        staging.rename(output)
    except BaseException:
        if earlier.exists() and not output.exists():
            earlier.rename(output)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if earlier.exists():
        shutil.rmtree(earlier)


def is_filesystem_root(path: PurePath) -> bool:
    """Return whether a platform-native or pure path is a filesystem root."""

    return bool(path.root) and path.parent == path


def require_replaceable_output(output: Path, marker: str, schema_key: str, schema: str) -> None:
    """Refuse to overwrite a folder that this tool did not write.

    An earlier output is recognized by its ``marker`` JSON file; an empty folder is fine.
    """

    if not output.is_dir():
        raise ValueError(f"Output is not a directory: {output}")
    if not any(output.iterdir()):
        return
    try:
        found = json.loads((output / marker).read_text(encoding="utf-8")).get(schema_key)
    except (OSError, ValueError, AttributeError):
        found = None
    if found != schema:
        raise ValueError(
            f"Refusing to overwrite {output}: it is not an earlier output of this tool "
            f"(no {marker} with {schema_key}={schema}). Choose another folder or remove it yourself."
        )


def _version_tuple(value: Any) -> tuple[int, int, int]:
    parts = str(value).split(".")
    if len(parts) > 3 or any(not part.isdigit() for part in parts):
        raise ValueError(f"Invalid analysis version: {value!r}")
    return tuple(int(part) for part in (parts + ["0", "0", "0"])[:3])


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not parse JSON file: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _require_columns(path: Path, columns: set[str]) -> None:
    try:
        actual = set(pd.read_csv(path, nrows=0).columns)
    except (OSError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read CSV headers from {path}") from exc
    missing = sorted(columns - actual)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")


def _manifest_session_ids(manifest: dict[str, Any]) -> tuple[str, ...]:
    candidates = [
        manifest.get("manifest", {}).get("session_ids") if isinstance(manifest.get("manifest"), dict) else None,
        manifest.get("session_ids"),
        manifest.get("config", {}).get("session_ids") if isinstance(manifest.get("config"), dict) else None,
    ]
    for value in candidates:
        if value:
            return tuple(str(item) for item in value)
    return ()


def _sessions_by_requirement(extraction: Path, manifest: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return the required and the optional session IDs, as far as the run recorded them."""

    path = extraction / SESSION_MANIFEST_NAME
    if path.is_file():
        sessions = read_session_table(path)
        if {"session_id", "required"}.issubset(sessions.columns):
            is_required = sessions["required"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            return set(sessions.loc[is_required, "session_id"]), set(sessions.loc[~is_required, "session_id"])
    session_ids = set(_manifest_session_ids(manifest))
    details = manifest.get("manifest")
    if isinstance(details, dict) and details.get("n_required_sessions") == len(session_ids):
        return session_ids, set()
    return set(), set()


def _metadata_value(manifest: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if manifest.get(key) is not None:
            return manifest[key]
    for parent_key in ("project", "config", "project_provenance"):
        parent = manifest.get(parent_key)
        if isinstance(parent, dict):
            for key in keys:
                if parent.get(key) is not None:
                    return parent[key]
    return None


def resolve_fucci_master_run(
    run_dir: str | Path, *, require_matched: bool
) -> FucciMasterRunInputs:
    """Validate one explicit master run and resolve paths structurally.

    Absolute paths in the master manifest are intentionally not used to locate
    inputs; copied runs continue to work because all paths are relative to the
    explicitly supplied ``run_dir``.
    """

    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Master run directory was not found: {root}")
    manifest_path = root / "run_manifest.json"
    extraction = root / "extraction"
    extraction_log_path = extraction / "run_log.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing master run manifest: {manifest_path}")
    if not extraction.is_dir():
        raise FileNotFoundError(f"Missing extraction directory: {extraction}")
    if not extraction_log_path.is_file():
        raise FileNotFoundError(f"Missing extraction run log: {extraction_log_path}")

    manifest = _read_json(manifest_path)
    extraction_log = _read_json(extraction_log_path)
    current_version_text = extraction_log.get("analysis_version", "0.0.0")
    try:
        current_version = _version_tuple(current_version_text)
    except ValueError as exc:
        raise ValueError(f"Invalid extraction analysis_version in {extraction_log_path}") from exc
    population = extraction_log.get("normalization", {}).get("population")
    if current_version < MIN_EXTRACTION_VERSION or population not in ACCEPTED_FIT_POPULATIONS:
        raise ValueError(
            f"Extraction at {extraction} is not current: requires analysis_version >= "
            f"{'.'.join(map(str, MIN_EXTRACTION_VERSION))} and normalization.population in "
            f"{', '.join(ACCEPTED_FIT_POPULATIONS)}; found {current_version_text} and {population}. "
            "Re-run the master extraction first."
        )

    session_population = extraction / SESSION_POPULATION_NAME
    if not session_population.is_file():
        raise FileNotFoundError(f"Missing native session population: {session_population}")
    _require_columns(
        session_population,
        {"session_id", "session_index", "acquisition_date", "elapsed_days", "red", "green", "ratio_qc_pass"},
    )
    metadata_columns = ["session_id", "session_index", "acquisition_date", "elapsed_days"]
    metadata = read_session_table(session_population)[metadata_columns].drop_duplicates()
    if metadata.groupby("session_id", sort=False).size().gt(1).any():
        raise ValueError(f"Session metadata is inconsistent in {session_population}")
    session_ids = tuple(metadata["session_id"].drop_duplicates().tolist())
    manifest_ids = _manifest_session_ids(manifest)
    if manifest_ids and not set(session_ids).issubset(set(manifest_ids)):
        raise ValueError("Session population contains IDs absent from run_manifest.json")
    required_ids, optional_ids = _sessions_by_requirement(extraction, manifest)
    absent = sorted(required_ids.difference(session_ids))
    if absent:
        raise ValueError(
            f"{session_population} has no ROIs for required sessions: {', '.join(absent)}. "
            "Re-run the master extraction first."
        )

    paths: dict[str, Path | None] = {}
    required = {
        "matched_observations_path": (MATCHED_OBSERVATIONS_NAME, {"session_id", "session_index", "track_uid", "roi_id", "acquisition_date", "elapsed_days", "green", "red", "ratio_qc_pass"}),
        "geometry_path": (GEOMETRY_NAME, {"session_index", "roi_id", "geometry_qc_pass"}),
        "track_summary_path": (TRACK_SUMMARY_NAME, {"track_uid"}),
    }
    for field, (name, columns) in required.items():
        path = extraction / name
        if require_matched:
            if not path.is_file():
                raise FileNotFoundError(f"Missing required Fucci input: {path}")
            _require_columns(path, columns)
        paths[field] = path if path.is_file() else None

    if require_matched and paths["matched_observations_path"] is not None:
        observed_ids = set(read_session_table(paths["matched_observations_path"])["session_id"])
        # The native population only holds required sessions; tracks may include optional ones.
        if not observed_ids.issubset(set(session_ids) | optional_ids):
            raise ValueError("Matched observations contain session IDs absent from the native population")

    mouse_id = _metadata_value(manifest, ("mouse_id", "dataset"))
    if mouse_id is None:
        mouse_id = root.name
    laser_value = _metadata_value(manifest, ("laser_nm",))
    try:
        laser_nm = int(laser_value) if laser_value is not None else None
    except (TypeError, ValueError):
        raise ValueError(f"Invalid laser_nm in {manifest_path}: {laser_value!r}")

    return FucciMasterRunInputs(
        run_dir=root,
        extraction_dir=extraction,
        run_manifest_path=manifest_path,
        extraction_run_log_path=extraction_log_path,
        session_population_path=session_population,
        matched_observations_path=paths["matched_observations_path"],
        geometry_path=paths["geometry_path"],
        track_summary_path=paths["track_summary_path"],
        mouse_id=str(mouse_id),
        laser_nm=laser_nm,
        session_ids=session_ids,
        optional_session_ids=tuple(sorted(optional_ids.difference(session_ids))),
        run_manifest=manifest,
        extraction_run_log=extraction_log,
    )
