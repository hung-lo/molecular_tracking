"""Command-line runner for daywise affine-overlap ROI matching."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _import_dir in (_REPO_ROOT / "core", _REPO_ROOT / "matching"):
    _import_dir_str = str(_import_dir)
    if _import_dir_str not in sys.path:
        sys.path.append(_import_dir_str)

from session_manifest import SessionRecord, load_session_manifest, validate_manifest_for_matching
from affine_overlap_matcher import (
    MATCHER_ALGORITHM_VERSION,
    AffineOverlapParams,
    PairMatchResult,
    VoxelSpacing,
    extract_roi_features,
    greedy_one_to_one,
    match_pair,
)
from image_registration import (
    DEFAULT_LOCAL_SMOOTHING_UM,
    DEFAULT_REGISTRATION_MODE,
    IMAGE_REGISTRATION_ALGORITHM_VERSION,
    ImageTransform,
    REGISTRATION_MODES,
    classify_identity_conflicts,
    correspondence_changes,
    fit_image_affine,
    fit_smooth_field,
    guard_reasons,
    identity_change_reasons,
    identity_conflicts,
    identity_guard_reasons,
    image_quality,
    match_transformed_masks,
    prepare_image,
    resolve_transform_path,
    restricted_transform,
    TRANSFORM_FOLDER,
)
from parallel_tasks import run_tasks
from result_cache import ResultCache, code_identity
from daywise_roi_matcher_qc_plots import DaywiseQCPlotConfig, generate_matching_qc
from roi_track_graph import (
    build_cycle_consistency_tables,
    build_track_length_summary_table,
    build_tracks_from_pair_tables,
    summarize_track_cycle_metadata,
)

# Tables every finished run has, in ``output_paths`` order.
MATCHING_TABLES = (
    "session_manifest_resolved.csv",
    "roi_features.csv",
    "pairwise_summary.csv",
    "pairwise_transforms.csv",
    "pairwise_matches_high.csv",
    "pairwise_matches_balanced.csv",
    "cycle_consistency_high.csv",
    "cycle_consistency_balanced.csv",
    "cycle_edge_checks_high.csv",
    "cycle_edge_checks_balanced.csv",
    "track_edges_high.csv",
    "track_edges_balanced.csv",
    "tracks_high.csv",
    "tracks_balanced.csv",
    "track_length_summary.csv",
)
REGISTRATION_TABLES = ("pairwise_registration_qc.csv", "pairwise_registration_identity_conflicts.csv")
CANDIDATE_TABLE = "pairwise_candidates.csv"
# Written later, from the tables above, by the graph runner and the master pipeline.
GRAPH_OUTPUTS = (
    "pairwise_matches_graph.csv", "pairwise_summary_graph.csv", "tracks_graph.csv",
    "cycle_consistency_graph.csv", "cycle_edge_checks_graph.csv", "track_edges_graph.csv",
    "track_length_summary_graph.csv", "graph_match_changes.csv",
    "pairwise_matches_graph_agreement.csv", "accepted_graph_edges_with_agreement.csv",
    "tracks_graph_base.csv", "tracks_graph_agreement.csv", "graph_affine_agreement_track_summary.csv",
)
REGISTRATION_REVIEW_COLUMNS = (
    "identity_warnings", "final_cycle_triangles", "final_cycle_supports_old",
    "final_cycle_supports_new", "identity_review_suggested",
)
PAIRWISE_SUMMARY_COLUMNS = [
    "day_a",
    "day_b",
    "pair_gap",
    "shift_z",
    "shift_y",
    "shift_x",
    "n_a",
    "n_b",
    "n_overlap_pairs",
    "n_mutual_overlap",
    "n_seed",
    "n_transform_fit",
    "n_high",
    "n_balanced",
    "high_frac_smaller",
    "balanced_frac_smaller",
    "refinement_method",
    "transform_method",
    "transform_fallback_reason",
    "transform_residual_median_um",
    "transform_residual_p95_um",
    "xy_fallback",
    "z_fallback",
    "xy_fallback_reason",
    "z_fallback_reason",
    "elapsed_sec",
]
PAIRWISE_TRANSFORM_COLUMNS = [
    "day_a",
    "day_b",
    "pair_gap",
    "z_intercept",
    "z_scale",
    "y_intercept",
    "y_from_y",
    "y_from_x",
    "x_intercept",
    "x_from_y",
    "x_from_x",
    "method",
    "fallback_reason",
    "n_seed",
    "n_inlier",
    "residual_median_um",
    "residual_p95_um",
]
PAIRWISE_CANDIDATE_COLUMNS = [
    "day_a",
    "day_b",
    "pair_gap",
    "idx_a",
    "idx_b",
    "label_a",
    "label_b",
    "candidate_source",
    "distance_um",
    "ambiguity",
    "dice",
    "iou",
    "area_ratio",
    "spatial_term",
    "ambiguity_term",
    "score",
    "high_rule",
    "balanced_rule",
]
PAIRWISE_MATCH_COLUMNS = [
    "match_policy",
    "day_a",
    "day_b",
    "pair_gap",
    "session_index_a",
    "session_index_b",
    "idx_a",
    "idx_b",
    "label_a",
    "label_b",
    "candidate_source",
    "distance_um",
    "ambiguity",
    "dice",
    "iou",
    "area_ratio",
    "spatial_term",
    "ambiguity_term",
    "score",
    "high_rule",
    "balanced_rule",
    "assignment_policy",
    "transform_method",
    "transform_fallback_reason",
    "transform_residual_median_um",
    "transform_residual_p95_um",
]


def format_duration_seconds(duration_seconds: float) -> str:
    """Format elapsed wall-clock time as ``HH:MM:SS``."""

    total_seconds = max(0, int(duration_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _sha256_file(path: Path) -> str:
    """Compute the SHA-256 hash of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_sha256_file(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return _sha256_file(path)
    except OSError:
        return None


def _hash_files(hash_file, paths, workers: int) -> list[str | None]:
    """Hash several files at once; hashing releases the GIL, so threads are enough."""

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(hash_file, paths))


def _safe_package_version(package_name: str) -> str | None:
    """Return a package version or ``None`` when unavailable."""

    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    """Return the current Git commit hash when available."""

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


def _load_mask_stack(mask_path: Path) -> np.ndarray:
    """Load a mask stack, preferring memory mapping when supported."""

    try:
        return np.asarray(tifffile.memmap(mask_path))
    except Exception:
        return tifffile.imread(mask_path)


def _registered_pair_result(legacy, candidates, transform, features_a, features_b):
    """Build an image stage's result.

    The coarse shift, overlap and seed counts stay those of the mask-only alignment
    that the image stage started from.
    """

    high = greedy_one_to_one(candidates, "high_rule")
    balanced = greedy_one_to_one(candidates, "balanced_rule")
    summary = dict(legacy.summary)
    summary.update(
        n_high=len(high), n_balanced=len(balanced),
        high_frac_smaller=len(high)/min(len(features_a),len(features_b)),
        balanced_frac_smaller=len(balanced)/min(len(features_a),len(features_b)),
        refinement_method=transform.method, transform_method=transform.method,
        transform_fallback_reason=transform.fallback_reason,
        transform_residual_median_um=transform.residual_median_um,
        transform_residual_p95_um=transform.residual_p95_um,
    )
    return PairMatchResult(candidates, high, balanced, summary, transform)


def _pair_transform_row(transform, *, day_a, day_b, pair_gap):
    """Project any selected transform into the stable legacy CSV schema."""

    if isinstance(transform, ImageTransform):
        matrix = np.asarray(transform.matrix, dtype=float)
        offset = np.asarray(transform.offset, dtype=float)
        values = {
            "z_intercept": offset[0], "z_scale": matrix[0, 0],
            "y_intercept": offset[1], "y_from_y": matrix[1, 1], "y_from_x": matrix[1, 2],
            "x_intercept": offset[2], "x_from_y": matrix[2, 1], "x_from_x": matrix[2, 2],
        }
    else:
        values = {
            "z_intercept": transform.z_intercept, "z_scale": transform.z_scale,
            "y_intercept": transform.y_intercept, "y_from_y": transform.y_from_y,
            "y_from_x": transform.y_from_x, "x_intercept": transform.x_intercept,
            "x_from_y": transform.x_from_y, "x_from_x": transform.x_from_x,
        }
    return {
        "day_a": day_a, "day_b": day_b, "pair_gap": int(pair_gap),
        **{key: float(value) for key, value in values.items()},
        "method": str(transform.method), "fallback_reason": transform.fallback_reason,
        "n_seed": int(transform.n_seed), "n_inlier": int(transform.n_inlier),
        "residual_median_um": transform.residual_median_um,
        "residual_p95_um": transform.residual_p95_um,
    }


def _save_image_transform(path: Path, transform: ImageTransform) -> None:
    """Save a selected image transform without pickle/object-array state."""

    flow = transform.flow if transform.flow is not None else np.empty((0,), dtype=np.float32)
    flow_step = transform.flow_step if transform.flow_step is not None else np.empty((0,), dtype=float)
    np.savez_compressed(
        path,
        matrix=np.asarray(transform.matrix, dtype=float),
        offset=np.asarray(transform.offset, dtype=float),
        flow=flow,
        flow_step=flow_step,
        has_flow=np.asarray(transform.flow is not None),
        method=np.asarray(str(transform.method)),
        fallback_reason=np.asarray(transform.fallback_reason or ""),
        n_seed=np.asarray(int(transform.n_seed)),
        n_inlier=np.asarray(int(transform.n_inlier)),
        residual_median_um=np.asarray(transform.residual_median_um if transform.residual_median_um is not None else np.nan),
        residual_p95_um=np.asarray(transform.residual_p95_um if transform.residual_p95_um is not None else np.nan),
    )


def _registration_failure_qc(stage: str, reason: str) -> dict[str, object]:
    """Represent an expected registration failure without hiding its reason."""

    return {
        "stage": stage,
        "n_matches": 0,
        "inverse_error_max_um": np.nan,
        "heldout_ncc": np.nan,
        "sample_overlap": 0.0,
        "affine_det": np.nan,
        "affine_singular_min": np.nan,
        "affine_singular_max": np.nan,
        "jacobian_min": np.nan,
        "jacobian_p01": np.nan,
        "jacobian_p99": np.nan,
        "displacement_p50_um": np.nan,
        "displacement_p95_um": np.nan,
        "displacement_p99_um": np.nan,
        "transform_reasons": [reason],
        "optimizer_success": False,
    }


def _record_registration_failure(bundle: dict[str, object], registration_mode: str, reason: str) -> None:
    stages = ["image_affine"]
    if registration_mode == "image_affine_local":
        stages.append("image_affine_local")
    for stage in stages:
        bundle["qc"][stage] = _registration_failure_qc(stage, reason)
        bundle["conflicts"][stage] = pd.DataFrame()


EXPECTED_REGISTRATION_ERRORS = (
    OSError, tifffile.TiffFileError, ValueError, RuntimeError, FloatingPointError,
)
# Reported for a pair in this order when its two sessions fail for different reasons.
RED_FAILURE_REASONS = (
    "red_image_missing", "red_image_load_error", "red_grid_incompatible", "image_prepare_error",
)


def _prepare_red_image(red_path: Path | None, mask_shape: tuple[int, ...], spacing: VoxelSpacing):
    """Return ``(image, step, None)`` for registration, or ``(None, None, failure reason)``."""

    if red_path is None:
        return None, None, "red_image_missing"
    try:
        red = tifffile.imread(red_path)
    except EXPECTED_REGISTRATION_ERRORS:
        return None, None, "red_image_load_error"
    if red.shape != mask_shape:
        return None, None, "red_grid_incompatible"
    try:
        return *prepare_image(red, spacing), None
    except EXPECTED_REGISTRATION_ERRORS:
        return None, None, "image_prepare_error"


def _prepare_session_task(task):
    """Do the per-session work once: ROI features and the red image used for registration.

    ``features`` is given when an earlier run already measured them.
    """

    session_id, mask_path, red_path, spacing, features, wants_red = task
    mask = _load_mask_stack(mask_path)
    if features is None:
        features = extract_roi_features(mask, session_id=session_id, spacing=spacing)
    red = _prepare_red_image(red_path, mask.shape, spacing) if wants_red else None
    return features, red


def _match_pair_task(task):
    """Run one independent pair calculation; return identifiers in task order."""

    (session_a, session_b, pair_gap, mask_path_a, mask_path_b, prepared_red_a, prepared_red_b,
     params, spacing, features_a, features_b, registration_mode, smoothing_um) = task
    pair_start_seconds = time.perf_counter()
    mask_a = _load_mask_stack(Path(mask_path_a))
    mask_b = _load_mask_stack(Path(mask_path_b))
    try:
        legacy = match_pair(
            session_a=session_a,
            session_b=session_b,
            mask_a=mask_a,
            mask_b=mask_b,
            params=params,
            spacing=spacing,
            features_a=features_a,
            features_b=features_b,
            pair_gap=pair_gap,
        )
        bundle = {"results":{"legacy":legacy}, "qc":{}, "conflicts":{}, "baseline_qc":None}
        if registration_mode != "legacy":
            image_a, step, failure_a = prepared_red_a
            image_b, _, failure_b = prepared_red_b
            failure = next((reason for reason in RED_FAILURE_REASONS if reason in (failure_a, failure_b)), None)
            if failure is not None:
                _record_registration_failure(bundle, registration_mode, failure)
            else:
                try:
                    initial = restricted_transform(legacy.transform)
                    baseline = {"stage":"legacy", "n_matches":len(legacy.balanced_matches),
                                "inverse_error_max_um":0., **image_quality(image_a,image_b,initial,step,spacing),
                                **correspondence_changes(legacy.balanced_matches,legacy.balanced_matches)}
                except EXPECTED_REGISTRATION_ERRORS:
                    _record_registration_failure(bundle, registration_mode, "affine_baseline_qc_error")
                else:
                    bundle["baseline_qc"] = baseline
                    try:
                        affine, fit_info = fit_image_affine(image_a,image_b,initial,step)
                    except EXPECTED_REGISTRATION_ERRORS:
                        _record_registration_failure(bundle, registration_mode, "affine_registration_error")
                    else:
                        try:
                            candidates, _matches, inverse_error = match_transformed_masks(
                                mask_a,mask_b,features_a,features_b,affine,spacing, params=params)
                            affine_result = _registered_pair_result(legacy,candidates,affine,features_a,features_b)
                            affine_qc = {"stage":"image_affine", "n_matches":len(affine_result.balanced_matches),
                                         "inverse_error_max_um":inverse_error,
                                         **image_quality(image_a,image_b,affine,step,spacing),
                                         **correspondence_changes(legacy.balanced_matches,affine_result.balanced_matches)}
                            affine_reasons = guard_reasons(affine_qc,baseline)
                        except EXPECTED_REGISTRATION_ERRORS:
                            _record_registration_failure(bundle, registration_mode, "affine_qc_error")
                        else:
                            if not fit_info["optimizer_success"]:
                                affine_reasons.append("affine_optimizer_not_converged")
                            affine_qc.update(transform_reasons=affine_reasons, optimizer_success=fit_info["optimizer_success"])
                            bundle["results"]["image_affine"] = affine_result
                            bundle["qc"]["image_affine"] = affine_qc
                            bundle["conflicts"]["image_affine"] = identity_conflicts(
                                legacy.balanced_matches,affine_result.balanced_matches)
                            if registration_mode == "image_affine_local":
                                # Losing a few matches does not rule out the finer alignment,
                                # which must pass the same checks on its own.
                                if set(affine_reasons) - {"match_count_decreased"}:
                                    bundle["qc"]["image_affine_local"] = _registration_failure_qc(
                                        "image_affine_local", "local_unavailable_affine_qc_failed")
                                    bundle["conflicts"]["image_affine_local"] = pd.DataFrame()
                                else:
                                    try:
                                        local = fit_smooth_field(image_a,image_b,affine,step,spacing,smoothing_um=smoothing_um)
                                    except EXPECTED_REGISTRATION_ERRORS:
                                        bundle["qc"]["image_affine_local"] = _registration_failure_qc(
                                            "image_affine_local", "local_registration_error")
                                        bundle["conflicts"]["image_affine_local"] = pd.DataFrame()
                                    else:
                                        try:
                                            candidates, _matches, inverse_error = match_transformed_masks(
                                                mask_a,mask_b,features_a,features_b,local,spacing, params=params)
                                            local_result = _registered_pair_result(legacy,candidates,local,features_a,features_b)
                                            local_qc = {"stage":"image_affine_local", "n_matches":len(local_result.balanced_matches),
                                                        "inverse_error_max_um":inverse_error,
                                                        **image_quality(image_a,image_b,local,step,spacing),
                                                        **correspondence_changes(legacy.balanced_matches,local_result.balanced_matches)}
                                            local_reasons = guard_reasons(local_qc,baseline)
                                            if local_qc["heldout_ncc"] < affine_qc["heldout_ncc"]+.005:
                                                local_reasons.append("local_field_has_no_meaningful_image_gain")
                                        except EXPECTED_REGISTRATION_ERRORS:
                                            bundle["qc"]["image_affine_local"] = _registration_failure_qc(
                                                "image_affine_local", "local_qc_error")
                                            bundle["conflicts"]["image_affine_local"] = pd.DataFrame()
                                        else:
                                            local_qc.update(transform_reasons=local_reasons, optimizer_success=True)
                                            bundle["results"]["image_affine_local"] = local_result
                                            bundle["qc"]["image_affine_local"] = local_qc
                                            bundle["conflicts"]["image_affine_local"] = identity_conflicts(
                                                legacy.balanced_matches,local_result.balanced_matches)
    finally:
        del mask_a
        del mask_b
    return session_a, session_b, bundle, float(time.perf_counter() - pair_start_seconds)


def _is_reusable(bundle: dict[str, object]) -> bool:
    """A failed step may be temporary, such as an unreadable file, so it is never reused."""

    reasons = {reason for qc in bundle["qc"].values() for reason in qc["transform_reasons"]}
    return not any(reason in RED_FAILURE_REASONS or reason.endswith("_error") for reason in reasons)


def _match_and_save_pair_task(task):
    """Match one pair and keep the result for later runs when a cache is in use."""

    pair_task, cache, key = task
    result = _match_pair_task(pair_task)
    if cache is not None and _is_reusable(result[2]):
        cache.save("pair", key, result[2])
    return result


def _stage_transform_qc_valid(bundle, stage):
    if stage == "legacy":
        return stage in bundle["results"]
    return (stage in bundle["results"]
            and not bundle["qc"].get(stage, {}).get("transform_reasons", []))


def _cycle_classified_conflicts(pair, stage, bundles, ordered_sessions):
    conflicts = bundles[pair]["conflicts"][stage]
    a, b = pair
    index = {session:index for index,session in enumerate(ordered_sessions)}
    if index[b] - index[a] != 1:
        return conflicts, None
    support_stages = {
        "image_affine_local": ("image_affine_local", "image_affine", "legacy"),
        "image_affine": ("image_affine", "legacy"),
        "legacy": ("legacy",),
    }[stage]
    if index[b] + 1 < len(ordered_sessions):
        c = ordered_sessions[index[b]+1]
        if (b,c) in bundles and (a,c) in bundles:
            for evidence_stage in support_stages:
                if (_stage_transform_qc_valid(bundles[(b,c)], evidence_stage)
                        and _stage_transform_qc_valid(bundles[(a,c)], evidence_stage)):
                    bridge = bundles[(b,c)]["results"][evidence_stage].balanced_matches
                    direct = bundles[(a,c)]["results"][evidence_stage].balanced_matches
                    return classify_identity_conflicts(conflicts,bridge,direct,pair_role="ab"), evidence_stage
    if index[a] > 0:
        previous = ordered_sessions[index[a]-1]
        if (previous,a) in bundles and (previous,b) in bundles:
            for evidence_stage in support_stages:
                if (_stage_transform_qc_valid(bundles[(previous,a)], evidence_stage)
                        and _stage_transform_qc_valid(bundles[(previous,b)], evidence_stage)):
                    bridge = bundles[(previous,a)]["results"][evidence_stage].balanced_matches
                    direct = bundles[(previous,b)]["results"][evidence_stage].balanced_matches
                    return classify_identity_conflicts(conflicts,bridge,direct,pair_role="bc"), evidence_stage
    return conflicts, None


def _final_cycle_support(pair, conflicts, results, ordered_sessions):
    """Check changed matches against the finally selected matches of the neighboring sessions.

    The checks before selection use one triangle, and possibly a stage that was not
    selected in the end. This one uses both triangles around an adjacent pair. Returns
    how many triangles could be checked, and how many changed matches only the old or
    only the new partner is consistent with.
    """

    a, b = pair
    index = {session:position for position,session in enumerate(ordered_sessions)}
    if conflicts.empty or index[b] - index[a] != 1:
        return 0, 0, 0
    triangles = []
    if index[b] + 1 < len(ordered_sessions):
        c = ordered_sessions[index[b]+1]
        triangles.append(((b,c), (a,c), "ab"))
    if index[a] > 0:
        previous = ordered_sessions[index[a]-1]
        triangles.append(((previous,a), (previous,b), "bc"))
    checked = 0
    old = np.zeros(len(conflicts),dtype=bool); new = old.copy()
    for bridge_pair, direct_pair, role in triangles:
        if bridge_pair not in results or direct_pair not in results:
            continue
        bridge = results[bridge_pair].balanced_matches
        direct = results[direct_pair].balanced_matches
        if bridge.empty or direct.empty:
            continue
        classified = classify_identity_conflicts(conflicts,bridge,direct,pair_role=role)
        old |= classified["cycle_support_old"].to_numpy(dtype=bool)
        new |= classified["cycle_support_new"].to_numpy(dtype=bool)
        checked += 1
    return checked, int((old & ~new).sum()), int((new & ~old).sum())


def _select_registration_results(bundles, ordered_sessions, registration_mode, smoothing_um):
    selected_results = {}; qc_rows = []; conflict_rows = []
    order = [registration_mode, "image_affine", "legacy"]
    order = list(dict.fromkeys(order))
    for pair,bundle in bundles.items():
        stage_reasons = {}
        evidence_stages = {}
        for stage,qc in bundle["qc"].items():
            conflicts, evidence_stage = _cycle_classified_conflicts(pair,stage,bundles,ordered_sessions)
            bundle["conflicts"][stage] = conflicts
            evidence_stages[stage] = evidence_stage
            identity_reasons = identity_guard_reasons(qc,conflicts)
            stage_reasons[stage] = list(dict.fromkeys(qc["transform_reasons"]+identity_reasons))
            if not conflicts.empty:
                changed = conflicts.copy()
                changed.insert(0,"day_a",pair[0]); changed.insert(1,"day_b",pair[1])
                changed.insert(2,"registration_stage",stage)
                changed["cycle_evidence_stage"] = evidence_stage
                conflict_rows.append(changed)
        selected = next(stage for stage in order
                        if stage in bundle["results"] and not stage_reasons.get(stage,[]))
        result = bundle["results"][selected]
        failed = [reason for stage in order[:order.index(selected)] for reason in stage_reasons.get(stage,[f"{stage}_unavailable"])]
        fallback_reason = ";".join(dict.fromkeys(failed))
        if fallback_reason:
            result.transform = replace(result.transform,fallback_reason=fallback_reason)
        result.summary.update(transform_method=result.transform.method,
                              transform_fallback_reason=result.transform.fallback_reason)
        selected_results[pair] = result
        baseline = bundle.get("baseline_qc") or {}
        affine = bundle["qc"].get("image_affine",{})
        local = bundle["qc"].get("image_affine_local",{})
        selected_qc = bundle["qc"].get(selected,{})
        # Non-empty only when a clearly better alignment was exempt from these rules.
        identity_warnings = identity_change_reasons(
            selected_qc,bundle["conflicts"].get(selected,pd.DataFrame()))
        qc_rows.append({
            "day_a":pair[0], "day_b":pair[1],
            "requested_registration_mode":registration_mode,
            "selected_registration_stage":selected,
            "cycle_evidence_stage":evidence_stages.get(selected),
            "smoothing_um":float(smoothing_um),
            "affine_qc_pass":not stage_reasons.get("image_affine",["not_requested"]),
            "local_qc_pass":not stage_reasons.get("image_affine_local",["not_requested"]),
            "fallback_used":selected != registration_mode,
            "fallback_reason":fallback_reason,
            "image_correlation_before":baseline.get("heldout_ncc",np.nan),
            "image_correlation_affine":affine.get("heldout_ncc",np.nan),
            "image_correlation_local":local.get("heldout_ncc",np.nan),
            "jacobian_p01":selected_qc.get("jacobian_p01",1.),
            "jacobian_p99":selected_qc.get("jacobian_p99",1.),
            "local_displacement_p99_um":selected_qc.get("displacement_p99_um",0.),
            "round_trip_error_max_um":selected_qc.get("inverse_error_max_um",0.),
            "direct_matches":len(result.balanced_matches),
            "strong_existing_count":selected_qc.get("strong_existing_count",0),
            "strong_candidate_count":selected_qc.get("strong_candidate_count",0),
            "strong_retained_count":selected_qc.get("strong_retained_count",0),
            "strong_reassigned_count":selected_qc.get("strong_reassigned_count",0),
            "strong_lost_count":selected_qc.get("strong_lost_count",0),
            "identity_warnings":";".join(identity_warnings),
        })
    for row in qc_rows:
        pair = (row["day_a"],row["day_b"])
        conflicts = bundles[pair]["conflicts"].get(row["selected_registration_stage"],pd.DataFrame())
        checked, supports_old, supports_new = _final_cycle_support(
            pair,conflicts,selected_results,ordered_sessions)
        row.update(final_cycle_triangles=checked,final_cycle_supports_old=supports_old,
                   final_cycle_supports_new=supports_new,
                   identity_review_suggested=bool(row["identity_warnings"]) or supports_old > 0)
    conflicts = pd.concat(conflict_rows,ignore_index=True) if conflict_rows else pd.DataFrame()
    return selected_results,pd.DataFrame(qc_rows),conflicts


def _resolved_manifest_dataframe(records: list[SessionRecord]) -> pd.DataFrame:
    """Convert manifest records into a resolved CSV-ready table."""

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


def _package_versions() -> dict[str, str | None]:
    """Collect package versions for the run log."""

    return {
        "numpy": _safe_package_version("numpy"),
        "pandas": _safe_package_version("pandas"),
        "scipy": _safe_package_version("scipy"),
        "scikit-image": _safe_package_version("scikit-image"),
        "tifffile": _safe_package_version("tifffile"),
    }


def _load_existing_run_log(output_dir: Path) -> dict[str, object] | None:
    """Read an existing run log when present."""

    run_log_path = output_dir / "run_log.json"
    if not run_log_path.exists():
        return None
    return json.loads(run_log_path.read_text(encoding="utf-8"))


def _fingerprint_run(
    *,
    manifest_hash: str,
    records: list[SessionRecord],
    mask_hashes: dict[str, str],
    params: AffineOverlapParams,
    spacing: VoxelSpacing,
    max_pair_gap: int,
    registration_mode: str = DEFAULT_REGISTRATION_MODE,
    registration_smoothing_um: float = DEFAULT_LOCAL_SMOOTHING_UM,
    red_hashes: dict[str,str] | None = None,
) -> dict[str, object]:
    """Build a compact fingerprint for resume comparisons."""

    fingerprint = {
        "algorithm_version": MATCHER_ALGORITHM_VERSION,
        "manifest_hash": manifest_hash,
        "session_ids": [record.session_id for record in records],
        "mask_hashes": mask_hashes,
        "spacing": asdict(spacing),
        "params": asdict(params),
        "max_pair_gap": int(max_pair_gap),
    }
    if registration_mode != "legacy":
        fingerprint.update(registration_mode=registration_mode,
                           registration_smoothing_um=float(registration_smoothing_um),
                           image_registration_algorithm_version=IMAGE_REGISTRATION_ALGORITHM_VERSION,
                           red_hashes=red_hashes or {})
    return fingerprint


def _normalize_pair_table(
    table: pd.DataFrame,
    *,
    day_a: str,
    day_b: str,
    session_index_a: int,
    session_index_b: int,
    pair_gap: int,
    policy: str,
    transform: object,
) -> pd.DataFrame:
    """Attach run provenance to one accepted pair table."""

    if table is None or table.empty:
        return pd.DataFrame(columns=PAIRWISE_MATCH_COLUMNS)
    output = table.copy()
    output.insert(0, "match_policy", policy)
    output.insert(1, "day_a", day_a)
    output.insert(2, "day_b", day_b)
    output.insert(3, "pair_gap", int(pair_gap))
    output.insert(4, "session_index_a", int(session_index_a))
    output.insert(5, "session_index_b", int(session_index_b))
    output["transform_method"] = str(getattr(transform, "method", ""))
    output["transform_fallback_reason"] = getattr(transform, "fallback_reason", None)
    output["transform_residual_median_um"] = getattr(transform, "residual_median_um", None)
    output["transform_residual_p95_um"] = getattr(transform, "residual_p95_um", None)
    return output.reset_index(drop=True)


def _export_json(path: Path, payload: dict[str, object]) -> None:
    """Write a JSON file with stable formatting."""

    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _remove_superseded_outputs(output_dir: Path) -> None:
    """Drop earlier-run files that an overwrite would otherwise leave behind.

    Registration tables and transforms are only written by the image-registration
    modes, so a later ``legacy`` run would pick up the old ones. The candidate table is
    optional, and the graph tables come from a later step, so both would describe the
    earlier matching. The run log is
    written last; removing it first keeps an interrupted overwrite from passing
    the resume check.
    """

    for name in ("run_log.json", *REGISTRATION_TABLES, CANDIDATE_TABLE, *GRAPH_OUTPUTS):
        (output_dir / name).unlink(missing_ok=True)
    for transform_path in (output_dir / TRANSFORM_FOLDER).glob("pair_*.npz"):
        transform_path.unlink()


def validate_matching_settings(
    *,
    max_pair_gap: int,
    pair_workers: int,
    registration_mode: str,
    registration_smoothing_um: float,
) -> tuple[int, int, str, float]:
    """Check and normalize the matching settings that need no input files."""

    try:
        max_pair_gap_value = float(max_pair_gap)
    except (TypeError, ValueError) as exc:
        raise ValueError("--max-pair-gap must be either 1 or 2.") from exc
    if max_pair_gap_value not in {1.0, 2.0}:
        raise ValueError("--max-pair-gap must be either 1 or 2.")
    if int(pair_workers) < 1:
        raise ValueError("--pair-workers must be at least 1.")
    if str(registration_mode) not in REGISTRATION_MODES:
        raise ValueError(f"registration_mode must be one of {REGISTRATION_MODES}.")
    if not np.isfinite(registration_smoothing_um) or float(registration_smoothing_um) < 5:
        raise ValueError("registration_smoothing_um must be finite and >=5.")
    return (
        int(max_pair_gap_value),
        int(pair_workers),
        str(registration_mode),
        float(registration_smoothing_um),
    )


def _existing_output_matches(
    output_dir: Path,
    expected_fingerprint: dict[str, object],
) -> bool:
    """Check whether an existing output directory matches the requested run."""

    existing = _load_existing_run_log(output_dir)
    if existing is None:
        return False
    current = existing.get("run_fingerprint")
    return current == expected_fingerprint


def _missing_outputs(
    output_dir: Path,
    *,
    session_pairs: list[tuple[str, str]],
    registration_mode: str,
    save_candidates: bool,
) -> list[str]:
    """Name the requested results that a finished output directory does not have."""

    names = list(MATCHING_TABLES)
    if save_candidates:
        names.append(CANDIDATE_TABLE)
    if registration_mode != "legacy":
        names.extend(REGISTRATION_TABLES)
    missing = [name for name in names if not (output_dir / name).is_file()]
    if registration_mode != "legacy" and REGISTRATION_TABLES[0] not in missing:
        try:
            registration_qc = pd.read_csv(
                output_dir / REGISTRATION_TABLES[0], dtype={"day_a": str, "day_b": str})
        except pd.errors.EmptyDataError:  # as written for a run without session pairs
            registration_qc = pd.DataFrame(columns=["day_a", "day_b", *REGISTRATION_REVIEW_COLUMNS])
        missing.extend(
            f"{REGISTRATION_TABLES[0]} column {column}"
            for column in REGISTRATION_REVIEW_COLUMNS if column not in registration_qc)
        checked_pairs = set(zip(registration_qc["day_a"], registration_qc["day_b"]))
        missing.extend(
            f"registration QC of {day_a} and {day_b}"
            for day_a, day_b in session_pairs if (day_a, day_b) not in checked_pairs)
        for row in registration_qc.itertuples(index=False):
            if row.selected_registration_stage == "legacy":
                continue
            path = resolve_transform_path(row.transform_path, output_dir)
            if path is None or not path.is_file():
                missing.append(f"transform of {row.day_a} and {row.day_b}")
    return missing


def run_daywise_roi_matching(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    spacing: VoxelSpacing | None = None,
    params: AffineOverlapParams | None = None,
    registration_mode: str = DEFAULT_REGISTRATION_MODE,
    registration_smoothing_um: float = DEFAULT_LOCAL_SMOOTHING_UM,
    max_pair_gap: int = 2,
    pair_workers: int = 1,
    save_candidates: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    skip_qc: bool = False,
    qc_output_dir: str | Path | None = None,
    qc_image_format: str = "png",
    qc_dpi: int = 150,
    qc_max_examples: int = 20,
    qc_max_total_examples: int = 100,
    qc_random_seed: int = 0,
    require_qc_success: bool = False,
    cache_dir: str | Path | None = None,
) -> Path:
    """Run daywise ROI matching and export all canonical outputs.

    With ``cache_dir``, sessions and pairs that an earlier run already finished with
    the same inputs, settings and code are read back instead of being calculated again.
    """

    workflow_start_seconds = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    manifest_path = Path(manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    max_pair_gap, pair_workers, registration_mode, registration_smoothing_um = validate_matching_settings(
        max_pair_gap=max_pair_gap,
        pair_workers=pair_workers,
        registration_mode=registration_mode,
        registration_smoothing_um=registration_smoothing_um,
    )
    spacing = spacing or VoxelSpacing()
    params = params or AffineOverlapParams()

    stage_start_seconds = time.perf_counter()
    records = load_session_manifest(manifest_path)
    validate_manifest_for_matching(records)
    manifest_hash = _sha256_file(manifest_path)
    mask_hashes = dict(zip(
        [record.session_id for record in records],
        _hash_files(_sha256_file, [record.mask_path for record in records], pair_workers),
    ))
    red_hashes = {}
    if registration_mode != "legacy":
        red_paths = [record.red_image_path for record in records]
        for record, red_hash in zip(records, _hash_files(_optional_sha256_file, red_paths, pair_workers)):
            missing = "missing" if record.red_image_path is None else "unreadable"
            red_hashes[record.session_id] = red_hash or missing
    fingerprint = _fingerprint_run(
        manifest_hash=manifest_hash,
        records=records,
        mask_hashes=mask_hashes,
        params=params,
        spacing=spacing,
        max_pair_gap=max_pair_gap,
        registration_mode=registration_mode,
        registration_smoothing_um=registration_smoothing_um,
        red_hashes=red_hashes,
    )
    input_discovery_seconds = time.perf_counter() - stage_start_seconds

    ordered_sessions = [record.session_id for record in records]
    session_pairs = [
        (session_a, session_b, pair_gap)
        for index_a, session_a in enumerate(ordered_sessions)
        for pair_gap, session_b in enumerate(ordered_sessions[index_a + 1:index_a + max_pair_gap + 1], start=1)
    ]
    if output_dir.exists():
        if resume and _existing_output_matches(output_dir, fingerprint):
            missing = _missing_outputs(
                output_dir, session_pairs=[(day_a, day_b) for day_a, day_b, _ in session_pairs],
                registration_mode=registration_mode, save_candidates=save_candidates)
            if not missing:
                return output_dir
            print(f"Existing matching output is incomplete; matching again. Missing: {', '.join(missing)}", flush=True)
        elif resume:
            raise FileExistsError(
                f"Existing output directory does not match the requested resume fingerprint: {output_dir}."
            )
        elif not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --overwrite or --resume."
            )
        _remove_superseded_outputs(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_dir = output_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    run_start_seconds = time.perf_counter()
    print(f"[{format_duration_seconds(0.0)}] Daywise ROI matching start | manifest={manifest_path}", flush=True)
    print(f"[{format_duration_seconds(0.0)}] Output directory: {output_dir}", flush=True)

    resolved_manifest = _resolved_manifest_dataframe(records)
    resolved_manifest.to_csv(output_dir / "session_manifest_resolved.csv", index=False)

    stage_start_seconds = time.perf_counter()
    cache = ResultCache(cache_dir) if cache_dir is not None else None
    session_keys: dict[str, dict[str, object]] = {}
    pair_keys: dict[tuple[str, str], dict[str, object]] = {}
    session_results: dict[str, tuple] = {}
    pair_bundles: dict[tuple[str, str], dict[str, object]] = {}
    pair_elapsed: dict[tuple[str, str], float] = {}
    if cache is not None:
        shared_key = {"code": code_identity(), "spacing": asdict(spacing)}
        for session_id in ordered_sessions:
            session_keys[session_id] = {**shared_key, "session": session_id, "mask": mask_hashes[session_id]}
            features = cache.load("session", session_keys[session_id])
            if features is not None:
                session_results[session_id] = (features, None)
        for session_a, session_b, pair_gap in session_pairs:
            load_start_seconds = time.perf_counter()
            key = pair_keys[(session_a, session_b)] = {
                **shared_key,
                "sessions": [session_a, session_b],
                "pair_gap": pair_gap,
                "masks": [mask_hashes[session_a], mask_hashes[session_b]],
                "reds": [red_hashes.get(session_a), red_hashes.get(session_b)],
                "params": asdict(params),
                "registration_mode": registration_mode,
                "registration_smoothing_um": float(registration_smoothing_um),
            }
            bundle = cache.load("pair", key)
            if bundle is not None:
                pair_bundles[(session_a, session_b)] = bundle
                pair_elapsed[(session_a, session_b)] = time.perf_counter() - load_start_seconds
        print(
            f"[{format_duration_seconds(time.perf_counter() - run_start_seconds)}] Reusing "
            f"{len(pair_bundles)} of {len(session_pairs)} session pairs from {cache.directory}",
            flush=True,
        )
    pairs_reused = len(pair_bundles)
    needs_red = set() if registration_mode == "legacy" else {
        session for session_a, session_b, _ in session_pairs
        if (session_a, session_b) not in pair_bundles for session in (session_a, session_b)
    }
    unprepared = [
        record for record in records
        if record.session_id not in session_results or record.session_id in needs_red
    ]
    for record, result in zip(unprepared, run_tasks(
        _prepare_session_task,
        [
            (record.session_id, record.mask_path, record.red_image_path, spacing,
             session_results.get(record.session_id, (None, None))[0], record.session_id in needs_red)
            for record in unprepared
        ],
        pair_workers,
    )):
        if cache is not None and record.session_id not in session_results:
            cache.save("session", session_keys[record.session_id], result[0])
        session_results[record.session_id] = result

    feature_rows: list[pd.DataFrame] = []
    features_by_session: dict[str, pd.DataFrame] = {}
    input_hashes: list[dict[str, object]] = []
    prepared_red: dict[str, tuple] = {}
    for record in records:
        feature_table, red_image = session_results[record.session_id]
        mask_hash = mask_hashes[record.session_id]
        prepared_red[record.session_id] = red_image
        feature_table = feature_table.copy()
        feature_table.insert(0, "session_index", int(record.session_index))
        feature_table["session_id"] = record.session_id
        feature_table.insert(2, "mask_path", str(record.mask_path))
        feature_table.insert(3, "mask_sha256", mask_hash)
        feature_table["required"] = bool(record.required)
        feature_rows.append(feature_table.reset_index(drop=True))
        features_by_session[record.session_id] = feature_table.set_index("label", drop=False)
        input_hashes.append(
            {
                "session_id": record.session_id,
                "session_index": int(record.session_index),
                "mask_path": str(record.mask_path),
                "mask_sha256": mask_hash,
            }
        )

    roi_features = pd.concat(feature_rows, ignore_index=True) if feature_rows else pd.DataFrame()
    roi_features.to_csv(output_dir / "roi_features.csv", index=False)
    feature_loading_seconds = time.perf_counter() - stage_start_seconds

    pair_results: dict[tuple[str, str], PairMatchResult] = {}
    pair_summaries: list[dict[str, object]] = []
    pair_transforms: list[dict[str, object]] = []
    candidate_rows: list[pd.DataFrame] = []
    session_by_id = {record.session_id: record for record in records}

    pair_tasks = [
        (
            (
                session_a,
                session_b,
                pair_gap,
                str(session_by_id[session_a].mask_path),
                str(session_by_id[session_b].mask_path),
                prepared_red[session_a],
                prepared_red[session_b],
                params,
                spacing,
                features_by_session[session_a],
                features_by_session[session_b],
                registration_mode,
                registration_smoothing_um,
            ),
            cache,
            pair_keys.get((session_a, session_b)),
        )
        for session_a, session_b, pair_gap in session_pairs
        if (session_a, session_b) not in pair_bundles
    ]

    stage_start_seconds = time.perf_counter()
    for session_a, session_b, bundle, pair_elapsed_seconds in run_tasks(_match_and_save_pair_task, pair_tasks, pair_workers):
        key = (session_a, session_b)
        pair_bundles[key] = bundle
        pair_elapsed[key] = float(pair_elapsed_seconds)
    # Later steps number the pairs in this order, whether or not they were reused.
    pair_bundles = {(session_a, session_b): pair_bundles[(session_a, session_b)] for session_a, session_b, _ in session_pairs}

    pair_results, registration_qc, registration_conflicts = _select_registration_results(
        pair_bundles, ordered_sessions, registration_mode, registration_smoothing_um,
    )
    transform_dir = output_dir / TRANSFORM_FOLDER
    qc_paths = []
    if registration_mode != "legacy":
        transform_dir.mkdir(parents=True, exist_ok=True)
    for transform_index, (session_a, session_b) in enumerate(pair_results):
        result = pair_results[(session_a, session_b)]
        pair_gap = int(session_by_id[session_b].session_index - session_by_id[session_a].session_index)
        pair_summaries.append(result.summary | {"elapsed_sec": pair_elapsed[(session_a, session_b)]})
        pair_transforms.append(_pair_transform_row(result.transform, day_a=session_a, day_b=session_b, pair_gap=pair_gap))
        if save_candidates:
            candidate_df = result.candidates.copy()
            candidate_df.insert(0, "day_a", session_a)
            candidate_df.insert(1, "day_b", session_b)
            candidate_df.insert(2, "pair_gap", int(pair_gap))
            candidate_rows.append(candidate_df)
        if registration_mode != "legacy" and isinstance(result.transform, ImageTransform):
            transform_path = transform_dir / f"pair_{transform_index:04d}.npz"
            _save_image_transform(transform_path, result.transform)
            qc_paths.append((session_a, session_b, str(transform_path)))
    if registration_mode != "legacy":
        if not registration_qc.empty:
            registration_qc["transform_path"] = ""
            for session_a, session_b, transform_path in qc_paths:
                selection = (registration_qc["day_a"].astype(str) == session_a) & (registration_qc["day_b"].astype(str) == session_b)
                registration_qc.loc[selection, "transform_path"] = transform_path
        registration_qc.to_csv(output_dir / "pairwise_registration_qc.csv", index=False)
        registration_conflicts.to_csv(output_dir / "pairwise_registration_identity_conflicts.csv", index=False)
    pairwise_processing_seconds = time.perf_counter() - stage_start_seconds

    stage_start_seconds = time.perf_counter()
    pairwise_summary = pd.DataFrame(pair_summaries, columns=PAIRWISE_SUMMARY_COLUMNS)
    if not pairwise_summary.empty:
        pairwise_summary = pairwise_summary.sort_values(["day_a", "day_b"]).reset_index(drop=True)
    pairwise_summary.to_csv(output_dir / "pairwise_summary.csv", index=False)

    pairwise_transforms = pd.DataFrame(pair_transforms, columns=PAIRWISE_TRANSFORM_COLUMNS)
    if not pairwise_transforms.empty:
        pairwise_transforms = pairwise_transforms.sort_values(["day_a", "day_b"]).reset_index(drop=True)
    pairwise_transforms.to_csv(output_dir / "pairwise_transforms.csv", index=False)

    combined_high_rows: list[pd.DataFrame] = []
    combined_balanced_rows: list[pd.DataFrame] = []
    high_pair_tables: dict[tuple[str, str], pd.DataFrame] = {}
    balanced_pair_tables: dict[tuple[str, str], pd.DataFrame] = {}
    for (session_a, session_b), result in pair_results.items():
        index_a = session_by_id[session_a].session_index
        index_b = session_by_id[session_b].session_index
        pair_gap = index_b - index_a
        high_df = _normalize_pair_table(
            result.high_matches,
            day_a=session_a,
            day_b=session_b,
            session_index_a=index_a,
            session_index_b=index_b,
            pair_gap=pair_gap,
            policy="high",
            transform=result.transform,
        )
        balanced_df = _normalize_pair_table(
            result.balanced_matches,
            day_a=session_a,
            day_b=session_b,
            session_index_a=index_a,
            session_index_b=index_b,
            pair_gap=pair_gap,
            policy="balanced",
            transform=result.transform,
        )
        high_pair_tables[(session_a, session_b)] = high_df
        balanced_pair_tables[(session_a, session_b)] = balanced_df
        if not high_df.empty:
            combined_high_rows.append(high_df)
        if not balanced_df.empty:
            combined_balanced_rows.append(balanced_df)

    pairwise_matches_high = pd.concat(combined_high_rows, ignore_index=True) if combined_high_rows else pd.DataFrame(columns=PAIRWISE_MATCH_COLUMNS)
    pairwise_matches_balanced = pd.concat(combined_balanced_rows, ignore_index=True) if combined_balanced_rows else pd.DataFrame(columns=PAIRWISE_MATCH_COLUMNS)
    pairwise_matches_high.to_csv(output_dir / "pairwise_matches_high.csv", index=False)
    pairwise_matches_balanced.to_csv(output_dir / "pairwise_matches_balanced.csv", index=False)

    if save_candidates:
        candidate_table = pd.concat(candidate_rows, ignore_index=True) if candidate_rows else pd.DataFrame(columns=PAIRWISE_CANDIDATE_COLUMNS)
        candidate_table.to_csv(output_dir / CANDIDATE_TABLE, index=False)
    pairwise_serialization_seconds = time.perf_counter() - stage_start_seconds

    stage_start_seconds = time.perf_counter()
    tracks_high, edges_high = build_tracks_from_pair_tables(
        day_names=ordered_sessions,
        features_by_session=features_by_session,
        pair_tables=high_pair_tables,
        match_policy="high",
    )
    tracks_balanced, edges_balanced = build_tracks_from_pair_tables(
        day_names=ordered_sessions,
        features_by_session=features_by_session,
        pair_tables=balanced_pair_tables,
        match_policy="balanced",
    )

    cycle_summary_high, cycle_edge_checks_high = build_cycle_consistency_tables(
        day_names=ordered_sessions,
        pair_tables=high_pair_tables,
        tracks_table=tracks_high,
        match_policy="high",
    )
    cycle_summary_balanced, cycle_edge_checks_balanced = build_cycle_consistency_tables(
        day_names=ordered_sessions,
        pair_tables=balanced_pair_tables,
        tracks_table=tracks_balanced,
        match_policy="balanced",
    )
    tracks_high = summarize_track_cycle_metadata(tracks_high, cycle_edge_checks_high)
    tracks_balanced = summarize_track_cycle_metadata(tracks_balanced, cycle_edge_checks_balanced)

    tracks_high.to_csv(output_dir / "tracks_high.csv", index=False)
    tracks_balanced.to_csv(output_dir / "tracks_balanced.csv", index=False)
    cycle_summary_high.to_csv(output_dir / "cycle_consistency_high.csv", index=False)
    cycle_summary_balanced.to_csv(output_dir / "cycle_consistency_balanced.csv", index=False)
    cycle_edge_checks_high.to_csv(output_dir / "cycle_edge_checks_high.csv", index=False)
    cycle_edge_checks_balanced.to_csv(output_dir / "cycle_edge_checks_balanced.csv", index=False)
    edges_high.to_csv(output_dir / "track_edges_high.csv", index=False)
    edges_balanced.to_csv(output_dir / "track_edges_balanced.csv", index=False)

    track_length_summary = build_track_length_summary_table(
        pd.concat([tracks_high, tracks_balanced], ignore_index=True) if not tracks_high.empty or not tracks_balanced.empty else pd.DataFrame()
    )
    track_length_summary.to_csv(output_dir / "track_length_summary.csv", index=False)
    track_graph_seconds = time.perf_counter() - stage_start_seconds

    if registration_mode == "legacy":
        red_file_hashes = _hash_files(
            _optional_sha256_file, [record.red_image_path for record in records], pair_workers)
    else:
        red_file_hashes = [
            None if red_hashes[record.session_id] in ("missing", "unreadable") else red_hashes[record.session_id]
            for record in records
        ]
    green_file_hashes = _hash_files(
        lambda path: None if path is None else _sha256_file(path),
        [record.green_image_path for record in records],
        pair_workers,
    )
    input_hash_records = []
    for record, red_file_hash, green_file_hash in zip(records, red_file_hashes, green_file_hashes):
        input_hash_records.append(
            {
                "session_index": int(record.session_index),
                "session_id": record.session_id,
                "mask_path": str(record.mask_path),
                "mask_sha256": mask_hashes[record.session_id],
                "red_image_path": str(record.red_image_path) if record.red_image_path is not None else "",
                "green_image_path": str(record.green_image_path) if record.green_image_path is not None else "",
                "red_sha256": red_file_hash,
                "green_sha256": green_file_hash,
            }
        )

    warnings: list[str] = []
    qc_output_path = Path(qc_output_dir).resolve() if qc_output_dir is not None else qc_dir
    qc_status = "not_requested" if skip_qc else "pending"
    pair_timings = [
        {
            "day_a": session_a,
            "day_b": session_b,
            "pair_gap": int(session_by_id[session_b].session_index - session_by_id[session_a].session_index),
            "elapsed_sec": float(result.summary.get("elapsed_sec", 0.0)),
            **(result.timings_seconds or {}),
        }
        for (session_a, session_b), result in pair_results.items()
    ]
    pair_elapsed_lookup = {
        (str(row["day_a"]), str(row["day_b"])): float(row["elapsed_sec"])
        for row in pair_summaries
    }
    for row in pair_timings:
        row["elapsed_sec"] = pair_elapsed_lookup[(str(row["day_a"]), str(row["day_b"]))]

    run_log_payload = {
        "algorithm_version": MATCHER_ALGORITHM_VERSION,
        "run_started_utc": run_started_utc,
        "run_finished_utc": None,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "resolved_manifest_path": str(output_dir / "session_manifest_resolved.csv"),
        "output_dir": str(output_dir),
        "run_fingerprint": fingerprint,
        "spacing": asdict(spacing),
        "params": asdict(params),
        "max_pair_gap": int(max_pair_gap),
        "registration_mode": registration_mode,
        "registration_smoothing_um": float(registration_smoothing_um),
        "image_registration_algorithm_version": IMAGE_REGISTRATION_ALGORITHM_VERSION,
        "pair_workers": pair_workers,
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "git_commit": _git_commit(),
        "input_hashes": input_hash_records,
        "matching_status": "completed",
        "qc_status": qc_status,
        "qc_output_dir": str(qc_output_path),
        "qc_error_type": None,
        "qc_error": None,
        "row_counts": {
            "roi_features": int(len(roi_features)),
            "pairwise_summary": int(len(pairwise_summary)),
            "pairwise_transforms": int(len(pairwise_transforms)),
            "pairwise_matches_high": int(len(pairwise_matches_high)),
            "pairwise_matches_balanced": int(len(pairwise_matches_balanced)),
            "cycle_consistency_high": int(len(cycle_summary_high)),
            "cycle_consistency_balanced": int(len(cycle_summary_balanced)),
            "cycle_edge_checks_high": int(len(cycle_edge_checks_high)),
            "cycle_edge_checks_balanced": int(len(cycle_edge_checks_balanced)),
            "track_edges_high": int(len(edges_high)),
            "track_edges_balanced": int(len(edges_balanced)),
            "tracks_high": int(len(tracks_high)),
            "tracks_balanced": int(len(tracks_balanced)),
            "track_length_summary": int(len(track_length_summary)),
        },
        "output_paths": {
            **{Path(name).stem: str(output_dir / name) for name in MATCHING_TABLES},
            "qc_dir": str(qc_output_path),
        },
        "warnings": warnings,
        "runtime_profile": {
            "stage_durations_seconds": {
                "input_discovery_and_hashing": float(input_discovery_seconds),
                "feature_loading_and_serialization": float(feature_loading_seconds),
                "pairwise_candidate_transform_assignment": float(pairwise_processing_seconds),
                "pairwise_output_serialization": float(pairwise_serialization_seconds),
                "track_graph_construction_and_serialization": float(track_graph_seconds),
            },
            "pair_timings_seconds": pair_timings,
        },
    }
    if cache is not None:
        run_log_payload["result_cache"] = {
            "directory": str(cache.directory),
            "pairs_reused": pairs_reused,
            "pairs_calculated": len(session_pairs) - pairs_reused,
        }
    if registration_mode != "legacy":
        run_log_payload.update(
            {
                "registration_qc_path": str(output_dir / "pairwise_registration_qc.csv"),
                "registration_identity_conflicts_path": str(output_dir / "pairwise_registration_identity_conflicts.csv"),
                "registration_transform_dir": str(transform_dir),
                "registration_row_counts": {
                    "pairwise_registration_qc": int(len(registration_qc)),
                    "pairwise_registration_identity_conflicts": int(len(registration_conflicts)),
                },
            }
        )
    _export_json(output_dir / "run_log.json", run_log_payload)

    if not skip_qc:
        try:
            qc_artifacts = generate_matching_qc(
                DaywiseQCPlotConfig(
                    match_dir=output_dir,
                    output_dir=qc_output_path,
                    sample_limit=int(qc_max_examples),
                    review_seed=int(qc_random_seed),
                    include_skip_pairs=True,
                    image_format=str(qc_image_format),
                    dpi=int(qc_dpi),
                    max_examples_per_category=int(qc_max_examples),
                    max_total_examples=int(qc_max_total_examples),
                    generate_visual_examples=True,
                    random_seed=int(qc_random_seed),
                    workers=pair_workers,
                )
            )
            run_log_payload["qc_status"] = "completed"
            run_log_payload["qc_output_dir"] = str(qc_artifacts["output_dir"])
            run_log_payload["qc_artifacts"] = {key: str(value) for key, value in qc_artifacts.items()}
        except Exception as exc:
            run_log_payload["qc_status"] = "failed"
            run_log_payload["qc_error_type"] = type(exc).__name__
            run_log_payload["qc_error"] = str(exc)
            warnings.append("qc_failed")
            if require_qc_success:
                _export_json(output_dir / "run_log.json", run_log_payload)
                raise
        else:
            if qc_output_path != Path(qc_artifacts["output_dir"]):
                run_log_payload["qc_output_dir"] = str(qc_artifacts["output_dir"])
    run_log_payload["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    run_log_payload["runtime_profile"]["total_wall_seconds"] = float(time.perf_counter() - workflow_start_seconds)
    run_log_payload["warnings"] = warnings
    _export_json(output_dir / "run_log.json", run_log_payload)

    summary_lines = [
        "# Daywise ROI Matching",
        "",
        f"- Algorithm: `{MATCHER_ALGORITHM_VERSION}`",
        f"- Manifest: `{manifest_path}`",
        f"- Output directory: `{output_dir}`",
        f"- Sessions: `{len(records)}`",
        f"- Pair gap limit: `{max_pair_gap}`",
        f"- Pair workers: `{pair_workers}`",
        f"- Registration mode: `{registration_mode}`",
        f"- Registration smoothing (um): `{registration_smoothing_um:g}`",
        "",
        "Output counts:",
        f"- High pairwise matches: `{len(pairwise_matches_high)}`",
        f"- Balanced pairwise matches: `{len(pairwise_matches_balanced)}`",
        f"- High tracks: `{len(tracks_high)}`",
        f"- Balanced tracks: `{len(tracks_balanced)}`",
    ]
    (output_dir / "SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    total_duration_seconds = time.perf_counter() - run_start_seconds
    print(f"[{format_duration_seconds(total_duration_seconds)}] Daywise ROI matching completed", flush=True)
    return output_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Resolved session manifest CSV.")
    parser.add_argument("--output-dir", required=True, help="Directory for matcher outputs.")
    parser.add_argument("--xy-um-per-px", type=float, default=710.0 / 1024.0, help="XY pixel spacing in micrometers.")
    parser.add_argument("--z-um-per-plane", type=float, default=5.0, help="Z spacing in micrometers.")
    parser.add_argument("--max-pair-gap", type=int, default=2, help="Maximum allowed session gap for pairwise matching.")
    parser.add_argument("--pair-workers", type=int, default=1, help="Worker processes for sessions, session pairs and QC figures (default: 1).")
    parser.add_argument("--registration-mode", choices=REGISTRATION_MODES, default=DEFAULT_REGISTRATION_MODE, help=f"Pair registration method (default: {DEFAULT_REGISTRATION_MODE}).")
    parser.add_argument("--registration-smoothing-um", type=float, default=DEFAULT_LOCAL_SMOOTHING_UM, help="Local registration smoothing scale in micrometers.")
    parser.add_argument("--save-candidates", action="store_true", help="Write the full candidate table.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse a prior exact-matching output directory when possible.")
    parser.add_argument("--cache-dir", default=None, help="Folder with finished pairs to reuse; new pairs are added to it.")
    parser.add_argument("--skip-qc", action="store_true", help="Skip automatic QC generation after matching.")
    parser.add_argument("--qc-output-dir", default=None, help="Directory for automatic QC outputs.")
    parser.add_argument("--qc-image-format", default="png", help="Image format for QC figures.")
    parser.add_argument("--qc-dpi", type=int, default=150, help="DPI for QC figures.")
    parser.add_argument("--qc-max-examples", type=int, default=20, help="Maximum examples per QC category.")
    parser.add_argument("--qc-max-total-examples", type=int, default=100, help="Maximum total QC review examples.")
    parser.add_argument("--qc-random-seed", type=int, default=0, help="Random seed for QC sampling.")
    parser.add_argument("--require-qc-success", action="store_true", help="Fail the run if QC generation fails.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """CLI entry point."""

    args = parse_args(argv)
    spacing = VoxelSpacing(z_um=args.z_um_per_plane, y_um=args.xy_um_per_px, x_um=args.xy_um_per_px)
    output_dir = run_daywise_roi_matching(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        spacing=spacing,
        params=AffineOverlapParams(),
        registration_mode=str(args.registration_mode),
        registration_smoothing_um=float(args.registration_smoothing_um),
        max_pair_gap=args.max_pair_gap,
        pair_workers=args.pair_workers,
        save_candidates=bool(args.save_candidates),
        overwrite=bool(args.overwrite),
        resume=bool(args.resume),
        skip_qc=bool(args.skip_qc),
        qc_output_dir=args.qc_output_dir,
        qc_image_format=str(args.qc_image_format),
        qc_dpi=int(args.qc_dpi),
        qc_max_examples=int(args.qc_max_examples),
        qc_max_total_examples=int(args.qc_max_total_examples),
        qc_random_seed=int(args.qc_random_seed),
        require_qc_success=bool(args.require_qc_success),
        cache_dir=args.cache_dir,
    )
    print(f"output_dir={output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
