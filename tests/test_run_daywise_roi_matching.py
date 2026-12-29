from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace

import pytest
import numpy as np
import pandas as pd
import tifffile

import run_daywise_roi_matching as runner
from affine_overlap_matcher import AffineOverlapParams, PairMatchResult, VoxelSpacing
from image_registration import ImageTransform
from image_registration import identity_conflicts
from run_daywise_roi_matching import _cycle_classified_conflicts, run_daywise_roi_matching


def _write_stack(path: Path, data: np.ndarray) -> None:
    tifffile.imwrite(path, data.astype(np.uint16))


def _build_dataset(tmp_path: Path) -> Path:
    mask = np.zeros((2, 3, 3), dtype=np.uint16)
    mask[0, 0, 0] = 1
    mask[0, 1, 1] = 2
    mask[1, 2, 2] = 3
    for day in ["20260511", "20260512", "20260513"]:
        _write_stack(tmp_path / f"{day}_mask.tif", mask)

    manifest = pd.DataFrame(
        [
            {
                "session_index": 0,
                "session_id": "20260511",
                "acquisition_date": "2026-05-11",
                "mask_path": str(tmp_path / "20260511_mask.tif"),
                "red_image_path": "",
                "green_image_path": "",
                "required": True,
            },
            {
                "session_index": 2,
                "session_id": "20260513",
                "acquisition_date": "2026-05-13",
                "mask_path": str(tmp_path / "20260513_mask.tif"),
                "red_image_path": "",
                "green_image_path": "",
                "required": True,
            },
            {
                "session_index": 1,
                "session_id": "20260512",
                "acquisition_date": "2026-05-12",
                "mask_path": str(tmp_path / "20260512_mask.tif"),
                "red_image_path": "",
                "green_image_path": "",
                "required": True,
            },
        ]
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest_path


def test_run_daywise_roi_matching_exports_required_tables(tmp_path: Path) -> None:
    manifest_path = _build_dataset(tmp_path)
    output_dir = run_daywise_roi_matching(
        manifest_path=manifest_path,
        output_dir=tmp_path / "match_out",
        spacing=VoxelSpacing(),
        params=AffineOverlapParams(),
        save_candidates=True,
        overwrite=True,
    )

    assert (output_dir / "session_manifest_resolved.csv").exists()
    assert (output_dir / "pairwise_summary.csv").exists()
    assert (output_dir / "tracks_high.csv").exists()
    assert (output_dir / "tracks_balanced.csv").exists()
    assert (output_dir / "pairwise_candidates.csv").exists()
    assert (output_dir / "qc").exists()
    assert (output_dir / "qc" / "qc_report.md").exists()

    pairwise_summary = pd.read_csv(output_dir / "pairwise_summary.csv")
    run_log = json.loads((output_dir / "run_log.json").read_text(encoding="utf-8"))

    assert pairwise_summary["elapsed_sec"].iloc[0] > 0
    assert run_log["matching_status"] == "completed"
    assert run_log["qc_status"] == "completed"
    assert run_log["row_counts"]["tracks_high"] > 0
    assert run_log["row_counts"]["tracks_balanced"] > 0
    assert run_log["output_paths"]["tracks_high"].endswith("tracks_high.csv")
    assert run_log["qc_output_dir"].endswith("qc")
    assert run_log["registration_mode"] == "image_affine_local"
    assert run_log["image_registration_algorithm_version"] == runner.IMAGE_REGISTRATION_ALGORITHM_VERSION
    registration_qc = pd.read_csv(output_dir / "pairwise_registration_qc.csv")
    assert set(registration_qc["selected_registration_stage"]) == {"legacy"}
    assert registration_qc["fallback_reason"].str.contains("red_image_missing").all()

@pytest.mark.parametrize("max_pair_gap", [0, -1, 3, 1.5])
def test_run_daywise_roi_matching_rejects_invalid_pair_gap_values(tmp_path: Path, max_pair_gap: float) -> None:
    manifest_path = _build_dataset(tmp_path)

    with pytest.raises(ValueError):
        run_daywise_roi_matching(
            manifest_path=manifest_path,
            output_dir=tmp_path / f"match_out_{max_pair_gap}",
            spacing=VoxelSpacing(),
            params=AffineOverlapParams(),
            max_pair_gap=max_pair_gap,
            overwrite=True,
        )


def test_pair_workers_preserve_exact_scientific_outputs(tmp_path: Path) -> None:
    manifest_path = _build_dataset(tmp_path)
    outputs = []
    for workers in (1, 2):
        outputs.append(run_daywise_roi_matching(
            manifest_path=manifest_path,
            output_dir=tmp_path / f"match_workers_{workers}",
            spacing=VoxelSpacing(),
            params=AffineOverlapParams(),
            pair_workers=workers,
            save_candidates=True,
            overwrite=True,
            skip_qc=True,
        ))

    scientific_csvs = [
        "roi_features.csv", "pairwise_transforms.csv", "pairwise_matches_high.csv",
        "pairwise_matches_balanced.csv", "pairwise_candidates.csv", "tracks_high.csv",
        "tracks_balanced.csv", "cycle_consistency_high.csv", "cycle_consistency_balanced.csv",
        "cycle_edge_checks_high.csv", "cycle_edge_checks_balanced.csv", "track_edges_high.csv",
        "track_edges_balanced.csv", "track_length_summary.csv", "session_manifest_resolved.csv",
    ]
    for filename in scientific_csvs:
        pd.testing.assert_frame_equal(pd.read_csv(outputs[0] / filename), pd.read_csv(outputs[1] / filename))
    left_summary = pd.read_csv(outputs[0] / "pairwise_summary.csv").drop(columns="elapsed_sec")
    right_summary = pd.read_csv(outputs[1] / "pairwise_summary.csv").drop(columns="elapsed_sec")
    pd.testing.assert_frame_equal(left_summary, right_summary)

    run_log = json.loads((outputs[1] / "run_log.json").read_text(encoding="utf-8"))
    assert run_log["pair_workers"] == 2
    assert len(run_log["runtime_profile"]["pair_timings_seconds"]) == 3


def _image_quality(**changes) -> dict[str, float]:
    return {
        "heldout_ncc": 1.0, "sample_overlap": 1.0, "affine_det": 1.0,
        "affine_singular_min": 1.0, "affine_singular_max": 1.0,
        "jacobian_min": 1.0, "jacobian_p01": 1.0, "jacobian_p99": 1.0,
        "displacement_p50_um": 0.0, "displacement_p95_um": 0.0, "displacement_p99_um": 0.0,
        **changes,
    }


def _build_image_dataset(tmp_path: Path) -> Path:
    shape = (9, 36, 36)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[1:3, 4:7, 4:7] = 1
    mask[4:6, 16:19, 16:19] = 2
    mask[6:8, 28:31, 28:31] = 3
    red = np.random.default_rng(7).normal(size=shape).astype(np.float32)
    manifest_rows = []
    for index, day in enumerate(("20260511", "20260512")):
        mask_path = tmp_path / f"{day}_mask.tif"
        red_path = tmp_path / f"{day}_red.tif"
        _write_stack(mask_path, mask)
        tifffile.imwrite(red_path, red)
        manifest_rows.append({
            "session_index": index,
            "session_id": day,
            "acquisition_date": f"2026-05-{11 + index:02d}",
            "mask_path": str(mask_path),
            "red_image_path": str(red_path),
            "green_image_path": "",
            "required": True,
        })
    manifest_path = tmp_path / "image_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    return manifest_path


def test_image_registration_mode_exports_qc_and_preserves_native_inputs(tmp_path: Path, monkeypatch) -> None:
    manifest_path = _build_image_dataset(tmp_path)
    before_mask = {path.name: path.read_bytes() for path in tmp_path.glob("*_mask.tif")}
    before_red = {path.name: path.read_bytes() for path in tmp_path.glob("*_red.tif")}

    def fake_fit(_a, _b, initial, _step):
        return ImageTransform(np.eye(3), np.zeros(3), method="image_affine"), {"optimizer_success": True}

    def fake_local(_a, _b, affine, _step, _spacing, *, smoothing_um):
        assert smoothing_um == 15.0
        return ImageTransform(affine.matrix, affine.offset, method="image_affine_local")

    def fake_quality(_a, _b, transform, _step, _spacing):
        return _image_quality(heldout_ncc=1.01 if transform.method == "image_affine_local" else 1.0)

    monkeypatch.setattr(runner, "fit_image_affine", fake_fit)
    monkeypatch.setattr(runner, "fit_smooth_field", fake_local)
    monkeypatch.setattr(runner, "image_quality", fake_quality)
    output_dir = run_daywise_roi_matching(
        manifest_path=manifest_path,
        output_dir=tmp_path / "image_out",
        registration_mode="image_affine_local",
        registration_smoothing_um=15.0,
        save_candidates=True,
        overwrite=True,
        skip_qc=True,
    )

    qc = pd.read_csv(output_dir / "pairwise_registration_qc.csv")
    assert qc.loc[0, "selected_registration_stage"] == "image_affine_local"
    assert qc.loc[0, "fallback_used"] is False or not bool(qc.loc[0, "fallback_used"])
    assert Path(qc.loc[0, "transform_path"]).exists()
    run_log = json.loads((output_dir / "run_log.json").read_text(encoding="utf-8"))
    assert run_log["registration_mode"] == "image_affine_local"
    assert run_log["registration_smoothing_um"] == 15.0
    assert run_log["run_fingerprint"]["image_registration_algorithm_version"] == runner.IMAGE_REGISTRATION_ALGORITHM_VERSION
    assert before_mask == {path.name: path.read_bytes() for path in tmp_path.glob("*_mask.tif")}
    assert before_red == {path.name: path.read_bytes() for path in tmp_path.glob("*_red.tif")}

    with pytest.raises(FileExistsError):
        run_daywise_roi_matching(
            manifest_path=manifest_path,
            output_dir=output_dir,
            registration_mode="legacy",
            resume=True,
            skip_qc=True,
        )

    def failed_local(*_args, **_kwargs):
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr(runner, "fit_smooth_field", failed_local)
    affine_fallback = run_daywise_roi_matching(
        manifest_path=manifest_path,
        output_dir=tmp_path / "affine_fallback_out",
        registration_mode="image_affine_local",
        overwrite=True,
        skip_qc=True,
    )
    affine_fallback_qc = pd.read_csv(affine_fallback / "pairwise_registration_qc.csv")
    assert set(affine_fallback_qc["selected_registration_stage"]) == {"image_affine"}
    assert affine_fallback_qc["fallback_reason"].str.contains("local_registration_error").all()

    def failed_affine(*_args, **_kwargs):
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr(runner, "fit_image_affine", failed_affine)
    legacy_fallback = run_daywise_roi_matching(
        manifest_path=manifest_path,
        output_dir=tmp_path / "legacy_fallback_out",
        registration_mode="image_affine_local",
        overwrite=True,
        skip_qc=True,
    )
    legacy_fallback_qc = pd.read_csv(legacy_fallback / "pairwise_registration_qc.csv")
    assert set(legacy_fallback_qc["selected_registration_stage"]) == {"legacy"}
    assert legacy_fallback_qc["fallback_reason"].str.contains("affine_registration_error").all()

    monkeypatch.setattr(runner, "IMAGE_REGISTRATION_ALGORITHM_VERSION", "changed-for-test")
    with pytest.raises(FileExistsError):
        run_daywise_roi_matching(
            manifest_path=manifest_path,
            output_dir=output_dir,
            registration_mode="image_affine_local",
            resume=True,
            skip_qc=True,
        )


@pytest.mark.parametrize(
    ("affine_overlap", "local_shift", "selected", "local_skipped"),
    [
        (1.0, 0.0, "image_affine_local", False),
        # The local field gets no credit for having been tried: it must keep the matches itself.
        (1.0, 30.0, "legacy", False),
        (0.5, 0.0, "legacy", True),
    ],
)
def test_local_field_is_tried_when_affine_only_loses_matches(
    tmp_path: Path, monkeypatch, affine_overlap: float, local_shift: float, selected: str, local_skipped: bool
) -> None:
    def fake_fit(_a, _b, _initial, _step):
        return ImageTransform(np.eye(3), np.array([0.0, 0.0, 30.0]), method="image_affine"), {"optimizer_success": True}

    def fake_local(_a, _b, affine, _step, _spacing, *, smoothing_um):
        return ImageTransform(affine.matrix, np.array([0.0, 0.0, local_shift]), method="image_affine_local")

    def fake_quality(_a, _b, transform, _step, _spacing):
        return {
            "image_affine": _image_quality(sample_overlap=affine_overlap),
            "image_affine_local": _image_quality(heldout_ncc=1.01),
        }.get(transform.method, _image_quality())

    monkeypatch.setattr(runner, "fit_image_affine", fake_fit)
    monkeypatch.setattr(runner, "fit_smooth_field", fake_local)
    monkeypatch.setattr(runner, "image_quality", fake_quality)
    output_dir = run_daywise_roi_matching(
        manifest_path=_build_image_dataset(tmp_path),
        output_dir=tmp_path / "out",
        registration_mode="image_affine_local",
        skip_qc=True,
    )

    qc = pd.read_csv(output_dir / "pairwise_registration_qc.csv", keep_default_na=False).iloc[0]
    assert qc["selected_registration_stage"] == selected
    reasons = qc["fallback_reason"].split(";")
    assert ("local_unavailable_affine_qc_failed" in reasons) is local_skipped
    assert ("match_count_decreased" in reasons) is (selected == "legacy")
    assert qc["direct_matches"] == 3


def test_cycle_evidence_falls_back_to_qc_valid_support_stage() -> None:
    baseline = pd.DataFrame(dict(label_a=[10], label_b=[101], dice=[.9], distance_um=[1.], area_ratio=[1.], ambiguity=[.1]))
    candidate = pd.DataFrame(dict(label_a=[10], label_b=[20]))
    conflicts = identity_conflicts(baseline, candidate)
    bridge = pd.DataFrame(dict(label_a=[1], label_b=[10]))
    direct = pd.DataFrame(dict(label_a=[1], label_b=[20]))
    empty = pd.DataFrame()
    result = lambda matches: SimpleNamespace(balanced_matches=matches)
    bundles = {
        ("A", "B"): {
            "results": {"image_affine": result(bridge)},
            "qc": {
                "image_affine": {"transform_reasons": []},
                "image_affine_local": {"transform_reasons": ["local_distortion"]},
            },
            "conflicts": {"image_affine": empty, "image_affine_local": empty},
        },
        ("A", "C"): {
            "results": {"image_affine": result(direct)},
            "qc": {
                "image_affine": {"transform_reasons": []},
                "image_affine_local": {"transform_reasons": ["local_distortion"]},
            },
            "conflicts": {"image_affine": empty, "image_affine_local": empty},
        },
        ("B", "C"): {
            "results": {"image_affine_local": result(candidate)},
            "qc": {"image_affine_local": {"transform_reasons": []}},
            "conflicts": {"image_affine_local": conflicts},
        },
    }

    classified, evidence_stage = _cycle_classified_conflicts(
        ("B", "C"), "image_affine_local", bundles, ["A", "B", "C"]
    )

    assert evidence_stage == "image_affine"
    assert classified.iloc[0].cycle_category == "new_supported_by_cycle"


def test_unusable_red_images_are_reported_per_session(tmp_path: Path) -> None:
    shape = (9, 40, 40)
    images = {
        "good": np.random.default_rng(0).integers(0, 1000, size=shape),
        "flat": np.full(shape, 7),
        "small": np.ones((9, 40, 39)),
    }
    for name, image in images.items():
        tifffile.imwrite(tmp_path / f"{name}.tif", image.astype(np.uint16), photometric="minisblack")
    (tmp_path / "broken.tif").write_bytes(b"not a tiff")
    reasons = {
        name: runner._prepare_red_image(path, shape, VoxelSpacing())[2]
        for name, path in {name: tmp_path / f"{name}.tif" for name in (*images, "broken", "absent")}.items()
    }
    assert reasons == {
        "good": None,
        "flat": "image_prepare_error",
        "small": "red_grid_incompatible",
        "broken": "red_image_load_error",
        "absent": "red_image_load_error",
    }
    assert runner._prepare_red_image(None, shape, VoxelSpacing())[2] == "red_image_missing"


def test_resume_restores_missing_outputs_and_adds_requested_candidates(tmp_path: Path, capsys) -> None:
    manifest_path = _build_dataset(tmp_path)
    settings = dict(registration_mode="legacy", skip_qc=True, resume=True)
    output_dir = run_daywise_roi_matching(manifest_path, tmp_path / "out", **settings)
    tracks = (output_dir / "tracks_balanced.csv").read_bytes()
    run_log = (output_dir / "run_log.json").read_bytes()

    run_daywise_roi_matching(manifest_path, output_dir, **settings)
    assert (output_dir / "run_log.json").read_bytes() == run_log  # complete, so nothing was redone

    (output_dir / "tracks_balanced.csv").unlink()
    capsys.readouterr()
    run_daywise_roi_matching(manifest_path, output_dir, **settings)
    assert "Missing: tracks_balanced.csv" in capsys.readouterr().out
    assert (output_dir / "tracks_balanced.csv").read_bytes() == tracks

    run_daywise_roi_matching(manifest_path, output_dir, save_candidates=True, **settings)
    assert (output_dir / "pairwise_candidates.csv").is_file()


def test_resume_notices_a_missing_transform_and_accepts_a_moved_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "fit_image_affine", lambda _a, _b, _initial, _step: (
        ImageTransform(np.eye(3), np.zeros(3), method="image_affine"), {"optimizer_success": True}))
    monkeypatch.setattr(runner, "image_quality", lambda *_args: _image_quality())
    manifest_path = _build_image_dataset(tmp_path)
    settings = dict(registration_mode="image_affine", skip_qc=True, resume=True)
    first = run_daywise_roi_matching(manifest_path, tmp_path / "first", **settings)
    moved = tmp_path / "moved"
    first.rename(moved)
    run_log = (moved / "run_log.json").read_bytes()
    run_daywise_roi_matching(manifest_path, moved, **settings)
    assert (moved / "run_log.json").read_bytes() == run_log

    transform = moved / "registration_transforms" / "pair_0000.npz"
    transform.unlink()
    run_daywise_roi_matching(manifest_path, moved, **settings)
    assert transform.is_file()


def _matches(pairs: dict[int, int]) -> pd.DataFrame:
    return pd.DataFrame(dict(label_a=list(pairs), label_b=list(pairs.values()), dice=.9, distance_um=1.,
                             area_ratio=1., ambiguity=.1))


def test_final_cycle_check_uses_both_neighboring_sessions() -> None:
    # B-C changed 1->1 to 1->2 and 3->3 to 3->4. A supports the old partner of 1, D the new one of 3.
    conflicts = identity_conflicts(_matches({1: 1, 3: 3}), _matches({1: 2, 3: 4}))
    results = {
        ("A", "B"): SimpleNamespace(balanced_matches=_matches({11: 1})),
        ("A", "C"): SimpleNamespace(balanced_matches=_matches({11: 1})),
        ("C", "D"): SimpleNamespace(balanced_matches=_matches({4: 40})),
        ("B", "D"): SimpleNamespace(balanced_matches=_matches({3: 40})),
    }
    check = runner._final_cycle_support
    assert check(("B", "C"), conflicts, results, ["A", "B", "C", "D"]) == (2, 1, 1)
    assert check(("B", "C"), conflicts, results, ["B", "C", "D"]) == (1, 0, 1)
    assert check(("B", "C"), conflicts.iloc[0:0], results, ["A", "B", "C", "D"]) == (0, 0, 0)
    assert check(("B", "D"), conflicts, results, ["A", "B", "C", "D"]) == (0, 0, 0)


def test_registration_qc_flags_an_exempt_alignment_for_review() -> None:
    old, new = _matches({1: 1}), _matches({1: 2, 3: 3})
    summary = {"transform_method": "legacy", "transform_residual_median_um": 1.5, "transform_residual_p95_um": 3.0}
    legacy = PairMatchResult(old, old, old, summary, ImageTransform(np.eye(3), np.zeros(3), method="legacy"))
    image = runner._registered_pair_result(
        legacy, new.assign(high_rule=True, balanced_rule=True, score=1.0),
        ImageTransform(np.eye(3), np.zeros(3)), {1: 0, 3: 0}, {2: 0, 3: 0})
    # The residual belongs to the mask-only fit, so it must not appear next to "image_affine".
    assert image.summary["transform_method"] == "image_affine"
    assert image.summary["transform_residual_median_um"] is None
    qc = dict(transform_reasons=[], n_anchors=100, strong_candidate_count=200, strong_reassigned_count=30,
              strong_lost_count=0, strong_retention_pct=70.)
    bundles = {("A", "B"): {"results": {"legacy": legacy, "image_affine": image}, "qc": {"image_affine": qc},
                            "conflicts": {"image_affine": identity_conflicts(old, new)}, "baseline_qc": None}}
    _results, table, _conflicts = runner._select_registration_results(bundles, ["A", "B"], "image_affine", 15.)
    row = table.iloc[0]
    assert row["selected_registration_stage"] == "image_affine"
    assert "strong_identity_disruption_widespread" in row["identity_warnings"]
    assert bool(row["identity_review_suggested"])
    assert row["final_cycle_triangles"] == 0


def test_resume_matches_again_when_registration_qc_is_incomplete(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(runner, "fit_image_affine", lambda _a, _b, _initial, _step: (
        ImageTransform(np.eye(3), np.zeros(3), method="image_affine"), {"optimizer_success": True}))
    monkeypatch.setattr(runner, "image_quality", lambda *_args: _image_quality())
    manifest_path = _build_image_dataset(tmp_path)
    settings = dict(registration_mode="image_affine", skip_qc=True, resume=True)
    output = run_daywise_roi_matching(manifest_path, tmp_path / "out", **settings)
    path = output / "pairwise_registration_qc.csv"
    complete = pd.read_csv(path)
    for incomplete, message in (
        (complete.drop(columns="identity_review_suggested"), "column identity_review_suggested"),
        (complete.iloc[1:], "registration QC of "),
        (complete.iloc[:0], "registration QC of "),
    ):
        incomplete.to_csv(path, index=False)
        capsys.readouterr()
        run_daywise_roi_matching(manifest_path, output, **settings)
        assert message in capsys.readouterr().out
        pd.testing.assert_frame_equal(pd.read_csv(path), complete)


def test_overwrite_removes_tables_that_describe_the_earlier_matching(tmp_path: Path) -> None:
    manifest_path = _build_dataset(tmp_path)
    settings = dict(registration_mode="legacy", skip_qc=True)
    output = run_daywise_roi_matching(manifest_path, tmp_path / "out", save_candidates=True, **settings)
    (output / "tracks_graph.csv").write_text("old")
    (output / "my_notes.csv").write_text("mine")
    run_daywise_roi_matching(manifest_path, output, overwrite=True, **settings)
    assert not (output / "tracks_graph.csv").exists()
    assert not (output / "pairwise_candidates.csv").exists()
    assert (output / "my_notes.csv").read_text() == "mine"
