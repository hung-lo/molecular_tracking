import numpy as np
import pandas as pd
import json
from pathlib import Path
import shutil
import pytest

from fucci_reference import aggregate_equal_mouse_reference, build_dead_reference


def test_reference_aggregation_weights_mice_equally() -> None:
    sessions = pd.DataFrame({
        "mouse_id": ["dead1", "dead1", "dead1", "dead2"],
        "residual_robust_sd_log2": [0.1, 0.2, 0.3, 0.5],
    })
    mice, reference = aggregate_equal_mouse_reference(sessions)
    assert np.isclose(mice.set_index("mouse_id").loc["dead1", "median_session_robust_sd_log2"], 0.2)
    assert np.isclose(reference, 0.35)


def _reference_run(tmp_path: Path, mouse_id: str, seed: int) -> Path:
    root = tmp_path / mouse_id
    extraction = root / "extraction"
    extraction.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for session_index, session_id in enumerate(("s0", "s1")):
        for roi in range(60):
            red = 20 + roi
            rows.append({"session_id": session_id, "session_index": session_index, "day": session_index, "acquisition_date": f"2026-01-{session_index + 1:02d}", "elapsed_days": session_index, "red": red, "green": 5 + 0.25 * red + rng.normal(0, 0.5), "ratio_qc_pass": True})
    path = extraction / "matched_session_population_roi_metrics.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    (extraction / "run_log.json").write_text(json.dumps({"analysis_version": "0.3.1", "normalization": {"population": "all_valid_session_rois"}}))
    (root / "run_manifest.json").write_text(json.dumps({"project": {"mouse_id": mouse_id, "laser_nm": 1050}, "manifest": {"session_ids": ["s0", "s1"]}}))
    return root


def test_build_dead_reference_writes_equal_mouse_reference_bundle(tmp_path: Path) -> None:
    output = tmp_path / "reference"
    reference = build_dead_reference([_reference_run(tmp_path, "Dead_1", 1), _reference_run(tmp_path, "Dead_2", 2)], output)
    assert reference["schema_version"] == "fucci_dead_color_reference_v1"
    assert reference["spread"]["reference_robust_sd_log2"] > 0
    assert len(reference["reference_runs"]) == 2
    assert (output / "fucci_dead_reference_sessions.csv").is_file()
    assert (output / "plots/dead_reference_robust_sd_by_session.png").is_file()


def test_build_dead_reference_allows_one_run_when_requested(tmp_path: Path) -> None:
    run = _reference_run(tmp_path, "Dead_single", 3)
    with pytest.raises(ValueError, match="At least two"):
        build_dead_reference([run], tmp_path / "reference_default")
    reference = build_dead_reference([run], tmp_path / "reference_single", allow_single_reference_mouse=True)
    assert reference["reference_runs"][0]["mouse_id"] == "Dead_single"


def test_reference_overwrite_rejects_input_or_filesystem_root(tmp_path: Path) -> None:
    first = _reference_run(tmp_path, "Dead_1", 1)
    second = _reference_run(tmp_path, "Dead_2", 2)
    with pytest.raises(ValueError, match="overlap input"):
        build_dead_reference([first, second], first, overwrite=True)
    with pytest.raises(ValueError, match="dangerous"):
        build_dead_reference([first, second], "/", overwrite=True)


def test_reference_needs_every_session_and_only_replaces_a_reference(tmp_path: Path) -> None:
    first = _reference_run(tmp_path, "Dead_1", 1)
    second = _reference_run(tmp_path, "Dead_2", 2)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.csv").write_text("mine")
    with pytest.raises(ValueError, match="not an earlier output"):
        build_dead_reference([first, second], unrelated, overwrite=True)
    assert (unrelated / "keep.csv").read_text() == "mine"
    build_dead_reference([first, second], tmp_path / "reference")
    build_dead_reference([first, second], tmp_path / "reference", overwrite=True)

    path = second / "extraction" / "matched_session_population_roi_metrics.csv"
    table = pd.read_csv(path)
    table.loc[table["session_id"].eq("s0") | (table.groupby("session_id").cumcount() < 10)].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Session s1: Modal fit requires at least 50"):
        build_dead_reference([first, second], tmp_path / "strict")


def test_reference_rejects_absent_and_repeated_sessions(tmp_path: Path) -> None:
    first = _reference_run(tmp_path, "Dead_1", 1)
    second = _reference_run(tmp_path, "Dead_2", 2)
    copy = tmp_path / "Dead_1_again"
    shutil.copytree(first, copy)
    with pytest.raises(ValueError, match="Session s0 of Dead_1 is in more than one reference run"):
        build_dead_reference([first, second, copy], tmp_path / "reference")

    path = second / "extraction" / "matched_session_population_roi_metrics.csv"
    table = pd.read_csv(path)
    table.loc[table["session_id"].eq("s0")].to_csv(path, index=False)
    sessions = pd.DataFrame({"session_id": ["s0", "s1"], "required": [True, True]})
    sessions.to_csv(second / "extraction" / "session_manifest_resolved.csv", index=False)
    with pytest.raises(ValueError, match="no ROIs for required sessions: s1"):
        build_dead_reference([first, second], tmp_path / "reference")
    # A session that was never required may be absent.
    sessions.assign(required=[True, False]).to_csv(second / "extraction" / "session_manifest_resolved.csv", index=False)
    assert build_dead_reference([first, second], tmp_path / "reference")["spread"]["n_reference_sessions"] == 3


def test_failed_reference_keeps_the_earlier_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = [_reference_run(tmp_path, "Dead_1", 1), _reference_run(tmp_path, "Dead_2", 2)]
    output = tmp_path / "reference"
    build_dead_reference(runs, output)
    before = (output / "fucci_dead_color_reference.json").read_bytes()

    def fail(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("fucci_reference.plot_dead_reference_residuals", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        build_dead_reference(runs, output, overwrite=True)
    assert (output / "fucci_dead_color_reference.json").read_bytes() == before
