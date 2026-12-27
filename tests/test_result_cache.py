from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

import result_cache
from affine_overlap_matcher import VoxelSpacing
from result_cache import ResultCache
from run_daywise_roi_matching import run_daywise_roi_matching

SPACING = VoxelSpacing(z_um=2.0, y_um=1.0, x_um=1.0)


def _write_sessions(folder: Path, count: int = 4) -> Path:
    """Write ``count`` sessions of blob-shaped ROIs that shift a little every day."""

    shape = (10, 64, 64)
    grid = np.indices(shape)
    lines = ["session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required"]
    for index in range(count):
        mask, red = np.zeros(shape, dtype=np.uint16), np.full(shape, 100.0)
        rng = np.random.default_rng(3)
        for label in range(1, 21):
            center = (rng.uniform(2, 7), rng.uniform(8, 56) + index, rng.uniform(8, 56) - index)
            squared = ((grid[0] - center[0]) / 1.5) ** 2 + sum(
                ((axis - middle) / 3.5) ** 2 for axis, middle in zip(grid[1:], center[1:]))
            mask[(squared < 1) & (mask == 0)] = label
            red += (400 + 60 * label) * np.exp(-squared)
        tifffile.imwrite(folder / f"s{index}_mask.tif", mask)
        tifffile.imwrite(folder / f"s{index}_red.tif", red.astype(np.uint16))
        lines.append(
            f"{index},s{index},2026-01-0{index + 1},{folder / f's{index}_mask.tif'},{folder / f's{index}_red.tif'},,true"
        )
    manifest = folder / f"manifest_{count}.csv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _match(manifest: Path, output: Path, cache: Path | None, **settings) -> tuple[int, int] | None:
    run_daywise_roi_matching(manifest, output, spacing=SPACING, skip_qc=True, cache_dir=cache, **settings)
    counts = json.loads((output / "run_log.json").read_text(encoding="utf-8")).get("result_cache")
    return None if counts is None else (counts["pairs_reused"], counts["pairs_calculated"])


def _assert_same_tables(first: Path, second: Path) -> None:
    names = sorted(path.name for path in first.glob("*.csv"))
    assert names and names == sorted(path.name for path in second.glob("*.csv"))
    for name in names:
        if name == "pairwise_summary.csv":  # the only table with a run time
            first_table, second_table = (
                pd.read_csv(folder / name).drop(columns="elapsed_sec") for folder in (first, second))
            pd.testing.assert_frame_equal(first_table, second_table, check_exact=True)
        else:  # some tables name files in their own folder
            first_text, second_text = (
                (folder / name).read_text(encoding="utf-8").replace(str(folder), "") for folder in (first, second))
            assert first_text == second_text, name


def test_reused_pairs_give_the_same_tables_and_new_sessions_only_add_their_own(tmp_path: Path) -> None:
    three, four = _write_sessions(tmp_path, 3), _write_sessions(tmp_path, 4)
    cache = tmp_path / "cache"
    assert _match(four, tmp_path / "plain", None) is None
    assert _match(three, tmp_path / "three", cache) == (0, 3)
    assert _match(four, tmp_path / "added", cache, pair_workers=2) == (3, 2)
    assert _match(four, tmp_path / "again", cache) == (5, 0)
    _assert_same_tables(tmp_path / "plain", tmp_path / "added")
    _assert_same_tables(tmp_path / "plain", tmp_path / "again")


def test_changed_inputs_settings_code_or_files_are_calculated_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, cache = _write_sessions(tmp_path, 3), tmp_path / "cache"
    assert _match(manifest, tmp_path / "first", cache) == (0, 3)
    assert _match(manifest, tmp_path / "smoothing", cache, registration_smoothing_um=20.0) == (0, 3)

    entry = sorted(cache.glob("pair_*.npz"))[0]
    entry.write_bytes(entry.read_bytes()[:2000])
    reused = [_match(manifest, tmp_path / f"damaged_{smoothing}", cache, registration_smoothing_um=smoothing)
              for smoothing in (15.0, 20.0)]
    assert sorted(reused) == [(2, 1), (3, 0)]
    _assert_same_tables(tmp_path / "first", tmp_path / "damaged_15.0")

    red_path = tmp_path / "s2_red.tif"
    tifffile.imwrite(red_path, tifffile.imread(red_path) + 1)
    assert _match(manifest, tmp_path / "image", cache) == (1, 2)

    identity = result_cache.code_identity()
    monkeypatch.setattr(
        "run_daywise_roi_matching.code_identity", lambda: {**identity, "affine_overlap_matcher.py": "edited"})
    assert _match(manifest, tmp_path / "code", cache) == (0, 3)


def test_results_of_a_failed_step_are_not_reused(tmp_path: Path) -> None:
    manifest, cache = _write_sessions(tmp_path, 3), tmp_path / "cache"
    (tmp_path / "s2_red.tif").write_bytes(b"not an image")
    assert _match(manifest, tmp_path / "first", cache) == (0, 3)
    assert _match(manifest, tmp_path / "second", cache) == (1, 2)


def test_a_cache_that_cannot_be_written_does_not_stop_matching(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("in the way", encoding="utf-8")
    manifest = _write_sessions(tmp_path, 2)
    assert _match(manifest, tmp_path / "out", blocked / "cache") == (0, 1)
    assert "Could not save a result for reuse" in capsys.readouterr().out


def test_values_come_back_with_the_same_types(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"label": [3, 9], "x": np.float32([0.1, np.nan]), "name": ["a", None], "ok": [True, False],
         "count": pd.array([1, None], dtype="Int64"), "mixed": [1, "b"]},
    ).set_index("label", drop=False)
    value = {"table": table, "named": table.set_index("name"), "empty": pd.DataFrame(), "scalar": np.float32(0.1), "missing": pd.NA,
             "list": [None, True, 2, 0.1, "text"], "array": np.arange(6, dtype=np.int16).reshape(2, 3)}
    cache = ResultCache(tmp_path / "cache")
    assert cache.load("test", {"a": 1}) is None
    assert cache.save("test", {"a": 1}, value)
    loaded = cache.load("test", {"a": 1})
    assert cache.load("test", {"a": 2}) is None
    pd.testing.assert_frame_equal(loaded["table"], table, check_exact=True)
    assert loaded["table"].to_csv() == table.to_csv()
    pd.testing.assert_frame_equal(loaded["named"], value["named"], check_exact=True)
    assert loaded["empty"].empty and loaded["missing"] is pd.NA and loaded["list"] == value["list"]
    assert loaded["scalar"] == value["scalar"] and loaded["scalar"].dtype == np.float32
    np.testing.assert_array_equal(loaded["array"], value["array"], strict=True)
