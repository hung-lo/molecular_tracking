"""The match step on ready-made masks. Needs neither torch nor cellpose."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest
import tifffile

from cellpose_fakes import cell_centers, empty_labels, label_stack, red_stack
from tools import compare_cellpose_models as tool

ROOT = Path(__file__).resolve().parents[1]
SMALL, LARGE, BROKEN = tool.REFERENCE_VARIANT, tool.Variant("cpdino-vitb", 128), tool.Variant("cpdino", 384)


def _finish(comparison: tool.Comparison, variant: tool.Variant, session: int, radius: float) -> None:
    path = comparison.mask_path(variant, session)
    path.parent.mkdir(parents=True)
    tifffile.imwrite(path, label_stack(session, radius), photometric="minisblack", metadata={"axes": "ZYX"})
    tool._write_json(path.with_name("result.json"), {"mask_sha256": tool._sha256(path)})


def _comparison(tmp_path: Path, sessions: int) -> tool.Comparison:
    stacks = []
    for session in range(1, sessions + 1):
        stacks.append(tmp_path / f"SecretMouse_{session}.tif")
        tifffile.imwrite(stacks[-1], red_stack(session), photometric="minisblack")
    comparison = tool.open_comparison(tmp_path / "outputs" / "models", stacks, [SMALL, LARGE, BROKEN], 20)
    for session in comparison.sessions:
        _finish(comparison, SMALL, session, 5)
        _finish(comparison, LARGE, session, 8)
    _finish(comparison, BROKEN, 1, 5)
    return comparison


def test_match_runs_without_torch_and_cellpose(tmp_path) -> None:
    comparison = _comparison(tmp_path, 3)
    masks = {path: path.read_bytes() for path in comparison.folder.rglob("mask.tif")}
    code = f"""
import sys
class NotInstalled:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("torch", "cellpose"):
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, NotInstalled())
sys.argv = ["compare", "match", {str(comparison.folder)!r}, "--workers", "1"]
import runpy
runpy.run_path({str(ROOT / "tools" / "compare_cellpose_models.py")!r}, run_name="__main__")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=os.environ | {"MPLBACKEND": "Agg"}, cwd=tmp_path)
    assert done.returncode == 1, done.stderr  # one variant has unfinished masks

    reports = list(comparison.folder.glob("match_report_*.md"))
    assert len(reports) == 1, done.stderr
    report = reports[0].read_text()
    from affine_overlap_matcher import MATCHER_ALGORITHM_VERSION
    from image_registration import IMAGE_REGISTRATION_ALGORITHM_VERSION
    assert f"- Matcher: {MATCHER_ALGORITHM_VERSION}\n- Image registration: {IMAGE_REGISTRATION_ALGORITHM_VERSION}\n" in report
    assert "SecretMouse" not in report and str(tmp_path) not in report
    assert "- cpdino, 384 px: no finished mask for session 2, 3" in report

    cells = len(cell_centers())
    sections = report.split("## ")
    matched = [line.split(" | ") for line in sections[1].splitlines() if line.startswith("| cp")]
    assert [row[1] for row in matched] == ["1-2", "1-3", "2-3"] * 2
    for row in matched:
        assert int(row[2]) == int(row[3]) == cells
        share, chance, tight, chance_tight = (float(row[i].rstrip("% |")) for i in (5, 6, 8, 9))
        assert share > 95 and tight > 80
        assert chance < share and chance_tight < 10
    stages = [line for line in sections[2].splitlines() if line.startswith("| cp")]
    assert len(stages) == 6
    cycles = [line for line in sections[3].splitlines() if line.startswith("| cp")]
    assert len(cycles) == 2 and all(line.endswith("| 100.0% |") for line in cycles)
    assert {path: path.read_bytes() for path in comparison.folder.rglob("mask.tif")} == masks


def test_one_failed_variant_keeps_the_others_and_pairs_are_reused(tmp_path, monkeypatch, capsys) -> None:
    comparison = _comparison(tmp_path, 2)
    real = tool._match_variant

    def fail_for_large(comparison, variant, folder, workers):
        if variant == LARGE:
            raise RuntimeError(f"broken {tmp_path}")
        return real(comparison, variant, folder, workers)

    monkeypatch.setattr(tool, "_match_variant", fail_for_large)
    assert tool.main(["match", str(comparison.folder), "--workers", "1"]) == 1
    report = next(comparison.folder.glob("match_report_*.md")).read_text()
    assert "| cpsam_v2 | 1-2 |" in report and "Needs three sessions." in report
    assert "- cpdino-vitb, 128 px: matching failed (RuntimeError); see the console output" in report

    capsys.readouterr()
    monkeypatch.setattr(tool, "_match_variant", real)
    tool.main(["match", str(comparison.folder), "--workers", "1"])
    printed = capsys.readouterr().out
    assert "1 of 1 session pairs from" in printed  # cpsam_v2 came from the cache
    assert "| cpdino-vitb, 128 px | 1-2 |" in next(comparison.folder.glob("match_report_*.md")).read_text()


def test_chance_control_also_works_with_the_mask_only_alignment(tmp_path) -> None:
    comparison = _comparison(tmp_path, 2)
    tifffile.imwrite(comparison.red_path(2), red_stack(2)[:, :-10], photometric="minisblack")  # unusable
    comparison.plan["sessions"][1]["red_sha256"] = tool._sha256(comparison.red_path(2))
    tool._write_json(comparison.folder / tool.PLAN_FILE, comparison.plan)
    tool.main(["match", str(comparison.folder), "--workers", "1"])
    report = next(comparison.folder.glob("match_report_*.md")).read_text()
    assert "| cpsam_v2 | 1-2 | legacy (restricted_affine) | red_grid_incompatible" in report
    row = next(line for line in report.splitlines() if line.startswith("| cpsam_v2 | 1-2 | 1")).split(" | ")
    assert float(row[5].rstrip("%")) > 95 > 30 > float(row[6].rstrip("%"))


def test_changed_files_are_not_matched(tmp_path, monkeypatch) -> None:
    comparison = _comparison(tmp_path, 2)
    matched = []
    monkeypatch.setattr(tool, "_match_variant", lambda comparison, variant, *_: matched.append(variant) or {"pairs": [], "cycle": None})
    empty_labels(comparison.mask_path(LARGE, 2))
    assert tool.main(["match", str(comparison.folder)]) == 1
    assert matched == [SMALL]
    report = next(comparison.folder.glob("match_report_*.md")).read_text()
    assert "- cpdino-vitb, 128 px: no finished mask for session 2 (changed or removed after it was made: 2)" in report

    empty_labels(comparison.red_path(1))
    with pytest.raises(SystemExit, match="session_1/red.tif is missing or was changed"):
        tool.main(["match", str(comparison.folder)])
    assert matched == [SMALL]


def test_match_refuses_other_folders_and_single_sessions(tmp_path) -> None:
    with pytest.raises(SystemExit, match="not a comparison folder"):
        tool.main(["match", str(tmp_path)])
    comparison = _comparison(tmp_path, 1)
    with pytest.raises(SystemExit, match="at least two sessions"):
        tool.main(["match", str(comparison.folder)])
