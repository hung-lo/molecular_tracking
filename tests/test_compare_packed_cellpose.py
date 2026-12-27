from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

pytest.importorskip("torch")
pytest.importorskip("cellpose")

from test_packed_cellpose_3d import _blob_flows, _blob_stack, _model
from tools import compare_packed_cellpose as tool


@pytest.fixture
def red_tif(tmp_path: Path) -> Path:
    path = tmp_path / "SecretMouse" / "red.tif"
    path.parent.mkdir()
    tifffile.imwrite(path, _blob_stack()[..., 0], photometric="minisblack")
    return path


def test_report_of_a_network_that_ignores_its_neighbours(red_tif, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tool, "_load_model", lambda: _model(_blob_flows))
    output = tmp_path / "result"
    # Gaps 0 and 7 round to the same layout, so only two packed runs are made.
    report = tool.main([
        str(red_tif), "--output", str(output), "--gaps", "0", "7", "23",
        "--batch-size", "4", "--min-size", "20", "--save-masks"])
    text = report.read_text()
    assert "SecretMouse" not in text and "Incomplete" not in text
    for gap, strips in ((7, 5), (23, 4)):
        assert f"| packed, gap {gap} | {strips} |" in text
        assert f"| packed, gap {gap} | 27 | 1.0000 | yes |" in text
        assert f"| packed, gap {gap} | 0.95 | 27 | 100.00% | 100.00% | 0 | 0 |" in text
    assert {path.name for path in output.iterdir()} == {
        "report.md", "mask_standard.tif", "mask_packed_gap7.tif", "mask_packed_gap23.tif"}
    assert tifffile.imread(output / "mask_standard.tif").max() == 27
    assert [path.name for path in red_tif.parent.iterdir()] == ["red.tif"]


def test_existing_output_folder_is_refused(red_tif, monkeypatch, capsys) -> None:
    monkeypatch.setattr(tool, "_load_model", lambda: pytest.fail("must stop before loading the model"))
    with pytest.raises(SystemExit):
        tool.main([str(red_tif), "--output", str(red_tif.parent)])
    assert "already exists" in capsys.readouterr().err


def test_first_result_survives_a_later_failure(tmp_path, monkeypatch) -> None:
    real_segment = tool._segment

    def fail_when_packed(model, image, layout, *args):
        if layout is not None:
            raise RuntimeError("out of memory")
        return real_segment(model, image, layout, *args)

    monkeypatch.setattr(tool, "_segment", fail_when_packed)
    with pytest.raises(RuntimeError, match="out of memory"):
        tool.compare(_model(_blob_flows), _blob_stack(), tmp_path / "result", gaps=[7],
                     batch_size=4, min_size=20, setup={})
    assert "1 of 2 runs finished" in (tmp_path / "result" / "report.md").read_text()


def test_stack_too_tall_to_pack_stops_before_any_run(tmp_path) -> None:
    with pytest.raises(ValueError, match="do not fit twice"):
        tool.compare(None, np.zeros((150, 300, 300, 1), np.uint16), tmp_path / "result", gaps=[7],
                     batch_size=4, min_size=20, setup={})
    assert not (tmp_path / "result").exists()
