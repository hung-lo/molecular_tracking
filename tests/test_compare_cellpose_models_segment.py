from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from cellpose_fakes import SHAPE, FakeNet, cell_centers, empty_labels, fake_model, red_stack
from tools import compare_cellpose_models as tool

ROOT = Path(__file__).resolve().parents[1]


def test_variants_and_batch_sizes() -> None:
    variants = [tool.parse_variant(text) for text in tool.DEFAULT_VARIANTS]
    assert [variant.folder for variant in variants] == [
        "cpsam_v2", "cpdino-vitb_384", "cpdino-vitb_256", "cpdino-vitb_128", "cpdino_384"]
    assert [variant.batch_size(32) for variant in variants] == [32, 14, 32, 128, 14]
    assert tool.parse_variant("cpdino").tile == 384
    for wrong in ("cpsam_v2:128", "cpdino:100", "cpdino:32", "cpdino:x", "cyto3"):
        with pytest.raises(argparse.ArgumentTypeError):
            tool.parse_variant(wrong)


def test_outlines_follow_the_mask_and_leave_the_image_unchanged_elsewhere() -> None:
    red = np.array([[0, 50, 100, 100]], np.uint16)
    labels = np.array([[0, 7, 7, 0]], np.uint16)
    picture = tool._outlines(red, labels, low=0, high=100, scale=(1, 3))
    yellow = (picture == (0, 255, 255)).all(axis=2)[0]  # BGR
    assert np.flatnonzero(yellow).tolist() == [2, 8]  # last column before each change of label
    assert picture[0, [0, 4, 7, 10], 0].tolist() == [0, 127, 255, 255]


# --- With Cellpose's own code and a fake network ----------------------------------------------

@pytest.fixture
def cellpose_core():
    pytest.importorskip("torch")
    return pytest.importorskip("cellpose.core")


@pytest.mark.parametrize("tile", [64, 128, 256, 384])
def test_cellpose_handles_a_41_row_side_view_with_any_tile_size(cellpose_core, tile) -> None:
    import torch

    seen = []

    class SameImage(FakeNet):
        def __call__(self, x):
            seen.append(tuple(x.shape[2:]))
            return x.expand(-1, 3, -1, -1), torch.zeros((len(x), 256))

    image = np.random.default_rng(0).random((3, 41, 768, 1), np.float32)
    output, _ = cellpose_core.run_net(SameImage(0), image, batch_size=5, bsize=tile)
    assert set(seen) == {(tile, tile)}
    np.testing.assert_allclose(output, np.repeat(image, 3, axis=3), atol=1e-5)


@pytest.fixture
def stacks(tmp_path: Path) -> list[Path]:
    paths = []
    for session in (1, 2):
        path = tmp_path / "SecretMouse" / f"day{session}" / "red.tif"
        path.parent.mkdir(parents=True)
        tifffile.imwrite(path, red_stack(session), photometric="minisblack")
        paths.append(path)
    return paths


@pytest.fixture
def fake_cellpose(cellpose_core, tmp_path, monkeypatch):
    """Use fake models and temporary folders for models and outputs; returns the models that were loaded."""
    from cellpose import models

    loaded = []

    def load(name):
        loaded.append(fake_model(name))
        return loaded[-1]

    monkeypatch.setattr(models, "MODEL_DIR", tmp_path / "models")  # not the ones on this computer
    monkeypatch.setattr(tool, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(tool, "_load_model", load)
    monkeypatch.setattr(tool, "_require_gpu", lambda: None)
    monkeypatch.setattr(tool, "check_dino", lambda: None)
    return loaded


def _segment(stacks: list[Path], *options: str) -> int:
    return tool.main(["segment", *map(str, stacks), "--batch-size", "4", "--min-size", "20", *options])


def test_segment_then_resume(stacks, fake_cellpose, tmp_path, monkeypatch, capsys) -> None:
    before = {path: path.read_bytes() for path in stacks}
    variants = ["--variants", "cpdino-vitb:256", "cpdino-vitb:128"]
    assert _segment(stacks, *variants) == 0
    printed = capsys.readouterr().out
    assert "3 variants x 2 stacks = 6 runs; 0 already finished, 6 to do" in printed
    assert "cpdino-vitb (0.34 GB)" in printed

    # One load per model, and tiles and batches as planned.
    assert [model.pretrained_model for model in fake_cellpose] == ["cpsam_v2", "cpdino-vitb"]
    assert {tile for tile, _ in fake_cellpose[0].net.tiles} == {256}
    assert {tile for tile, _ in fake_cellpose[1].net.tiles} == {256, 128}
    assert max(batch for tile, batch in fake_cellpose[1].net.tiles if tile == 128) == 16

    folder = tmp_path / "outputs" / tool.DEFAULT_NAME
    comparison = tool.Comparison(folder)
    result = comparison.result(tool.Variant("cpdino-vitb", 128), 2)
    masks = tifffile.imread(folder / "session_2" / "cpdino-vitb_128" / "mask.tif")
    assert masks.shape == SHAPE and result["cells"] == len(cell_centers()) == masks.max()
    assert result["foreground_share"] == pytest.approx((masks > 0).mean())
    assert result["median_volume_voxels"] == np.median(np.bincount(masks.ravel())[1:])
    assert set(result["seconds"]) == {"XY", "XZ", "YZ", "total"}
    assert result["agreement"]["thresholds"][0]["matched"] == result["cells"]
    assert result["median_volume_voxels"] > comparison.result(tool.REFERENCE_VARIANT, 2)["median_volume_voxels"]
    pictures = [path.read_bytes() for path in sorted(folder.glob("session_1/*/overlay_xy.png"))]
    assert len(pictures) == 3 and all(picture[16:24] == pictures[0][16:24] for picture in pictures)  # same size

    report = (folder / "segment_report.md").read_text()
    assert "6 of 6 runs finished" in report and "Failed" not in report
    for path in folder.rglob("*"):
        if path.suffix in (".md", ".json"):
            assert "SecretMouse" not in path.read_text() and str(tmp_path) not in path.read_text()
    assert {path: path.read_bytes() for path in stacks} == before
    assert sorted(path.name for path in stacks[0].parent.iterdir()) == ["red.tif"]

    # Everything is finished, so nothing may be loaded or changed.
    monkeypatch.setattr(tool, "_load_model", lambda name: pytest.fail("finished runs must be reused"))
    monkeypatch.setattr(tool, "check_dino", lambda: pytest.fail("no DINO run is left"))
    times = {path: path.stat().st_mtime_ns for path in folder.rglob("mask.tif")}
    assert _segment(stacks, "--variants", "cpsam_v2") == 0
    assert "6 already finished, 0 to do" in capsys.readouterr().out
    assert {path: path.stat().st_mtime_ns for path in folder.rglob("mask.tif")} == times


def test_stopped_run_continues_where_it_stopped(stacks, fake_cellpose, monkeypatch, capsys) -> None:
    real, calls = tool._segment_stack, []

    def stop_at_third(*args):
        calls.append(args)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(tool, "_segment_stack", stop_at_third)
    with pytest.raises(KeyboardInterrupt):
        _segment(stacks, "--variants", "cpdino-vitb:128")
    capsys.readouterr()
    assert _segment(stacks, "--variants", "cpdino-vitb:128") == 0
    assert "2 already finished, 2 to do" in capsys.readouterr().out
    assert len(calls) == 5


def test_failed_variant_keeps_the_others_and_is_retried(stacks, fake_cellpose, tmp_path, monkeypatch, capsys) -> None:
    good_load = tool._load_model

    def load(name):
        if name == "cpdino":
            raise OSError(f"cannot read {tmp_path}/SecretMouse/model")
        model = good_load(name)
        call = type(model.net).__call__

        class OutOfMemory(FakeNet):
            def __call__(self, x):
                if x.shape[2] == 256 and name == "cpdino-vitb":
                    raise RuntimeError("CUDA out of memory")
                return call(self, x)

        model.net.__class__ = OutOfMemory
        return model

    monkeypatch.setattr(tool, "_load_model", load)
    variants = ["--variants", "cpdino:384", "cpdino-vitb:256", "cpdino-vitb:128"]
    assert _segment(stacks[:1], *variants) == 1
    report = (tmp_path / "outputs" / tool.DEFAULT_NAME / "segment_report.md").read_text()
    assert "2 of 4 runs finished" in report
    assert "- cpdino, 384 px, session 1: OSError: see the console output" in report
    assert "- cpdino-vitb, 256 px, session 1: RuntimeError: CUDA out of memory" in report
    assert "SecretMouse" not in report
    assert "| cpdino-vitb, 128 px | 1 | 0.5 |" in report

    capsys.readouterr()
    monkeypatch.setattr(tool, "_load_model", good_load)
    assert _segment(stacks[:1], *variants) == 0
    assert "2 already finished, 2 to do" in capsys.readouterr().out
    report = (tmp_path / "outputs" / tool.DEFAULT_NAME / "segment_report.md").read_text()
    assert "4 of 4 runs finished" in report and "Failed" not in report


@pytest.mark.parametrize("change", [lambda path: path.write_bytes(path.read_bytes()[:-100]), empty_labels, Path.unlink])
def test_changed_mask_is_segmented_again(stacks, fake_cellpose, tmp_path, capsys, change) -> None:
    variants = ["--variants", "cpdino-vitb:256"]
    assert _segment(stacks[:1], *variants) == 0
    folder = tmp_path / "outputs" / tool.DEFAULT_NAME
    mask, report = folder / "session_1" / "cpdino-vitb_256" / "mask.tif", folder / "segment_report.md"
    labels, before = tifffile.imread(mask), report.read_text()
    change(mask)
    capsys.readouterr()
    assert _segment(stacks[:1], *variants) == 0
    printed = capsys.readouterr().out
    assert "1 already finished, 1 to do" in printed
    assert "The mask of cpdino-vitb, 256 px, session 1 was changed or removed" in printed
    np.testing.assert_array_equal(tifffile.imread(mask), labels)
    assert report.read_text().split("## Cells")[1] == before.split("## Cells")[1]


def test_agreement_is_left_out_while_the_reference_is_missing(stacks, fake_cellpose, tmp_path, monkeypatch) -> None:
    variants = ["--variants", "cpdino-vitb:256"]
    folder = tmp_path / "outputs" / tool.DEFAULT_NAME

    def agreement() -> str:
        return (folder / "segment_report.md").read_text().split("## Agreement")[1].split("## ")[0]

    assert _segment(stacks, *variants) == 0
    complete = agreement()
    assert complete.count("| cpdino-vitb, 256 px | 1 |") == 3 and "no finished cpsam_v2 run" not in complete

    empty_labels(folder / "session_1" / "cpsam_v2" / "mask.tif")
    good_load = tool._load_model

    def broken_load(name):
        raise OSError("broken")

    monkeypatch.setattr(tool, "_load_model", broken_load)
    assert _segment(stacks, *variants) == 1
    assert "| cpdino-vitb, 256 px | 1 |" not in agreement() and agreement().count("| cpdino-vitb, 256 px | 2 |") == 3
    assert "Session 1: no finished cpsam_v2 run to compare with." in agreement()

    monkeypatch.setattr(tool, "_load_model", good_load)
    assert _segment(stacks, *variants) == 0
    assert agreement() == complete


def test_model_file_is_checked_after_a_download(stacks, fake_cellpose, tmp_path, monkeypatch, capsys) -> None:
    weights, good_load = tmp_path / "models" / "cpsam_v2", tool._load_model
    weights.parent.mkdir()

    def download(content):
        def load(name):
            (weights.parent / name).write_bytes(content)
            return good_load(name)
        return load

    monkeypatch.setattr(tool, "_load_model", download(b"first"))
    assert _segment(stacks, "--variants", "cpsam_v2") == 0
    folder = tmp_path / "outputs" / tool.DEFAULT_NAME
    (folder / "session_2" / "cpsam_v2" / "mask.tif").unlink()
    weights.unlink()
    monkeypatch.setattr(tool, "_load_model", download(b"other"))
    capsys.readouterr()
    assert _segment(stacks, "--variants", "cpsam_v2") == 1
    assert "cpsam_v2, session 2: ValueError: cellpose_models has finished runs made with another cpsam_v2 model file" in (
        folder / "segment_report.md").read_text()
    assert "do not say which model file" not in capsys.readouterr().out

    weights.unlink()
    monkeypatch.setattr(tool, "_load_model", download(b"first"))
    assert _segment(stacks, "--variants", "cpsam_v2") == 0


def test_runs_without_a_recorded_model_file_are_named(stacks, fake_cellpose, capsys) -> None:
    assert _segment(stacks[:1], "--variants", "cpsam_v2") == 0  # the fake models have no file
    assert "do not say which model file" not in capsys.readouterr().out
    assert _segment(stacks[:1], "--variants", "cpsam_v2", "--plan-only") == 0
    assert "do not say which model file they used (cpsam_v2)" in capsys.readouterr().out


def test_finished_runs_with_another_batch_size_are_named(stacks, fake_cellpose, capsys) -> None:
    assert _segment(stacks[:1], "--variants", "cpsam_v2") == 0
    assert "are kept" not in capsys.readouterr().out
    assert _segment(stacks[:1], "--variants", "cpdino-vitb:256", "--batch-size", "2") == 0
    printed = capsys.readouterr().out
    assert "cpsam_v2: tile 256, batch size 2 (finished runs used 4 and are kept)" in printed
    assert "cpdino-vitb, 256 px: tile 256, batch size 2\n" in printed
    assert "use --name for a new comparison" in printed
    assert "| cpsam_v2 | 1 | 4 |" in printed and "| cpdino-vitb, 256 px | 1 | 2 |" in printed


@pytest.mark.parametrize("options", [[], ["--plan-only"]])
def test_runs_of_another_environment_or_model_file_are_not_mixed(
    stacks, fake_cellpose, tmp_path, monkeypatch, options
) -> None:
    weights = tmp_path / "models" / "cpsam_v2"
    weights.parent.mkdir()
    weights.write_bytes(b"first")
    assert _segment(stacks[:1], "--variants", "cpsam_v2") == 0
    folder = tmp_path / "outputs" / tool.DEFAULT_NAME
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    environment = tool._environment()
    for key in environment:
        monkeypatch.setattr(tool, "_environment", lambda key=key: environment | {key: "other"})
        with pytest.raises(SystemExit, match="this environment has other.*use --name"):
            _segment(stacks[:1], *options)
    monkeypatch.setattr(tool, "_environment", lambda: environment)
    weights.write_bytes(b"again")
    with pytest.raises(SystemExit, match="another cpsam_v2 model file.*use --name"):
        _segment(stacks[:1], *options)
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == before


def test_missing_dinov3_stops_before_anything_runs(stacks, fake_cellpose, tmp_path, monkeypatch) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(tool, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(tool, "_load_model", lambda name: pytest.fail("must stop before loading a model"))
    # The exact module, because blocking only its parent does nothing once it has been imported.
    monkeypatch.setitem(sys.modules, "dinov3.hub.backbones", None)
    with pytest.raises(SystemExit) as stopped:
        _segment(stacks)
    assert tool.DINO_INSTALL in str(stopped.value) and "Nothing was segmented" in str(stopped.value)
    assert not (tmp_path / "outputs").exists()


def test_plan_only_writes_nothing(stacks, fake_cellpose, tmp_path, capsys) -> None:
    assert _segment(stacks, "--plan-only") == 0
    assert "5 variants x 2 stacks = 10 runs" in capsys.readouterr().out
    assert fake_cellpose == [] and not (tmp_path / "outputs").exists()


def test_folder_of_another_comparison_is_refused(stacks, fake_cellpose, tmp_path) -> None:
    assert _segment(stacks[:1], "--variants", "cpsam_v2") == 0
    for paths, options in (([stacks[1]], []), (stacks, []), (stacks[:1], ["--min-size", "30"])):
        for extra in ([], ["--plan-only"]):
            with pytest.raises(SystemExit, match="use --name"):
                _segment(paths, "--variants", "cpsam_v2", *options, *extra)
    foreign = tmp_path / "outputs" / "foreign"
    foreign.mkdir()
    (foreign / "mask.tif").write_text("keep")
    with pytest.raises(SystemExit, match="not a comparison folder"):
        _segment(stacks[:1], "--name", "foreign")
    assert [path.name for path in foreign.iterdir()] == ["mask.tif"]
    for name in ("..", "a/b"):
        with pytest.raises(SystemExit):
            _segment(stacks[:1], "--name", name)
    with pytest.raises(SystemExit, match="given twice"):
        _segment([stacks[0], stacks[0]], "--name", "new")


def test_segment_needs_no_pipeline_packages(cellpose_core, stacks, tmp_path) -> None:
    """The Cellpose environment may lack pandas, scikit-image, matplotlib and networkx."""
    code = f"""
import sys
for name in ("pandas", "skimage", "matplotlib", "networkx"):
    sys.modules[name] = None
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / "tests")!r}]
from pathlib import Path
from cellpose_fakes import fake_model
from tools import compare_cellpose_models as tool
tool.OUTPUTS, tool._load_model, tool._require_gpu = Path({str(tmp_path / "outputs")!r}), fake_model, lambda: None
sys.exit(tool.main(["segment", {str(stacks[0])!r}, "--variants", "cpsam_v2", "--batch-size", "4", "--min-size", "20"]))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ)
    assert done.returncode == 0, done.stderr
    assert "1 of 1 runs finished" in done.stdout
