"""Compare Cellpose models with cpsam_v2 on one to three red stacks of the same mouse.

Two steps, because Cellpose and the matcher run in different environments:

    python tools/compare_cellpose_models.py segment red_1.tif red_2.tif red_3.tif
    python tools/compare_cellpose_models.py match

``segment`` needs only the packages that Cellpose installs. ``match`` needs only the pipeline's
packages. Both write to one folder, outputs/cellpose_models by default, and nowhere else. Running the
same command again continues where it stopped. Reports name the stacks session 1, 2 and 3 and leave
out input paths, because folder names identify the mouse and session.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from segmentation.mask_comparison import compare_label_masks

OUTPUTS = ROOT / "outputs"
DEFAULT_NAME = "cellpose_models"
PLAN_FILE = "comparison.json"
DO_NOT_MIX = "Their times and masks should not be mixed; use --name for a new comparison."

# Download sizes in GB, from the server that Cellpose 4.2.1.1 uses.
MODEL_SIZES_GB = {"cpsam_v2": 1.23, "cpdino": 1.21, "cpdino-vitb": 0.34, "cpsam": 1.23}
REFERENCE = "cpsam_v2"
DEFAULT_VARIANTS = ("cpsam_v2", "cpdino-vitb:384", "cpdino-vitb:256", "cpdino-vitb:128", "cpdino:384")
DINO_INSTALL = "python -m pip install git+https://github.com/facebookresearch/dinov3"
IOU_THRESHOLDS = (0.5, 0.75, 0.95)

# Same spacing as the matcher's defaults.
Z_UM, XY_UM = 5.0, 710.0 / 1024.0
# A shift this large separates every cell from its true partner: the matcher ignores partners more
# than 10 um away, and the cells are smaller than this.
CHANCE_SHIFT_UM = 25.0


# --- Variants and the comparison folder -------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    model: str
    tile: int

    @property
    def is_dino(self) -> bool:
        return self.model.startswith("cpdino")

    @property
    def label(self) -> str:
        return f"{self.model}, {self.tile} px" if self.is_dino else self.model

    @property
    def folder(self) -> str:
        return f"{self.model}_{self.tile}" if self.is_dino else self.model

    def batch_size(self, at_256: int) -> int:
        """Tiles per batch covering the same area as ``at_256`` tiles of 256 pixels."""
        return max(1, at_256 * 256 ** 2 // self.tile ** 2)


def parse_variant(text: str) -> Variant:
    """Read ``model`` or ``model:tile``, for example ``cpdino-vitb:256``."""
    model, _, tile_text = text.partition(":")
    if model not in MODEL_SIZES_GB:
        raise argparse.ArgumentTypeError(f"unknown model {model!r}; choose from {', '.join(MODEL_SIZES_GB)}")
    default = 384 if model.startswith("cpdino") else 256
    try:
        tile = int(tile_text) if tile_text else default
    except ValueError:
        raise argparse.ArgumentTypeError(f"tile size must be a whole number: {text!r}") from None
    if not model.startswith("cpdino") and tile != 256:
        raise argparse.ArgumentTypeError(f"{model} only supports tiles of 256 pixels")
    if tile < 64 or tile % 16:
        raise argparse.ArgumentTypeError("tile size must be a multiple of 16 and at least 64")
    return Variant(model, tile)


REFERENCE_VARIANT = Variant(REFERENCE, 256)


def _sha256(path: Path) -> str:
    """Hash the file's contents, every time: size and modification time can survive an edit on Windows."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> None:
    """Replace the file in one step, so a stopped run never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write_json(path: Path, value: object) -> None:
    _write_text(path, json.dumps(value, indent=2))


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _code_version() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Comparison:
    """The comparison folder: a plan, a copy of each red stack, and one folder per finished run."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.plan = _read_json(folder / PLAN_FILE)
        if not isinstance(self.plan, dict) or "sessions" not in self.plan:
            raise ValueError(f"not a comparison folder (no readable {PLAN_FILE}): {folder}")

    @property
    def variants(self) -> list[Variant]:
        return [Variant(**item) for item in self.plan["variants"]]

    @property
    def sessions(self) -> range:
        return range(1, len(self.plan["sessions"]) + 1)

    def red_path(self, session: int) -> Path:
        return self.folder / f"session_{session}" / "red.tif"

    def run_folder(self, variant: Variant, session: int) -> Path:
        return self.folder / f"session_{session}" / variant.folder

    def mask_path(self, variant: Variant, session: int) -> Path:
        return self.run_folder(variant, session) / "mask.tif"

    def result(self, variant: Variant, session: int) -> dict | None:
        """The finished run, or None if its mask is not the one that was measured.

        result.json is written last, after the mask.
        """
        result = _read_json(self.run_folder(variant, session) / "result.json")
        mask = self.mask_path(variant, session)
        return result if result and mask.is_file() and _sha256(mask) == result["mask_sha256"] else None

    def finished(self) -> dict[tuple[Variant, int], dict]:
        runs = ((variant, session) for variant in self.variants for session in self.sessions)
        return {run: result for run in runs if (result := self.result(*run))}

    def lost_its_mask(self, variant: Variant, session: int) -> bool:
        """Whether a run was finished, but its mask has since been changed or removed."""
        return ((self.run_folder(variant, session) / "result.json").is_file()
                and self.result(variant, session) is None)

    def failure(self, variant: Variant, session: int) -> str | None:
        failed = _read_json(self.run_folder(variant, session) / "failure.json")
        return failed["message"] if failed else None


# --- Step 1: segment --------------------------------------------------------------------------

def _stack_shape(path: Path) -> tuple[int, ...]:
    with tifffile.TiffFile(path) as tif:
        return tuple(tif.series[0].shape)


def plan_comparison(folder: Path, stacks: list[Path], min_size: int) -> dict:
    """Describe the stacks and settings. Raises ValueError if ``folder`` was made from others. Writes nothing."""
    shapes = {_stack_shape(path) for path in stacks}
    if len(shapes) != 1 or len(next(iter(shapes))) != 3:
        raise ValueError("all stacks must be Z x Y x X with the same shape")
    hashes = [_sha256(path) for path in stacks]
    if len(set(hashes)) != len(hashes):
        raise ValueError("the same stack was given twice")
    plan = {
        "min_size": min_size, "shape": list(shapes.pop()),
        "sessions": [{"red_sha256": digest} for digest in hashes],
    }
    if folder.exists():
        existing = Comparison(folder)
        if any(existing.plan.get(key) != value for key, value in plan.items()):
            raise ValueError(
                f"{folder.name} was made from other stacks, another order or another --min-size; "
                "use --name for a new comparison")
    return plan


def open_comparison(folder: Path, stacks: list[Path], variants: list[Variant], min_size: int) -> Comparison:
    """Create the folder, or continue in it if it was made from the same stacks and settings."""
    plan = plan_comparison(folder, stacks, min_size)
    if folder.exists():
        variants = list(dict.fromkeys([*Comparison(folder).variants, *variants]))
    else:
        folder.mkdir(parents=True)
    _write_json(folder / PLAN_FILE, plan | {"variants": [asdict(variant) for variant in variants]})
    comparison = Comparison(folder)
    for session, (source, planned) in enumerate(zip(stacks, plan["sessions"]), start=1):
        target = comparison.red_path(session)
        if target.is_file() and _sha256(target) == planned["red_sha256"]:
            continue
        target.parent.mkdir(exist_ok=True)
        temporary = target.with_name("red.tif.tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    return comparison


def check_dino() -> str | None:
    """Return why Cellpose cannot use its DINO models, or None if it can."""
    try:
        from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16  # noqa: F401  as cellpose.vit does
    except Exception as error:  # a broken install can raise anything
        return f"{type(error).__name__}: {error}"
    return None


def _require_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch found no NVIDIA GPU; this comparison needs one.")


def _environment() -> dict[str, str]:
    """What a run's time and masks depend on, besides its own settings."""
    import torch
    from cellpose.version import version as cellpose_version

    return {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
            "cellpose": cellpose_version, "torch": torch.__version__}


def _check_weights(model: str, finished: dict[tuple[Variant, int], dict], name: str) -> str | None:
    """Return the hash of the model file, or None if it is not here yet.

    Raises ValueError if finished runs used another file.
    """
    from cellpose import models

    path = Path(models.MODEL_DIR) / model
    if not path.is_file():
        return None
    weights = _sha256(path)
    known = {result.get("weights_sha256") for (variant, _), result in finished.items() if variant.model == model}
    if known - {None, weights}:
        raise ValueError(f"{name} has finished runs made with another {model} model file. {DO_NOT_MIX}")
    return weights


def _refuse_mixed_runs(finished: dict[tuple[Variant, int], dict], name: str) -> None:
    """Stop if new runs would be compared with runs of another environment or model file."""
    if not finished:
        return
    now = _environment()
    for key, label in (("cellpose", "Cellpose"), ("torch", "PyTorch"), ("gpu", "GPU")):
        others = sorted({result[key] for result in finished.values()} - {now[key]})
        if others:
            raise SystemExit(f"{name} has finished runs made with {label} {', '.join(others)}, "
                             f"but this environment has {now[key]}. {DO_NOT_MIX}")
    for model in dict.fromkeys(variant.model for variant, _ in finished):
        try:
            _check_weights(model, finished, name)
        except ValueError as error:
            raise SystemExit(str(error)) from None
    unknown = dict.fromkeys(variant.model for (variant, _), result in finished.items() if not result.get("weights_sha256"))
    if unknown:
        print(f"Some finished runs do not say which model file they used ({', '.join(unknown)}), so it cannot be "
              "checked. If that matters, use --name for a new comparison.")


def _load_model(name: str) -> Any:
    from cellpose import models

    return models.CellposeModel(gpu=True, pretrained_model=name)


def _missing_model_files(names: list[str]) -> tuple[Path, list[str]]:
    from cellpose import models

    return Path(models.MODEL_DIR), [name for name in names if not (Path(models.MODEL_DIR) / name).exists()]


def _release_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _timed_views() -> Iterator[list[float]]:
    """Time each call of ``cellpose.core.run_net``: XY, XZ and YZ, in this order."""
    from cellpose import core

    original, seconds = core.run_net, []

    def timed(*args, **kwargs):
        started = time.perf_counter()
        result = original(*args, **kwargs)  # returns NumPy arrays, so the GPU has finished
        seconds.append(time.perf_counter() - started)
        return result

    core.run_net = timed
    try:
        yield seconds
    finally:
        core.run_net = original


def _segment_stack(model: Any, image: np.ndarray, tile: int, batch_size: int, min_size: int) -> tuple[np.ndarray, dict]:
    """Segment with the notebooks' settings; return masks, times and peak GPU memory."""
    import torch

    _release_gpu_memory()
    cuda, gib = torch.cuda.is_available(), 1024 ** 3
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with _timed_views() as views:
        started = time.perf_counter()
        masks = model.eval(
            image, do_3D=True, z_axis=0, channel_axis=3, min_size=min_size, batch_size=batch_size, bsize=tile,
        )[0]
        total = time.perf_counter() - started
    if len(views) != 3:
        raise RuntimeError(f"expected 3 views, Cellpose ran {len(views)}; is this version supported?")
    return masks, {
        "seconds": {"XY": views[0], "XZ": views[1], "YZ": views[2], "total": total},
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib if cuda else None,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib if cuda else None,
    }


def _outlines(red: np.ndarray, labels: np.ndarray, low: float, high: float, scale: tuple[int, int]) -> np.ndarray:
    """Red plane in gray with one-pixel yellow cell outlines, enlarged by ``scale``. BGR."""
    def enlarge(plane):
        return plane.repeat(scale[0], axis=0).repeat(scale[1], axis=1)

    gray = np.clip((red.astype(np.float32) - low) / max(high - low, 1) * 255, 0, 255).astype(np.uint8)
    picture = np.repeat(enlarge(gray)[..., None], 3, axis=2)
    large = enlarge(labels)
    edge = np.zeros(large.shape, bool)
    edge[:-1] |= large[:-1] != large[1:]
    edge[:, :-1] |= large[:, :-1] != large[:, 1:]
    picture[edge] = (0, 255, 255)
    return picture


def save_overlays(folder: Path, red: np.ndarray, masks: np.ndarray, size: int = 384) -> None:
    """Outline the masks on a central XY and a central XZ crop; the crops depend only on the shape."""
    import cv2

    depth, height, width = red.shape
    y0, x0 = max(0, (height - size) // 2), max(0, (width - size) // 2)
    columns = slice(x0, x0 + size)
    crops = {
        "xy": ((depth // 2, slice(y0, y0 + size), columns), (2, 2)),
        "xz": ((slice(None), height // 2, columns), (max(1, round(2 * Z_UM / XY_UM)), 2)),
    }
    for name, (crop, scale) in crops.items():
        low, high = np.percentile(red[crop], (1, 99.5))
        ok, png = cv2.imencode(".png", _outlines(red[crop], masks[crop], low, high, scale))
        if not ok:
            raise RuntimeError("could not encode an overlay image")
        (folder / f"overlay_{name}.png").write_bytes(png.tobytes())


def _save_run(comparison: Comparison, variant: Variant, session: int, masks: np.ndarray, measured: dict) -> None:
    folder = comparison.run_folder(variant, session)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").unlink(missing_ok=True)
    sizes = np.bincount(masks.ravel())[1:]
    sizes = sizes[sizes > 0]
    temporary = folder / "mask.tif.tmp"
    tifffile.imwrite(
        temporary, masks.astype(np.uint16 if masks.max() <= np.iinfo(np.uint16).max else np.uint32, copy=False),
        photometric="minisblack", metadata={"axes": "ZYX"})
    mask_path = comparison.mask_path(variant, session)
    os.replace(temporary, mask_path)
    save_overlays(folder, tifffile.imread(comparison.red_path(session)), masks)
    _write_json(folder / "result.json", measured | {
        "cells": len(sizes),
        "foreground_share": float(sizes.sum() / masks.size),
        "median_volume_voxels": float(np.median(sizes)) if len(sizes) else None,
        "mask_sha256": _sha256(mask_path),
    })
    (folder / "failure.json").unlink(missing_ok=True)


def _record_failure(comparison: Comparison, variant: Variant, session: int, error: Exception) -> None:
    """Keep a short message for the report, without folder names, and print the full error."""
    traceback.print_exc()
    text = (str(error).strip().splitlines() or [""])[0][:300]
    if "/" in text or "\\" in text:
        text = "see the console output"
    folder = comparison.run_folder(variant, session)
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / "failure.json", {"message": f"{type(error).__name__}: {text}"})


def _add_missing_comparisons(comparison: Comparison) -> None:
    """Compare each finished mask with the reference mask of the same session, once."""
    for session in comparison.sessions:
        reference = comparison.result(REFERENCE_VARIANT, session)
        reference_mask = None
        for variant in comparison.variants:
            result = comparison.result(variant, session)
            if variant == REFERENCE_VARIANT or not reference or not result:
                continue
            if result.get("reference_sha256") == reference["mask_sha256"]:
                continue
            if reference_mask is None:
                reference_mask = tifffile.imread(comparison.mask_path(REFERENCE_VARIANT, session))
            agreement = compare_label_masks(
                reference_mask, tifffile.imread(comparison.mask_path(variant, session)), IOU_THRESHOLDS)
            result |= {"agreement": asdict(agreement), "reference_sha256": reference["mask_sha256"]}
            _write_json(comparison.run_folder(variant, session) / "result.json", result)


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    alignment = ["---" if index == 0 else "---:" for index in range(len(header))]
    return ["| " + " | ".join(map(str, row)) + " |" for row in (header, alignment, *rows)]


def _number(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _percent(value: float) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.1%}"


def render_segment_report(comparison: Comparison) -> str:
    runs = [(variant, session, comparison.result(variant, session))
            for variant in comparison.variants for session in comparison.sessions]
    finished = [(variant, session, result) for variant, session, result in runs if result]
    reference = {session: result for variant, session, result in finished if variant == REFERENCE_VARIANT}
    shape = " x ".join(map(str, comparison.plan["shape"]))
    lines = [
        "# Cellpose models compared: segmentation", "",
        f"{len(finished)} of {len(runs)} runs finished. Stack size (Z, Y, X): {shape}. "
        f"Minimum cell size: {comparison.plan['min_size']} voxels.", ""]
    for key, name in (("gpu", "GPU"), ("cellpose", "Cellpose"), ("torch", "PyTorch"), ("code_version", "Code version")):
        lines.append(f"- {name}: {', '.join(sorted({str(result[key]) for *_, result in finished})) or 'n/a'}")
    lines += [
        "", "There is no ground truth here. A difference from cpsam_v2 does not say which result is right.",
        "", "## Time and GPU memory", "",
        "Loading the model and the first GPU batch are not included. Other is normalization, merging the",
        "views and computing masks. Relative time is the total divided by that of cpsam_v2 on the same stack.", ""]
    rows = []
    for variant, session, result in finished:
        seconds = result["seconds"]
        views = [seconds["XY"], seconds["XZ"], seconds["YZ"]]
        relative = seconds["total"] / reference[session]["seconds"]["total"] if session in reference else None
        rows.append([
            variant.label, session, result["batch_size"], *map(_number, views),
            _number(seconds["total"] - sum(views)), _number(seconds["total"]), _number(relative, 2),
            _number(result["peak_allocated_gib"], 2), _number(result["peak_reserved_gib"], 2)])
    lines += _table(["Variant", "Session", "Batch size", "XY (s)", "XZ (s)", "YZ (s)", "Other (s)", "Total (s)",
                     "Relative time", "Peak allocated (GiB)", "Peak reserved (GiB)"], rows)
    lines += ["", "## Cells", ""]
    lines += _table(
        ["Variant", "Session", "Cells", "Foreground share", "Median volume (voxels)"],
        [[variant.label, session, result["cells"], f"{result['foreground_share']:.2%}",
          _number(result["median_volume_voxels"], 0)] for variant, session, result in finished])
    lines += [
        "", "## Agreement with cpsam_v2", "",
        "Cells matched one-to-one with cpsam_v2 on the same stack, as a share of the cells of each side.", ""]
    rows = []
    for variant, session, result in finished:
        # Without the reference mask it was made from, a saved comparison is out of date.
        if session not in reference or result.get("reference_sha256") != reference[session]["mask_sha256"]:
            continue
        for match in result["agreement"]["thresholds"]:
            rows.append([
                variant.label, session, match["iou_threshold"], match["matched"],
                _percent(match["reference_share"]), _percent(match["candidate_share"]),
                match["unmatched_reference"], match["unmatched_candidate"]])
    lines += _table(["Variant", "Session", "IoU at least", "Matched", "Share of cpsam_v2 cells", "Share of variant cells",
                     "Unmatched cpsam_v2", "Unmatched variant"], rows)
    missing = [str(session) for session in comparison.sessions if session not in reference]
    if missing:
        lines += ["", f"Session {', '.join(missing)}: no finished cpsam_v2 run to compare with."]
    failures = [(variant, session, message) for variant, session, result in runs
                if not result and (message := comparison.failure(variant, session))]
    if failures:
        lines += ["", "## Failed runs", "", "Running the same command again retries them.", ""]
        lines += [f"- {variant.label}, session {session}: {message}" for variant, session, message in failures]
    lines += ["", "## Outlines", "", "The same crops for every variant: the middle plane, and the middle row in XZ.", ""]
    for session in comparison.sessions:
        done = [variant for variant, other, _ in finished if other == session]
        if not done:
            continue
        lines += [f"### Session {session}", "", "| Variant | XY | XZ |", "|---|---|---|"]
        for variant in done:
            folder = f"session_{session}/{variant.folder}"
            lines.append(f"| {variant.label} | ![XY]({folder}/overlay_xy.png) | ![XZ]({folder}/overlay_xz.png) |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _update_segment_report(comparison: Comparison) -> Path:
    _add_missing_comparisons(comparison)
    path = comparison.folder / "segment_report.md"
    _write_text(path, render_segment_report(comparison))
    return path


def _run_pending(comparison: Comparison, batch_at_256: int) -> None:
    """Run what is missing. One failed run or model does not stop the others."""
    from cellpose import core
    from cellpose.io import imread_3D

    finished = comparison.finished()
    pending = [(variant, session) for variant in comparison.variants for session in comparison.sessions
               if (variant, session) not in finished]
    setup = _environment() | {"code_version": _code_version()}
    number = 0
    for name in dict.fromkeys(variant.model for variant, _ in pending):
        model, load_error, warm_tile, weights = None, None, None, None
        try:
            model = _load_model(name)
            weights = _check_weights(name, finished, comparison.folder.name)  # it may just have been downloaded
        except Exception as error:
            load_error = error
        for variant, session in [item for item in pending if item[0].model == name]:
            number += 1
            print(f"Run {number} of {len(pending)}: {variant.label}, session {session}", flush=True)
            batch_size = variant.batch_size(batch_at_256)
            try:
                if load_error is not None:
                    raise load_error
                image = imread_3D(str(comparison.red_path(session)))
                if warm_tile != variant.tile:
                    # The first batch of a tile size includes one-time GPU setup.
                    core._forward(model.net, np.zeros((batch_size, image.shape[3], variant.tile, variant.tile), np.float32))
                    warm_tile = variant.tile
                masks, measured = _segment_stack(
                    model, image, variant.tile, batch_size, comparison.plan["min_size"])
                _save_run(comparison, variant, session, masks, measured | setup | {
                    "batch_size": batch_size, "weights_sha256": weights})
                print(f"  {measured['seconds']['total']:.1f} s", flush=True)
            except Exception as error:
                _record_failure(comparison, variant, session, error)
                print("  failed; continuing with the next run", flush=True)
            _update_segment_report(comparison)
        model = None
        _release_gpu_memory()


def run_segment(args: argparse.Namespace) -> int:
    for path in args.red_tifs:
        if not path.is_file():
            raise SystemExit(f"file not found: {path}")
    if len(args.red_tifs) > 3:
        raise SystemExit("give one to three stacks")
    folder = OUTPUTS / args.name
    try:
        plan_comparison(folder, args.red_tifs, args.min_size)
        existing = Comparison(folder) if folder.exists() else None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    variants = list(dict.fromkeys([*(existing.variants if existing else []), REFERENCE_VARIANT, *args.variants]))
    sessions = range(1, len(args.red_tifs) + 1)
    runs = [(variant, session) for variant in variants for session in sessions]
    finished = existing.finished() if existing else {}
    pending = [run for run in runs if run not in finished]
    _refuse_mixed_runs(finished, folder.name)

    print(f"Planned: {len(variants)} variants x {len(sessions)} stacks = {len(runs)} runs; "
          f"{len(finished)} already finished, {len(pending)} to do.")
    other_batch_size = False
    for variant in variants:
        batch_size = variant.batch_size(args.batch_size)
        used = sorted({result["batch_size"] for (ran, _), result in finished.items() if ran == variant} - {batch_size})
        other_batch_size |= bool(used)
        print(f"  {variant.label}: tile {variant.tile}, batch size {batch_size}"
              + (f" (finished runs used {', '.join(map(str, used))} and are kept)" if used else ""))
    if other_batch_size:
        print("To time those runs with the new batch size, use --name for a new comparison.")
    for variant, session in pending:
        if existing and existing.lost_its_mask(variant, session):
            print(f"The mask of {variant.label}, session {session} was changed or removed after it was made. "
                  "It will be segmented again.")
    print("For scale: one cpsam_v2 run of a 41 x 768 x 1536 stack took about 5.5 minutes on an RTX 3080 Ti. "
          "Times of the other models are not known.")

    if any(variant.is_dino for variant, _ in pending):
        problem = check_dino()
        if problem:
            raise SystemExit(
                f"\nThe cpdino models need DINOv3, which cannot be imported here ({problem}).\n"
                f"Install it in this environment (needs Git), then run the same command again:\n\n    {DINO_INSTALL}\n\n"
                "Nothing was segmented.")
    model_folder, missing = _missing_model_files(list(dict.fromkeys(variant.model for variant, _ in pending)))
    if missing:
        print(f"Cellpose will download these model files to {model_folder}: "
              + ", ".join(f"{name} ({MODEL_SIZES_GB[name]:.2f} GB)" for name in missing))
    _require_gpu()
    if args.plan_only:
        return 0

    try:
        comparison = open_comparison(folder, args.red_tifs, variants, args.min_size)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    _run_pending(comparison, args.batch_size)
    report = _update_segment_report(comparison)
    unfinished = sum(comparison.result(variant, session) is None for variant in variants for session in sessions)
    print(f"\n{report.read_text(encoding='utf-8')}\nReport: {report}")
    if unfinished:
        print(f"{unfinished} runs did not finish. Run the same command again to retry only those.")
    return 1 if unfinished else 0


# --- Step 2: match ----------------------------------------------------------------------------

def _tight(matches):
    """Matches whose masks overlap closely: the matcher's own rule for a strong existing match."""
    return matches[(matches.dice >= 0.65) & (matches.distance_um <= 3)
                   & (matches.area_ratio >= 0.55) & (matches.ambiguity <= 0.7)]


def _write_manifest(comparison: Comparison, variant: Variant, path: Path) -> None:
    rows = ["session_index,session_id,acquisition_date,mask_path,red_image_path,green_image_path,required"]
    for session in comparison.sessions:
        mask, red = comparison.mask_path(variant, session), comparison.red_path(session)
        # The matcher needs a date; only the order matters here.
        rows.append(f"{session - 1},session_{session},2000-01-0{session},"
                    f"{os.path.relpath(mask, path.parent)},{os.path.relpath(red, path.parent)},,true")
    _write_text(path, "\n".join(rows) + "\n")


def _chance_matches(comparison: Comparison, variant: Variant, output: Path, pairs) -> dict[tuple[str, str], dict[str, float]]:
    """Matches that remain when session B is moved ``CHANCE_SHIFT_UM`` sideways after the alignment.

    Uses the alignment and matching rules of the real run. No cell can then meet its true partner, so
    what still matches is chance. Averages one shift along Y and one along X.
    """
    from dataclasses import replace

    import pandas as pd
    from affine_overlap_matcher import VoxelSpacing, extract_roi_features
    from image_registration import (
        load_image_transform, match_transformed_masks, resolve_transform_path, restricted_transform)

    spacing = VoxelSpacing()
    masks = {f"session_{session}": tifffile.imread(comparison.mask_path(variant, session)) for session in comparison.sessions}
    features = {name: extract_roi_features(mask, session_id=name, spacing=spacing) for name, mask in masks.items()}
    legacy = pd.read_csv(output / "pairwise_transforms.csv").set_index(["day_a", "day_b"])
    result = {}
    for pair in pairs.itertuples(index=False):
        path = resolve_transform_path(pair.transform_path, output)
        transform = (load_image_transform(path) if path is not None
                     else restricted_transform(legacy.loc[(pair.day_a, pair.day_b)]))
        counts = []
        for shift_um in ((0, CHANCE_SHIFT_UM, 0), (0, 0, CHANCE_SHIFT_UM)):
            moved = replace(transform, offset=transform.offset + np.asarray(shift_um) / spacing.as_zyx_array())
            matches = match_transformed_masks(
                masks[pair.day_a], masks[pair.day_b], features[pair.day_a], features[pair.day_b], moved, spacing)[1]
            counts.append((len(matches), len(_tight(matches))))
        matched, tight = np.mean(counts, axis=0)
        result[(pair.day_a, pair.day_b)] = {"matched": float(matched), "tight": float(tight)}
    return result


def _match_variant(comparison: Comparison, variant: Variant, folder: Path, workers: int) -> dict:
    import pandas as pd
    from run_daywise_roi_matching import run_daywise_roi_matching

    manifest = folder / "manifests" / f"{variant.folder}.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    _write_manifest(comparison, variant, manifest)
    output = run_daywise_roi_matching(
        manifest, folder / variant.folder, max_pair_gap=2, pair_workers=workers, skip_qc=True, overwrite=True,
        cache_dir=comparison.folder / "match_cache")
    summary = pd.read_csv(output / "pairwise_summary.csv")
    registration = pd.read_csv(output / "pairwise_registration_qc.csv", keep_default_na=False)
    matches = pd.read_csv(output / "pairwise_matches_balanced.csv")
    chance = _chance_matches(comparison, variant, output, registration)
    pairs = []
    for row, stage in zip(summary.itertuples(index=False), registration.itertuples(index=False)):
        key = (row.day_a, row.day_b)
        if key != (stage.day_a, stage.day_b):
            raise RuntimeError("the matcher's summary and registration tables list different pairs")
        mine = matches[(matches.day_a == row.day_a) & (matches.day_b == row.day_b)]
        pairs.append({
            "pair": f"{row.day_a[-1]}-{row.day_b[-1]}", "cells_a": row.n_a, "cells_b": row.n_b,
            "matched": len(mine), "tight": len(_tight(mine)),
            "chance_matched": chance[key]["matched"], "chance_tight": chance[key]["tight"],
            "stage": stage.selected_registration_stage if stage.selected_registration_stage != "legacy"
            else f"legacy ({row.transform_method})",
            "rejected": stage.fallback_reason,
        })
    cycle = None
    if len(comparison.sessions) == 3:
        row = pd.read_csv(output / "cycle_consistency_balanced.csv").iloc[0]
        cycle = {"composed": int(row.n_composed), "comparable": int(row.n_comparable), "agree": int(row.n_agree)}
    return {"pairs": pairs, "cycle": cycle}


def render_match_report(
    results: dict[Variant, dict], skipped: dict[Variant, str], versions: dict[str, str], n_sessions: int,
) -> str:
    lines = ["# Cellpose models compared: matching between sessions", ""]
    lines += [f"- {name}: {value}" for name, value in versions.items()]
    lines += [
        "", "The repository's pairwise matcher with its default settings, balanced policy, before the spatial",
        "graph step. There is no ground truth here: more matches are not proof of better masks.",
        "", "## Matches", "",
        "Shares are of the session with fewer cells. A tight overlap has Dice of at least 0.65 after alignment,",
        "centers within 3 um, similar size and no close competitor.", "",
        f"More or larger cells also match more by chance. The chance columns repeat the matching after moving the",
        f"second session {CHANCE_SHIFT_UM:.0f} um sideways, once along Y and once along X, with the alignment kept. "
        "Compare the",
        "gap between a share and its chance share, not the share alone.", ""]
    rows, stages = [], []
    for variant, result in results.items():
        for pair in result["pairs"]:
            smaller = min(pair["cells_a"], pair["cells_b"])
            share, chance = pair["matched"] / smaller, pair["chance_matched"] / smaller
            tight, chance_tight = pair["tight"] / smaller, pair["chance_tight"] / smaller
            rows.append([
                variant.label, pair["pair"], pair["cells_a"], pair["cells_b"], pair["matched"], _percent(share),
                _percent(chance), pair["tight"], _percent(tight), _percent(chance_tight)])
            stages.append([variant.label, pair["pair"], pair["stage"], pair["rejected"].replace(";", ", ") or "none"])
    lines += _table(["Variant", "Sessions", "Cells first", "Cells second", "Matched", "Matched share", "Chance share",
                     "Tight overlaps", "Tight share", "Chance tight share"], rows)
    lines += ["", "## Alignment stage used", ""]
    lines += _table(["Variant", "Sessions", "Stage", "Why a later stage was not used"], stages)
    lines += ["", "## Agreement of A-B-C with A-C", ""]
    if n_sessions == 3:
        lines += ["Cells followed from session 1 through 2 to 3, compared with the direct match from 1 to 3.", ""]
        lines += _table(
            ["Variant", "Followed 1-2-3", "Also matched 1-3", "Same cell", "Agreement"],
            [[variant.label, cycle["composed"], cycle["comparable"], cycle["agree"],
              _percent(cycle["agree"] / cycle["comparable"] if cycle["comparable"] else float("nan"))]
             for variant, result in results.items() if (cycle := result["cycle"])])
    else:
        lines.append("Needs three sessions.")
    if skipped:
        lines += ["", "## Not matched", "", *(f"- {variant.label}: {reason}" for variant, reason in skipped.items())]
    return "\n".join(lines) + "\n"


def run_match(args: argparse.Namespace) -> int:
    try:
        comparison = Comparison(args.folder or OUTPUTS / DEFAULT_NAME)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if len(comparison.sessions) < 2:
        raise SystemExit("matching needs at least two sessions")
    for session, planned in enumerate(comparison.plan["sessions"], start=1):
        red = comparison.red_path(session)
        if not red.is_file() or _sha256(red) != planned["red_sha256"]:
            raise SystemExit(f"session_{session}/red.tif is missing or was changed. "
                             "Run the segment step again with the original stacks to restore it.")
    for folder in (ROOT / "core", ROOT / "matching"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from affine_overlap_matcher import MATCHER_ALGORITHM_VERSION
    from image_registration import IMAGE_REGISTRATION_ALGORITHM_VERSION

    # One folder and report per matcher version, so results of two versions never mix.
    version = f"{MATCHER_ALGORITHM_VERSION}_{IMAGE_REGISTRATION_ALGORITHM_VERSION}"
    folder = comparison.folder / f"match_{version}"
    results: dict[Variant, dict] = {}
    skipped: dict[Variant, str] = {}
    for variant in comparison.variants:
        missing = [session for session in comparison.sessions if comparison.result(variant, session) is None]
        if missing:
            skipped[variant] = f"no finished mask for session {', '.join(map(str, missing))}"
            changed = [session for session in missing if comparison.lost_its_mask(variant, session)]
            if changed:
                skipped[variant] += f" (changed or removed after it was made: {', '.join(map(str, changed))})"
            continue
        print(f"Matching {variant.label}", flush=True)
        try:
            results[variant] = _match_variant(comparison, variant, folder, args.workers)
        except Exception as error:  # one variant must not lose the others
            traceback.print_exc()
            skipped[variant] = f"matching failed ({type(error).__name__}); see the console output"
    report = comparison.folder / f"match_report_{version}.md"
    _write_text(report, render_match_report(results, skipped, {
        "Matcher": MATCHER_ALGORITHM_VERSION, "Image registration": IMAGE_REGISTRATION_ALGORITHM_VERSION,
        "Code version": _code_version(),
    }, len(comparison.sessions)))
    print(f"\n{report.read_text(encoding='utf-8')}\nReport: {report}")
    return 1 if skipped else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    segment = steps.add_parser("segment", help="segment every stack with every model (Cellpose environment)")
    segment.add_argument("red_tifs", type=Path, nargs="+", metavar="red.tif",
                         help="one to three preprocessed red stacks of one mouse, in session order")
    segment.add_argument("--variants", type=parse_variant, nargs="+", metavar="MODEL[:TILE]",
                         default=[parse_variant(text) for text in DEFAULT_VARIANTS],
                         help=f"default: {' '.join(DEFAULT_VARIANTS)}. {REFERENCE} is always included")
    segment.add_argument("--batch-size", type=int, default=32,
                         help="batch size at 256-pixel tiles; scaled by tile area for others (default: 32)")
    segment.add_argument("--min-size", type=int, default=100, help="as MIN_SIZE in the notebooks (default: 100)")
    segment.add_argument("--name", default=DEFAULT_NAME, help=f"folder name under outputs/ (default: {DEFAULT_NAME})")
    segment.add_argument("--plan-only", action="store_true", help="print the plan, check DINOv3 and the GPU, then stop")
    match = steps.add_parser("match", help="match the saved masks between sessions (pipeline environment)")
    match.add_argument("folder", type=Path, nargs="?", help=f"comparison folder (default: outputs/{DEFAULT_NAME})")
    match.add_argument("--workers", type=int, default=3, help="parallel session pairs, about 1 GB each (default: 3)")
    args = parser.parse_args(argv)
    if args.step == "segment" and (Path(args.name).name != args.name or args.name == ".."):
        parser.error("--name must be a plain folder name")
    return run_segment(args) if args.step == "segment" else run_match(args)


if __name__ == "__main__":
    raise SystemExit(main())
