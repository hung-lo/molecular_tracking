"""Compare packed and standard Cellpose-SAM 3D on one stack: time, GPU memory and masks.

    python tools/compare_packed_cellpose.py path/to/red.tif

Runs standard Cellpose once and packed Cellpose once per gap, with the notebooks' settings. Results go
to a new folder (default: outputs/packed_cellpose_<time>), never next to the stack. The report leaves
out the input path, because folder names identify the mouse and session.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from segmentation.mask_comparison import MaskComparison, compare_label_masks
from segmentation.packed_cellpose_3d import StripLayout, view_layout, packed_side_views

MODEL_NAME = "cpsam_v2"
TILE_SIZE = 256
IOU_THRESHOLDS = (0.5, 0.75, 0.95)


@dataclass
class Run:
    name: str
    layout: StripLayout | None
    view_seconds: list[float]
    total_seconds: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    cells: int
    comparison: MaskComparison | None = None


@contextmanager
def _timed_views() -> Iterator[list[float]]:
    """Time each call of ``cellpose.core.run_net``: XY, XZ and YZ, in this order."""
    from cellpose import core

    current, seconds = core.run_net, []

    def timed(*args, **kwargs):
        started = time.perf_counter()
        result = current(*args, **kwargs)  # returns NumPy arrays, so the GPU has finished
        seconds.append(time.perf_counter() - started)
        return result

    core.run_net = timed
    try:
        yield seconds
    finally:
        core.run_net = current


def _segment(model: Any, image: np.ndarray, layout: StripLayout | None, batch_size: int, min_size: int) -> tuple[Run, np.ndarray]:
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with packed_side_views(layout.gap) if layout else nullcontext(), _timed_views() as view_seconds:
        started = time.perf_counter()
        masks = model.eval(
            image, do_3D=True, z_axis=0, channel_axis=3, min_size=min_size, batch_size=batch_size,
        )[0]
        total = time.perf_counter() - started
    if len(view_seconds) != 3:
        raise RuntimeError(f"expected 3 views, Cellpose ran {len(view_seconds)}; is this version supported?")
    gib = 1024 ** 3
    return Run(
        name=f"packed, gap {layout.gap}" if layout else "standard",
        layout=layout,
        view_seconds=view_seconds,
        total_seconds=total,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / gib if cuda else float("nan"),
        peak_reserved_gib=torch.cuda.max_memory_reserved() / gib if cuda else float("nan"),
        cells=int(np.count_nonzero(np.unique(masks))),
    ), masks


def _plan_layouts(shape: tuple[int, ...], gaps: list[int]) -> list[StripLayout]:
    """One layout per distinct result; different requested gaps can round to the same one."""
    layouts = []
    for gap in gaps:
        for width in (shape[2], shape[1]):
            layout = view_layout(shape[0], width, TILE_SIZE, gap)
            if layout is None:
                raise ValueError(f"{shape[0]} planes with a gap of {gap} do not fit twice in {TILE_SIZE} rows")
        if layout not in layouts:
            layouts.append(layout)
    return layouts


def render_report(setup: dict[str, object], runs: list[Run], planned_runs: int) -> str:
    standard = runs[0]
    lines = ["# Packed and standard Cellpose-SAM 3D on one stack", ""]
    if len(runs) < planned_runs:
        lines += [f"**Incomplete:** {len(runs)} of {planned_runs} runs finished.", ""]
    lines += ["| Setting | Value |", "|---|---|", *(f"| {key} | {value} |" for key, value in setup.items())]
    lines += [
        "", "## Time and GPU memory", "",
        "| Run | Strips per tile | XY (s) | XZ (s) | YZ (s) | Other (s) | Total (s) | Speedup | Peak allocated (GiB) | Peak reserved (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        times = [*run.view_seconds, run.total_seconds - sum(run.view_seconds), run.total_seconds]
        lines.append(
            f"| {run.name} | {run.layout.strips_per_tile if run.layout else 1} | "
            + " | ".join(f"{value:.1f}" for value in times)
            + f" | {standard.total_seconds / run.total_seconds:.2f}x"
            + f" | {run.peak_allocated_gib:.2f} | {run.peak_reserved_gib:.2f} |")
    lines += [
        "", "Other is normalization, merging the views and computing masks. The gap is the number of empty",
        "rows between two strips in a tile.",
        "", "## Masks", "",
        "| Run | Cells | Foreground IoU with standard | Same masks as standard |", "|---|---:|---:|---|",
        f"| {standard.name} | {standard.cells} | | |",
    ]
    packed = [run for run in runs if run.comparison]
    lines += [
        f"| {run.name} | {run.cells} | {run.comparison.foreground_iou:.4f} | "
        f"{'yes' if run.comparison.identical_partition else 'no'} |" for run in packed]
    lines += [
        "", "Cells matched one-to-one between the packed and the standard run:", "",
        "| Run | IoU at least | Matched | Share of standard cells | Share of packed cells | Unmatched standard | Unmatched packed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {run.name} | {match.iou_threshold} | {match.matched} | {match.reference_share:.2%} | "
        f"{match.candidate_share:.2%} | {match.unmatched_reference} | {match.unmatched_candidate} |"
        for run in packed for match in run.comparison.thresholds]
    lines += [
        "", "The standard run is the reference, not the truth: an unmatched cell shows a difference, not which",
        "run is right.", ""]
    return "\n".join(lines)


def compare(
    model: Any, image: np.ndarray, output: Path, *, gaps: list[int], batch_size: int, min_size: int,
    setup: dict[str, object], save_masks: bool = False,
) -> Path:
    """Run all variants and return the report path. ``output`` must not exist yet."""
    from cellpose import core

    if image.ndim != 4:
        raise ValueError(f"expected a Z x Y x X x channel stack, got shape {image.shape}")
    layouts = _plan_layouts(image.shape, gaps)
    output.mkdir(parents=True, exist_ok=False)
    report = output / "report.md"

    # The first GPU batch includes one-time setup, which would count against the standard run.
    core._forward(model.net, np.zeros((batch_size, image.shape[3], TILE_SIZE, TILE_SIZE), np.float32))

    runs: list[Run] = []
    standard_masks = None
    for layout in [None, *layouts]:
        print(f"Run {len(runs) + 1} of {len(layouts) + 1}: {f'packed, gap {layout.gap}' if layout else 'standard'}", flush=True)
        run, masks = _segment(model, image, layout, batch_size, min_size)
        if standard_masks is None:
            standard_masks = masks
        else:
            run.comparison = compare_label_masks(standard_masks, masks, IOU_THRESHOLDS)
        runs.append(run)
        print(f"  {run.total_seconds:.1f} s, {run.cells} cells", flush=True)
        if save_masks:
            import tifffile

            dtype = np.uint16 if masks.max() <= np.iinfo(np.uint16).max else np.uint32
            tifffile.imwrite(
                output / f"mask_{run.name.replace(', ', '_').replace(' ', '')}.tif", masks.astype(dtype),
                photometric="minisblack", metadata={"axes": "ZYX"}, compression="zlib")
        # Rewritten after every run, so an interrupted comparison keeps what it has.
        report.write_text(render_report(setup, runs, len(layouts) + 1), encoding="utf-8")
    return report


def _load_model() -> Any:
    from cellpose import models

    model = models.CellposeModel(gpu=True, pretrained_model=MODEL_NAME)
    if model.device.type != "cuda":
        raise SystemExit(f"Cellpose found no NVIDIA GPU (device: {model.device}); this comparison needs one.")
    return model


def _code_version() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("red_tif", type=Path, help="one preprocessed red.tif (Z x Y x X)")
    parser.add_argument("--gaps", type=int, nargs="+", default=[7, 23, 63],
                        help="smallest number of empty rows between strips, one packed run each (default: 7 23 63)")
    parser.add_argument("--batch-size", type=int, default=32, help="network tiles per batch (default: 32)")
    parser.add_argument("--min-size", type=int, default=100, help="as MIN_SIZE in the notebooks (default: 100)")
    parser.add_argument("--output", type=Path, help="new folder for the report")
    parser.add_argument("--save-masks", action="store_true", help="also save each run's masks in the output folder")
    args = parser.parse_args(argv)
    if not args.red_tif.is_file():
        parser.error(f"file not found: {args.red_tif}")
    output = args.output or ROOT / "outputs" / f"packed_cellpose_{datetime.now():%Y%m%d_%H%M%S}"
    if output.exists():
        parser.error(f"output folder already exists: {output}")

    import torch
    from cellpose.io import imread_3D

    image = imread_3D(str(args.red_tif))
    model = _load_model()
    setup = {
        "Stack (Z, Y, X, channels)": " x ".join(map(str, image.shape)),
        "GPU": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else str(model.device),
        "Cellpose": version("cellpose"), "PyTorch": torch.__version__, "Model": MODEL_NAME,
        "Batch size": args.batch_size, "Minimum cell size (voxels)": args.min_size,
        "Code version": _code_version(),
    }
    report = compare(model, image, output, gaps=args.gaps, batch_size=args.batch_size,
                     min_size=args.min_size, setup=setup, save_masks=args.save_masks)
    print(f"\n{report.read_text(encoding='utf-8')}\nReport: {report}")
    return report


if __name__ == "__main__":
    main()
