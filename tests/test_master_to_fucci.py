"""The Fucci tools must accept what the current master pipeline writes."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import tifffile

import run_daywise_master_pipeline as master
from fucci_reference import build_dead_reference
from run_fucci_color_state import run_color_state
from run_fucci_state_analysis import run_state_analysis
from test_run_daywise_master_pipeline import _synthetic_master_config


def test_master_run_feeds_reference_color_states_and_events(tmp_path: Path) -> None:
    config = _synthetic_master_config(tmp_path)
    # The fit needs scatter around the green-red line.
    rng = np.random.default_rng(0)
    for index in range(3):
        mask = tifffile.imread(tmp_path / f"s{index}_mask.tif")
        path = tmp_path / f"s{index}_green.tif"
        scatter = np.r_[0, rng.integers(0, 30, mask.max())].astype(np.uint16)
        tifffile.imwrite(path, tifffile.imread(path) + scatter[mask])
    run_dir = master.run_master_pipeline(config)

    reference_dir = tmp_path / "reference"
    build_dead_reference([run_dir], reference_dir, min_fit_rois=20, allow_single_reference_mouse=True)
    log = run_color_state(run_dir, reference_dir / "fucci_dead_color_reference.json")
    assert log["warnings"] == []
    # Every ROI of the mask is scored, not only those behind the extraction's own fit.
    assert log["row_counts"]["native"] == log["row_counts"]["native_valid_scored_observations"] == 75

    moved = tmp_path / "moved"
    shutil.move(run_dir, moved)
    run_state_analysis(moved / "postprocess" / "fucci_color_state", event_min_sessions=2)
    pca_log = json.loads((moved / "postprocess/fucci_color_state/pca/color_z_pca_run_log.json").read_text())
    assert pca_log["n_complete_cases"] == 25
    assert pd.read_csv(moved / "postprocess/fucci_color_state/trajectory/color_z_trajectory_matrix.csv").notna().all().all()
