"""End-to-end CLI tests (synthetic fixtures in a temp folder with spaces)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from bearing_fault_detection.cli import main
from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from tests.conftest import make_synthetic_mat


def _write_mini_cwru_dir(raw_dir: Path) -> None:
    catalog = build_cwru_catalog(include_off_center_outer_race=False, include_ntn_028=False)
    rng = np.random.default_rng(7)
    for idx, entry in enumerate(catalog):
        fs = entry.documented_sampling_rate_hz
        n = 8192 if fs == 12000 else 32768
        t = np.arange(n, dtype=np.float64) / float(fs)
        if entry.fault_type == "Normal":
            sig = 0.05 * np.sin(2.0 * np.pi * 30.0 * t) + 0.01 * rng.standard_normal(n)
        elif entry.fault_type == "InnerRace":
            sig = 0.5 * np.sin(2.0 * np.pi * 160.0 * t) + 0.03 * rng.standard_normal(n)
        elif entry.fault_type == "Ball":
            sig = 0.4 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.03 * rng.standard_normal(n)
        else:
            sig = 0.6 * np.sin(2.0 * np.pi * 2800.0 * t) + 0.03 * rng.standard_normal(n)
        make_synthetic_mat(raw_dir / entry.filename, sig, prefix=f"X{idx+100}", rpm=entry.approx_rpm)


def test_cli_end_to_end_with_spaces_in_path(tmp_path: Path, capsys: object) -> None:
    work = tmp_path / "cwru test workspace"
    raw_dir = work / "raw"
    _write_mini_cwru_dir(raw_dir)

    cfg = {
        "project": {"name": "e2e-test", "random_seed": 42},
        "paths": {
            "raw_data_dir": str(raw_dir),
            "manifests_dir": str(work / "manifests"),
            "processed_dir": str(work / "processed"),
            "artifacts_dir": str(work / "artifacts"),
            "reports_dir": str(work / "reports"),
        },
        "dataset": {
            "include_off_center_outer_race": False,
            "include_ntn_028_transfer": False,
            "target_sampling_rate_hz": 12000,
        },
        "preprocessing": {"window_length": 1024, "overlap": 0.5, "nan_policy": "reject_window"},
        "splitting": {"cv_folds": 2},
        "models": {
            "rf_param_grid": {"n_estimators": [15]},
            "svm_param_grid": {"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        },
    }
    cfg_path = work / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert main(["--config", str(cfg_path), "validate"]) == 0
    assert main(["--config", str(cfg_path), "extract-features"]) == 0
    assert main(["--config", str(cfg_path), "train"]) == 0
    assert main(["--config", str(cfg_path), "evaluate"]) == 0
    assert (work / "reports" / "experiment_summary.json").exists()
    assert (work / "reports" / "figures" / "protocol_comparison.png").exists()
    assert (work / "manifests" / "split_audit.json").exists()

    model_file = work / "artifacts" / "models" / "random_forest_protocol_a.joblib"
    assert model_file.exists()
    assert main(
        [
            "--config",
            str(cfg_path),
            "predict",
            "--input",
            str(raw_dir / "105.mat"),
            "--model",
            str(model_file),
            "--sampling-rate",
            "12000",
        ]
    ) == 0

    audit = json.loads((work / "manifests" / "split_audit.json").read_text(encoding="utf-8"))
    assert audit["all_non_diagnostic_splits_clean"] is True
    assert main(["--config", str(tmp_path / "missing.yaml"), "validate"]) == 1
