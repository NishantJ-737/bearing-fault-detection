"""Tests for dataset validation, duplicate detection, and manifest auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.validation import validate_dataset
from tests.conftest import make_synthetic_mat


def test_validation_detects_missing_corrupt_duplicate_and_nan(tmp_path: Path) -> None:
    catalog = build_cwru_catalog(include_off_center_outer_race=False, include_ntn_028=False)[:5]
    raw_dir = tmp_path / "raw"
    manifests_dir = tmp_path / "manifests"
    raw_dir.mkdir()

    # 1. Valid Normal_0 (97.mat)
    sig_ok = np.sin(np.linspace(0, 20, 4096))
    make_synthetic_mat(raw_dir / catalog[0].filename, sig_ok, prefix="X097", rpm=1797.0)
    # 2. Exact duplicate signal bytes in Normal_1 (98.mat) -> must be excluded!
    make_synthetic_mat(raw_dir / catalog[1].filename, sig_ok, prefix="X098", rpm=1772.0)
    # 3. Corrupted .mat file in Normal_2 (99.mat)
    (raw_dir / catalog[2].filename).write_bytes(b"corrupted bytes")
    # 4. Valid with NaN warning in Normal_3 (100.mat)
    sig_nan = sig_ok.copy()
    sig_nan[10] = np.nan
    make_synthetic_mat(raw_dir / catalog[3].filename, sig_nan, prefix="X100", rpm=1730.0)
    # 5. catalog[4] (105.mat) missing!

    res = validate_dataset(catalog, raw_dir, manifests_dir=manifests_dir)
    assert res.summary["included_count"] == 2
    assert res.summary["excluded_count"] == 3
    cats = res.summary["exclusion_categories"]
    assert cats["duplicate_recording"] == 1
    assert cats["corrupt_or_invalid_mat"] == 1
    assert cats["missing_file"] == 1
    assert any("nan_count=1" in w for w in res.warnings)
    assert (manifests_dir / "dataset_manifest.csv").exists()
    assert (manifests_dir / "validation_report.json").exists()


def test_validation_rejects_fs_mismatch_when_resampling_disabled(tmp_path: Path) -> None:
    catalog = build_cwru_catalog(include_ntn_028=False)[:1]  # Normal_0 documented 48 kHz
    raw_dir = tmp_path / "raw"
    make_synthetic_mat(raw_dir / catalog[0].filename, np.ones(2048), prefix="X097")
    res = validate_dataset(
        catalog,
        raw_dir,
        target_sampling_rate_hz=12000,
        allow_resampling=False,
    )
    assert res.summary["included_count"] == 0
    assert res.summary["exclusion_categories"]["sampling_rate_mismatch"] == 1
