"""Tests for MATLAB .mat and generic signal loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from bearing_fault_detection.data_loader import (
    DataLoadError,
    load_cwru_mat,
    load_generic_signal_file,
    resolve_cwru_signal_key,
)
from tests.conftest import make_synthetic_mat


def test_load_valid_mat_and_rpm(tmp_path: Path) -> None:
    sig = np.sin(np.linspace(0, 10, 500))
    mat_path = make_synthetic_mat(tmp_path / "105.mat", sig, prefix="X105", rpm=1772.0)
    rec = load_cwru_mat(mat_path, sensor_channel="DE", sampling_rate_hz=12000)
    assert rec.signal.shape == (500,)
    assert rec.rpm == pytest.approx(1772.0)
    assert rec.rpm_source == "mat_file"
    assert rec.mat_variable == "X105_DE_time"


def test_load_mat_missing_rpm_uses_missing(tmp_path: Path) -> None:
    mat_path = make_synthetic_mat(tmp_path / "106.mat", np.ones(100), prefix="X106", rpm=None)
    rec = load_cwru_mat(mat_path, sensor_channel="DE", sampling_rate_hz=12000)
    assert rec.rpm is None
    assert rec.rpm_source == "missing"


def test_load_mat_errors(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError, match="does not exist"):
        load_cwru_mat(tmp_path / "nope.mat", sampling_rate_hz=12000)

    wrong_ext = tmp_path / "sig.txt"
    wrong_ext.write_text("1\n2\n", encoding="utf-8")
    with pytest.raises(DataLoadError, match=r"\.mat"):
        load_cwru_mat(wrong_ext, sampling_rate_hz=12000)

    empty_file = tmp_path / "empty.mat"
    empty_file.write_bytes(b"")
    with pytest.raises(DataLoadError, match="empty"):
        load_cwru_mat(empty_file, sampling_rate_hz=12000)

    corrupt = tmp_path / "corrupt.mat"
    corrupt.write_bytes(b"not a valid mat archive!")
    with pytest.raises(DataLoadError, match="Failed to read"):
        load_cwru_mat(corrupt, sampling_rate_hz=12000)

    wrong_key = tmp_path / "wrong_key.mat"
    savemat(str(wrong_key), {"foo": np.ones((10, 1))})
    with pytest.raises(DataLoadError, match="No '\\*_DE_time'"):
        load_cwru_mat(wrong_key, sampling_rate_hz=12000)

    multi_col = tmp_path / "multi_col.mat"
    savemat(str(multi_col), {"X1_DE_time": np.ones((10, 2))})
    with pytest.raises(DataLoadError, match="1-D"):
        load_cwru_mat(multi_col, sampling_rate_hz=12000)

    empty_arr = tmp_path / "empty_arr.mat"
    savemat(str(empty_arr), {"X1_DE_time": np.array([])})
    with pytest.raises(DataLoadError, match="empty"):
        load_cwru_mat(empty_arr, sampling_rate_hz=12000)


def test_resolve_ambiguous_or_bad_sensor() -> None:
    with pytest.raises(DataLoadError, match="Unsupported sensor"):
        resolve_cwru_signal_key(["X1_DE_time"], sensor_channel="ZZ")
    with pytest.raises(DataLoadError, match="Ambiguous"):
        resolve_cwru_signal_key(["X1_DE_time", "X2_DE_time"], sensor_channel="DE")
    # Regression test for official CWRU 99.mat containing stale X098_DE_time + X099_DE_time
    assert (
        resolve_cwru_signal_key(["X098_DE_time", "X099_DE_time", "ans"], sensor_channel="DE", file_stem="99")
        == "X099_DE_time"
    )
    # Still raises if neither key matches the numeric file stem
    with pytest.raises(DataLoadError, match="Ambiguous"):
        resolve_cwru_signal_key(["X098_DE_time", "X101_DE_time"], sensor_channel="DE", file_stem="99")


def test_generic_csv_npy_and_unsupported(tmp_path: Path) -> None:
    arr = np.linspace(-1.0, 1.0, 300)
    npy_path = tmp_path / "sample.npy"
    np.save(str(npy_path), arr)
    rec_npy = load_generic_signal_file(npy_path, sampling_rate_hz=12000)
    assert rec_npy.signal.shape == (300,)

    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"signal": arr}).to_csv(csv_path, index=False)
    rec_csv = load_generic_signal_file(csv_path, sampling_rate_hz=12000)
    assert rec_csv.signal.shape == (300,)

    multi_csv = tmp_path / "multi.csv"
    pd.DataFrame({"a": arr, "b": arr * 2}).to_csv(multi_csv, index=False)
    with pytest.raises(DataLoadError, match="multiple columns"):
        load_generic_signal_file(multi_csv, sampling_rate_hz=12000)
    rec_multi = load_generic_signal_file(multi_csv, sampling_rate_hz=12000, csv_column="b")
    np.testing.assert_allclose(rec_multi.signal, arr * 2)

    bad_ext = tmp_path / "data.json"
    bad_ext.write_text("[]", encoding="utf-8")
    with pytest.raises(DataLoadError, match="Unsupported input format"):
        load_generic_signal_file(bad_ext, sampling_rate_hz=12000)

    # AUD-12 regression: CSV with corrupted non-numeric strings mixed in must fail loudly
    mixed_csv = tmp_path / "mixed.csv"
    mixed_csv.write_text("signal\n0.1\nbad_text\n0.2\n", encoding="utf-8")
    with pytest.raises(DataLoadError, match="non-numeric string"):
        load_generic_signal_file(mixed_csv, sampling_rate_hz=12000)
