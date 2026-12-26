"""Additional edge-case, adversarial, and deterministic robustness tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from bearing_fault_detection.config import ConfigError, ProjectConfig
from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.data_loader import (
    DataLoadError,
    load_cwru_mat,
    load_generic_signal_file,
)
from bearing_fault_detection.features import (
    FeatureConfig,
    FeatureExtractionError,
    compute_kurtosis,
    extract_features_table,
    extract_frequency_domain_features,
    extract_time_domain_features,
    get_fft_window_weights,
)
from bearing_fault_detection.logging_utils import setup_logging
from bearing_fault_detection.models import _compute_safe_group_cv_splits
from bearing_fault_detection.persistence import ArtifactError, load_model_bundle
from bearing_fault_detection.preprocessing import (
    PreprocessingError,
    resample_signal,
    segment_recording,
    validate_window_params,
)
from bearing_fault_detection.validation import validate_dataset
from tests.conftest import make_recording, make_synthetic_mat


def test_logging_setup_file_and_invalid_level(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "run.log"
    logger = setup_logging("INFO", log_file=log_file)
    logger.info("hello log test")
    assert log_file.exists()
    assert "hello log test" in log_file.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported log level"):
        setup_logging("NOPE")


def test_fft_window_variants_and_errors() -> None:
    for name in ("hann", "hamming", "blackman", "rect"):
        w = get_fft_window_weights(64, name)
        assert w.shape == (64,)
    with pytest.raises(FeatureExtractionError):
        get_fft_window_weights(1, "hann")
    with pytest.raises(FeatureExtractionError):
        get_fft_window_weights(64, "invalid")
    with pytest.raises(FeatureExtractionError):
        compute_kurtosis(np.array([1.0]))
    with pytest.raises(FeatureExtractionError):
        extract_time_domain_features(np.array([1.0]))
    with pytest.raises(FeatureExtractionError):
        extract_time_domain_features(np.array([1.0, np.inf]))
    with pytest.raises(FeatureExtractionError):
        extract_frequency_domain_features(np.sin(np.linspace(0, 10, 64)), 12000, FeatureConfig(frequency_bands_hz=((0.0, 9000.0),)))
    with pytest.raises(FeatureExtractionError):
        extract_features_table([])


def test_preprocessing_adversarial_inputs() -> None:
    with pytest.raises(PreprocessingError):
        validate_window_params(True, 0.5)  # type: ignore[arg-type]
    with pytest.raises(PreprocessingError):
        resample_signal(np.ones(10), 0, 12000)
    with pytest.raises(PreprocessingError):
        resample_signal(np.array([1.0]), 12000, 6000)
    with pytest.raises(PreprocessingError):
        resample_signal(np.array([1.0, np.inf, 2.0]), 12000, 6000)

    # Empty signal & invalid policy & bad sampling rate
    rec = make_recording("R1", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=100)
    with pytest.raises(PreprocessingError, match="nan_policy"):
        segment_recording(rec, window_length=16, nan_policy="bad_policy")
    empty_rec = type(rec)(**{**rec.__dict__, "signal": np.array([], dtype=np.float64)})
    with pytest.raises(PreprocessingError, match="empty"):
        segment_recording(empty_rec, window_length=16)
    bad_fs = type(rec)(**{**rec.__dict__, "sampling_rate_hz": 0})
    with pytest.raises(PreprocessingError, match="sampling rate"):
        segment_recording(bad_fs, window_length=16)
    no_resamp = type(rec)(**{**rec.__dict__, "sampling_rate_hz": 48000})
    with pytest.raises(PreprocessingError, match="disabled"):
        segment_recording(no_resamp, window_length=16, target_sampling_rate_hz=12000, allow_resampling=False)
    all_nan = type(rec)(**{**rec.__dict__, "signal": np.full(64, np.nan)})
    with pytest.raises(PreprocessingError, match="All windows"):
        segment_recording(all_nan, window_length=16, nan_policy="reject_window")
    with pytest.raises(PreprocessingError, match="fewer than 2 finite"):
        segment_recording(all_nan, window_length=16, nan_policy="linear_interpolate")


def test_data_loader_and_validation_adversarial(tmp_path: Path) -> None:
    non_num = tmp_path / "str.mat"
    savemat(str(non_num), {"X1_DE_time": np.array([["a", "b"]])})
    with pytest.raises(DataLoadError, match="numeric"):
        load_cwru_mat(non_num, sampling_rate_hz=12000)

    mat_ok = make_synthetic_mat(tmp_path / "ok.mat", np.ones(64), prefix="X1", rpm=1700.0)
    with pytest.raises(DataLoadError, match="sampling_rate_hz must be provided"):
        load_cwru_mat(mat_ok, sampling_rate_hz=None)
    with pytest.raises(DataLoadError, match="positive"):
        load_cwru_mat(mat_ok, sampling_rate_hz=-1)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("signal\n", encoding="utf-8")
    with pytest.raises(DataLoadError, match="no rows"):
        load_generic_signal_file(empty_csv, sampling_rate_hz=12000)

    bad_col_csv = tmp_path / "badcol.csv"
    pd.DataFrame({"signal": [1.0, 2.0]}).to_csv(bad_col_csv, index=False)
    with pytest.raises(DataLoadError, match="not found"):
        load_generic_signal_file(bad_col_csv, sampling_rate_hz=12000, csv_column="missing")

    non_num_csv = tmp_path / "text.csv"
    pd.DataFrame({"signal": ["foo", "bar"]}).to_csv(non_num_csv, index=False)
    with pytest.raises(DataLoadError, match="no numeric"):
        load_generic_signal_file(non_num_csv, sampling_rate_hz=12000)

    bad_npy = tmp_path / "bad.npy"
    bad_npy.write_bytes(b"not numpy")
    with pytest.raises(DataLoadError, match="Failed to read NumPy"):
        load_generic_signal_file(bad_npy, sampling_rate_hz=12000)

    # Validation invalid label & unsupported rate & off-center catalog coverage
    cat = build_cwru_catalog(include_off_center_outer_race=True, include_ntn_028=True)
    assert len(cat) == 64
    raw_dir = tmp_path / "raw"
    make_synthetic_mat(raw_dir / cat[0].filename, np.ones(100), prefix="X097")
    res_label = validate_dataset(cat[:1], raw_dir, valid_labels={"InnerRace"})
    assert res_label.summary["exclusion_categories"]["invalid_label"] == 1
    res_rate = validate_dataset(cat[:1], raw_dir, allowed_sampling_rates_hz={8000})
    assert res_rate.summary["exclusion_categories"]["unsupported_sampling_rate"] == 1


def test_group_cv_and_persistence_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        _compute_safe_group_cv_splits(np.array(["only_one", "only_one"]), 3)
    assert _compute_safe_group_cv_splits(np.array(["g1", "g2"]), 5) == 2

    empty_model = tmp_path / "empty.joblib"
    empty_model.write_bytes(b"")
    with pytest.raises(ArtifactError, match="empty"):
        load_model_bundle(empty_model)

    no_sidecar = tmp_path / "alone.joblib"
    no_sidecar.write_bytes(b"abc")
    with pytest.raises(ArtifactError, match="Missing metadata sidecar"):
        load_model_bundle(no_sidecar)

    # Config error paths
    with pytest.raises(ConfigError):
        from bearing_fault_detection.config import validate_config

        validate_config(ProjectConfig(project=ProjectConfig().project.__class__(random_seed=-1)))
