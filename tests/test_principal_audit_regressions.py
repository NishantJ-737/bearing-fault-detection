"""Independent principal-engineer audit regression tests (Risk #1-#12)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.envelope import (
    bandpass_filter_signal,
    compute_spectral_kurtosis_profile,
)
from bearing_fault_detection.features import FeatureExtractionError, get_feature_columns
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import (
    ArtifactError,
    _sha256_file,
    load_model_bundle,
    save_model_bundle,
)
from bearing_fault_detection.phase6_features import (
    extract_phase6_features_table,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import SKF_6205_2RS_DE
from bearing_fault_detection.predict import predict_recording
from bearing_fault_detection.preprocessing import segment_recording
from bearing_fault_detection.splitting import make_protocol_a_split
from tests.conftest import make_recording


class _NanProbaEst:
    """Picklable dummy estimator returning NaN probabilities for ArtifactError testing."""

    classes_ = np.array(["Ball", "InnerRace", "Normal", "OuterRace"])

    def __init__(self, n_features: int) -> None:
        self.n_features_in_ = n_features

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), "Normal")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 4), np.nan)


def test_persistence_rejects_bool_schema_swapped_filename_and_bad_cols(
    synthetic_feature_df: Any,
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    trained = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [10]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
    )
    mpath, meta_path = save_model_bundle(trained["random_forest"], default_config, tmp_path / "m", artifact_stem="rf")
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # bool True == 1 in Python must NOT sneak past schema_version check; invalid feature_columns rejected
    for key, bad_val, match in [
        ("schema_version", True, "schema_version"),
        ("feature_columns", ["rms", "RMS"], "feature_columns"),
        ("feature_columns", ["", "rms"], "feature_columns"),
        ("feature_columns", [], "feature_columns"),
    ]:
        bad = dict(base_meta)
        bad[key] = bad_val
        meta_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ArtifactError, match=match):
            load_model_bundle(mpath)


def test_predict_rejects_tampered_v2_flags_bad_band_malformed_json_and_nan_proba(
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    recs = [
        make_recording(f"{cls}_{ld}", cls, fault_diameter_in=diam, motor_load_hp=ld, n_samples=4096, seed=20 + ld + len(cls))
        for cls, diam in [("Normal", None), ("InnerRace", 0.007), ("Ball", 0.007), ("OuterRace", 0.007)]
        for ld in (0, 1, 2)
    ]
    wins = []
    rpm_map = {}
    for r in recs:
        rpm_map[r.recording_id] = 1750.0
        ws, _ = segment_recording(r, window_length=2048, overlap=0.5, lowpass_cutoff_hz=5000.0)
        wins.extend(ws)
    fset = "C_baseline_plus_physics_freq"
    cols = get_phase6_feature_columns(fset)
    df = extract_phase6_features_table(wins, feature_set=fset, rpm_by_recording=rpm_map, default_geometry=SKF_6205_2RS_DE)
    tm = train_models_on_split(
        df,
        cols,
        rf_param_grid={"n_estimators": [10]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
    )["random_forest"]
    from dataclasses import replace

    cfg_lp = replace(
        default_config,
        preprocessing=replace(default_config.preprocessing, lowpass_cutoff_hz=5000.0),
    )
    mpath, meta_path = save_model_bundle(
        tm,
        cfg_lp,
        tmp_path / "v2",
        artifact_stem="rf_c",
        phase6_metadata={
            "feature_set_name": fset,
            "requires_rpm": True,
            "requires_bearing_geometry": True,
            "envelope_band_hz": [3500.0, 4500.0],
            "envelope_filter_order": 4,
            "use_squared_envelope": False,
        },
    )
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npy_path = tmp_path / "sig.npy"
    np.save(str(npy_path), wins[0].signal)

    # Tampered requires_rpm=False must be rejected against canonical feature_set requirements
    for field, val, match in [
        ("requires_rpm", False, "requires_rpm"),
        ("requires_bearing_geometry", False, "requires_bearing_geometry"),
        ("envelope_band_hz", [3500.0, 5500.0], "lowpass_cutoff_hz"),
        ("envelope_band_hz", [3500.0], "Invalid envelope_band_hz"),
    ]:
        bad = json.loads(json.dumps(base_meta))
        bad["features"][field] = val
        meta_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ArtifactError, match=match):
            predict_recording(npy_path, mpath, sampling_rate_hz=12000, rpm=1750.0, bearing_model="SKF_6205_2RS_DE")

    # Restore valid metadata and test malformed geometry JSON files
    meta_path.write_text(json.dumps(base_meta), encoding="utf-8")
    for name, content, match in [
        ("bad_syntax.json", "{not valid json", "Malformed geometry JSON"),
        ("list_root.json", "[1, 2, 3]", "JSON object"),
        ("missing_keys.json", '{"num_balls": 9}', "missing required"),
        ("bool_balls.json", '{"num_balls": true, "ball_diameter_in": 0.3, "pitch_diameter_in": 1.5}', "integer"),
    ]:
        gp = tmp_path / name
        gp.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            predict_recording(npy_path, mpath, sampling_rate_hz=12000, rpm=1750.0, geometry_json=gp)

    # Estimator returning NaN probabilities must raise ArtifactError
    nan_path = tmp_path / "v2" / "nan_est.joblib"
    joblib.dump(_NanProbaEst(len(cols)), nan_path)
    nan_meta = json.loads(json.dumps(base_meta))
    nan_meta["model_filename"] = nan_path.name
    nan_meta["model_sha256"] = _sha256_file(nan_path)
    nan_path.with_suffix(".meta.json").write_text(json.dumps(nan_meta), encoding="utf-8")
    with pytest.raises(ArtifactError, match="predict_proba"):
        predict_recording(npy_path, nan_path, sampling_rate_hz=12000, rpm=1750.0, bearing_model="SKF_6205_2RS_DE")


def test_spectral_kurtosis_per_window_eliminates_stationary_mixture_bias() -> None:
    """Pooling heterogeneous stationary Gaussian spectra inflates SK; per-window aggregation must not."""
    rng = np.random.default_rng(42)
    fs, n = 12000, 2048
    sos_lo = butter(4, [500.0, 1500.0], btype="bandpass", fs=fs, output="sos")
    sos_hi = butter(4, [3500.0, 4500.0], btype="bandpass", fs=fs, output="sos")
    mix = [sosfiltfilt(sos_lo, rng.standard_normal(n)) for _ in range(10)] + [
        sosfiltfilt(sos_hi, rng.standard_normal(n)) for _ in range(10)
    ]

    _, sk_pooled = compute_spectral_kurtosis_profile(mix, fs, pooling="pooled")
    _, sk_mean = compute_spectral_kurtosis_profile(mix, fs, pooling="per_window_mean")
    _, sk_med = compute_spectral_kurtosis_profile(mix, fs, pooling="per_window_median")

    # Known limitation of pooled mode reproduced; default per_window_mean & median stay near 0
    assert float(np.max(sk_pooled)) > 2.0
    assert float(np.max(sk_mean)) < 1.0
    assert float(np.max(sk_med)) < 0.5

    with pytest.raises(FeatureExtractionError, match="Unsupported pooling"):
        compute_spectral_kurtosis_profile(mix, fs, pooling="invalid_mode")


def test_bandpass_1e308_extreme_magnitude_emits_zero_warnings() -> None:
    """Using np.all(arr == arr[0]) instead of np.ptp avoids float64 subtract overflow warnings."""
    t = np.arange(2048, dtype=np.float64) / 12000.0
    sig = 1e308 * np.sin(2.0 * np.pi * 2500.0 * t)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bp = bandpass_filter_signal(sig, 12000, 1500.0, 4500.0)
    overflow_warns = [w for w in caught if "overflow" in str(w.message).lower()]
    assert overflow_warns == []
    assert np.all(np.isfinite(bp))
