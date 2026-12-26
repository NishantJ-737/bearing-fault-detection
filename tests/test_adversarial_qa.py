"""Independent adversarial QA & property-based tests challenging core assumptions."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from bearing_fault_detection.config import ConfigError, load_config
from bearing_fault_detection.data_loader import (
    DataLoadError,
    RawRecording,
    compute_signal_sha256,
    load_cwru_mat,
    load_generic_signal_file,
)
from bearing_fault_detection.evaluation import _compute_classification_metrics, wilson_95_ci
from bearing_fault_detection.features import (
    FeatureConfig,
    FeatureExtractionError,
    compute_single_sided_spectrum,
    extract_frequency_domain_features,
    extract_time_domain_features,
    get_feature_columns,
)
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import ArtifactError, load_model_bundle, save_model_bundle
from bearing_fault_detection.preprocessing import (
    PreprocessingError,
    resample_signal,
    segment_recording,
    validate_window_params,
)
from bearing_fault_detection.splitting import (
    DataSplit,
    LeakageError,
    assert_features_are_clean,
    make_protocol_a_split,
    verify_split_leakage,
)


def test_constant_01_ieee754_residual_yields_zero_ac_spectrum() -> None:
    """QA-01 regression: np.full(2048, 0.1) must not leak ~1e-17 rounding error into FFT features."""
    for val in (0.1, 0.3, -0.7, 1e10):
        sig = np.full(2048, val, dtype=np.float64)
        ff = extract_frequency_domain_features(sig, 12000)
        assert all(v == 0.0 for v in ff.values()), f"Expected all-zero AC spectrum for const={val}, got {ff}"


def test_exact_analytical_signals_dirac_nyquist_and_rect() -> None:
    """Independent reference checks on Dirac impulse, Nyquist alternating wave, and exact rect bin."""
    n = 2048
    dirac = np.zeros(n, dtype=np.float64)
    dirac[100] = 1.0
    tf = extract_time_domain_features(dirac)
    # Exact population excess kurtosis of single spike [1, 0, ..., 0] of length N:
    expected_kurt = (1.0 + (n - 1) ** 3) / (n * (n - 1)) - 3.0
    assert tf["rms"] == pytest.approx(1.0 / np.sqrt(n), rel=1e-12)
    assert tf["crest_factor"] == pytest.approx(np.sqrt(n), rel=1e-12)
    assert tf["kurtosis"] == pytest.approx(expected_kurt, rel=1e-9)

    nyq = np.array([1.0, -1.0] * (n // 2), dtype=np.float64)
    tf_nyq = extract_time_domain_features(nyq)
    assert tf_nyq["rms"] == pytest.approx(1.0, rel=1e-12)
    assert tf_nyq["crest_factor"] == pytest.approx(1.0, rel=1e-12)
    assert tf_nyq["kurtosis"] == pytest.approx(-2.0, rel=1e-12)
    _, amp_nyq, _ = compute_single_sided_spectrum(nyq, 12000, fft_window="rect")
    assert amp_nyq[-1] == pytest.approx(1.0, rel=1e-12)

    # Exact integer-cycle tone with DC offset under rect window
    t = np.arange(1024, dtype=np.float64) / 1024.0
    tone = 3.0 + 2.0 * np.sin(2.0 * np.pi * 10.0 * t)
    _, amp_tone, _ = compute_single_sided_spectrum(tone, 1024, fft_window="rect", remove_mean=True)
    assert amp_tone[10] == pytest.approx(2.0, rel=1e-12)
    assert amp_tone[0] < 1e-12


def test_subnormal_signals_remain_finite() -> None:
    for sig in [np.full(256, 5e-324), np.sin(np.linspace(0, 20, 256)) * 1e-310]:
        tf = extract_time_domain_features(sig)
        ff = extract_frequency_domain_features(sig, 12000)
        assert all(np.isfinite(v) for v in tf.values())
        assert all(np.isfinite(v) for v in ff.values())


def test_property_based_invariances_randomized() -> None:
    """Property-based checks over 50 random non-trivial signals: scaling, DC shift, time reversal, mutation."""
    rng = np.random.default_rng(12345)
    fcfg = FeatureConfig()
    for _ in range(50):
        raw = rng.standard_normal(1024)
        snapshot = raw.copy()
        tf1 = extract_time_domain_features(raw)
        ff1 = extract_frequency_domain_features(raw, 12000, cfg=fcfg)
        np.testing.assert_array_equal(raw, snapshot)  # no mutation

        # Scaling invariance
        scale = float(rng.uniform(0.01, 500.0))
        tf_s = extract_time_domain_features(raw * scale)
        ff_s = extract_frequency_domain_features(raw * scale, 12000, cfg=fcfg)
        assert tf_s["rms"] == pytest.approx(tf1["rms"] * scale, rel=1e-9)
        assert tf_s["std"] == pytest.approx(tf1["std"] * scale, rel=1e-9)
        assert tf_s["kurtosis"] == pytest.approx(tf1["kurtosis"], rel=1e-9)
        assert tf_s["skewness"] == pytest.approx(tf1["skewness"], rel=1e-9)
        assert tf_s["crest_factor"] == pytest.approx(tf1["crest_factor"], rel=1e-9)
        assert ff_s["fft_dominant_freq_hz"] == pytest.approx(ff1["fft_dominant_freq_hz"], abs=1e-9)
        assert ff_s["fft_spectral_centroid_hz"] == pytest.approx(ff1["fft_spectral_centroid_hz"], rel=1e-9)
        assert ff_s["fft_spectral_entropy"] == pytest.approx(ff1["fft_spectral_entropy"], rel=1e-9)
        ratio_cols = [k for k in ff1 if k.startswith("fft_band_ratio_")]
        assert sum(ff1[k] for k in ratio_cols) == pytest.approx(1.0, abs=1e-9)
        for k in ratio_cols:
            assert ff_s[k] == pytest.approx(ff1[k], rel=1e-9)

        # DC-shift invariance
        shift = float(rng.uniform(-50.0, 50.0))
        tf_dc = extract_time_domain_features(raw + shift)
        ff_dc = extract_frequency_domain_features(raw + shift, 12000, cfg=fcfg)
        assert tf_dc["std"] == pytest.approx(tf1["std"], rel=1e-8)
        assert tf_dc["kurtosis"] == pytest.approx(tf1["kurtosis"], rel=1e-7)
        assert ff_dc["fft_spectral_centroid_hz"] == pytest.approx(ff1["fft_spectral_centroid_hz"], rel=1e-7)

        # Time-reversal invariance for symmetric Hann spectrum and moments
        tf_rev = extract_time_domain_features(raw[::-1])
        ff_rev = extract_frequency_domain_features(raw[::-1], 12000, cfg=fcfg)
        assert tf_rev["rms"] == pytest.approx(tf1["rms"], rel=1e-12)
        assert tf_rev["kurtosis"] == pytest.approx(tf1["kurtosis"], rel=1e-12)
        assert ff_rev["fft_spectral_centroid_hz"] == pytest.approx(ff1["fft_spectral_centroid_hz"], rel=1e-9)
        assert ff_rev["fft_spectral_entropy"] == pytest.approx(ff1["fft_spectral_entropy"], rel=1e-9)


def test_overlapping_bands_rejected_in_config_and_features(tmp_path: Path) -> None:
    """QA-04 & QA-08 regressions."""
    p = tmp_path / "overlap.yaml"
    p.write_text("features:\n  frequency_bands_hz: [[0, 3000], [2000, 6000]]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Overlapping"):
        load_config(p)

    with pytest.raises(FeatureExtractionError, match="Overlapping"):
        extract_frequency_domain_features(
            np.sin(np.linspace(0, 10, 256)),
            12000,
            cfg=FeatureConfig(frequency_bands_hz=((0.0, 3000.0), (2000.0, 6000.0))),
        )


@pytest.mark.parametrize(
    "yaml_text",
    [
        "project:\n  random_seed: true\n",
        "splitting:\n  cv_folds: true\n",
        "preprocessing:\n  overlap: true\n",
        "preprocessing:\n  overlap: .nan\n",
        "models:\n  rf_param_grid: {}\n",
        "models:\n  svm_param_grid: {}\n",
        "models:\n  svm_param_grid:\n    C: [-1.0]\n",
        "models:\n  rf_param_grid:\n    n_estimators: [0]\n",
    ],
)
def test_boolean_and_invalid_model_grid_configs_rejected(tmp_path: Path, yaml_text: str) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_leakage_checker_case_whitespace_and_empty_hash_bypasses() -> None:
    """QA-03 regression."""
    for cols in [
        ["rms", "Fault_Type"],
        ["rms", "RECORDING_ID"],
        ["rms", " fault_type "],
        ["rms", "RMS"],
    ]:
        with pytest.raises(LeakageError):
            assert_features_are_clean(cols)

    df_ws = pd.DataFrame(
        {
            "recording_id": ["R1", "R1 ", "R2", "R3"],
            "source_hash": ["h1", "h2", "h3", "h4"],
            "fault_type": ["Normal", "Normal", "Ball", "Ball"],
            "fault_diameter_in": [np.nan, np.nan, 0.007, 0.007],
            "rms": [0.1, 0.1, 0.5, 0.5],
        }
    )
    with pytest.raises(LeakageError, match="Recording-ID leakage"):
        verify_split_leakage(DataSplit("ws", "A", df_ws.iloc[[0, 2]], df_ws.iloc[[1, 3]], ("rms",)))

    df_empty_hash = df_ws.copy()
    df_empty_hash["recording_id"] = ["R1", "R2", "R3", "R4"]
    df_empty_hash["source_hash"] = ["", "h2", "h3", "h4"]
    with pytest.raises(LeakageError, match="empty source_hash"):
        verify_split_leakage(
            DataSplit("eh", "A", df_empty_hash.iloc[[0, 2]], df_empty_hash.iloc[[1, 3]], ("rms",))
        )


def test_artifact_consistency_checks(synthetic_feature_df: pd.DataFrame, default_config: object, tmp_path: Path) -> None:
    """QA-02 regression: tampered/inconsistent metadata sidecar must be rejected even if SHA matches."""
    from bearing_fault_detection.config import ProjectConfig

    cfg = default_config if isinstance(default_config, ProjectConfig) else ProjectConfig()
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    trained = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [10]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
    )
    mpath, meta_path = save_model_bundle(trained["random_forest"], cfg, tmp_path / "m", artifact_stem="rf")
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    for key, bad_val, match in [
        ("schema_version", 999, "schema_version"),
        ("target_sampling_rate_hz", -1, "target_sampling_rate_hz"),
        ("classes", ["WrongA", "WrongB"], "classes"),
        ("feature_columns", base_meta["feature_columns"][:-1], "feature_columns count"),
    ]:
        bad_meta = dict(base_meta)
        bad_meta[key] = bad_val
        meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
        with pytest.raises(ArtifactError, match=match):
            load_model_bundle(mpath)

    # Non-estimator pickled object must be rejected
    bad_est = tmp_path / "m" / "dict_obj.joblib"
    joblib.dump({"not": "an estimator"}, bad_est)
    from bearing_fault_detection.persistence import _sha256_file

    bad_dict_meta = dict(base_meta)
    bad_dict_meta["model_sha256"] = _sha256_file(bad_est)
    bad_est.with_suffix(".meta.json").write_text(json.dumps(bad_dict_meta), encoding="utf-8")
    with pytest.raises(ArtifactError, match="predict"):
        load_model_bundle(bad_est)


def test_boundary_sampling_and_malformed_inputs(tmp_path: Path) -> None:
    """Test non-integer resampling, upsampling, NaN+resample, bool/object .npy, and bool overlap."""
    with pytest.raises(PreprocessingError):
        validate_window_params(2, True)  # type: ignore[arg-type]
    assert validate_window_params(2, 0.0) == 2
    assert validate_window_params(16, 0.99999) == 1

    # Non-integer downsampling (44100 -> 12000) & upsampling (12000 -> 24000)
    t = np.arange(4410, dtype=np.float64) / 44100.0
    sig = np.sin(2.0 * np.pi * 200.0 * t)
    down = resample_signal(sig, 44100, 12000)
    assert down.size == 1200
    assert np.all(np.isfinite(down))
    up = resample_signal(down, 12000, 24000)
    assert up.size == 2400

    # End-aligned NaN/Inf interpolated safely before resampling
    end_bad = np.ones(1024, dtype=np.float64)
    end_bad[0] = np.nan
    end_bad[-1] = np.inf
    rec = RawRecording("R", "R.mat", "R.mat", "DE", end_bad, 48000, None, "missing", compute_signal_sha256(end_bad), "X_DE_time")
    wins, rej = segment_recording(rec, window_length=64, target_sampling_rate_hz=12000, nan_policy="linear_interpolate")
    assert rej == 0 and len(wins) >= 1 and all(np.all(np.isfinite(w.signal)) for w in wins)

    # NaN + reject_window + resampling required must fail clearly instead of poisoning FIR filter
    with pytest.raises(PreprocessingError, match="Cannot resample"):
        segment_recording(rec, window_length=64, target_sampling_rate_hz=12000, nan_policy="reject_window")

    # Complex / 3D .mat & bool / object .npy rejected
    p_cplx = tmp_path / "c.mat"
    savemat(str(p_cplx), {"X1_DE_time": np.array([1 + 2j, 3 + 4j])})
    with pytest.raises(DataLoadError, match="numeric"):
        load_cwru_mat(p_cplx, sampling_rate_hz=12000)

    p_bool = tmp_path / "b.npy"
    np.save(str(p_bool), np.array([True, False, True]))
    with pytest.raises(DataLoadError, match="numeric"):
        load_generic_signal_file(p_bool, sampling_rate_hz=12000)

    p_obj = tmp_path / "o.npy"
    np.save(str(p_obj), np.array(["a", "b"], dtype=object), allow_pickle=True)
    with pytest.raises(DataLoadError, match="Failed to read NumPy"):
        load_generic_signal_file(p_obj, sampling_rate_hz=12000)


def test_metrics_exact_hand_computed_reference() -> None:
    """Verify accuracy, balanced_accuracy, precision, recall, F1, and CM against hand calculation."""
    y_true = np.array(["A", "A", "B", "B", "C", "C"])
    y_pred = np.array(["A", "B", "B", "B", "C", "A"])
    # Per class:
    # A: tp=1, fp=1, fn=1 -> prec=0.5, rec=0.5, f1=0.5
    # B: tp=2, fp=1, fn=0 -> prec=2/3, rec=1.0, f1=0.8
    # C: tp=1, fp=0, fn=1 -> prec=1.0, rec=0.5, f1=2/3
    metrics, cm = _compute_classification_metrics(y_true, y_pred, ["A", "B", "C"])
    assert cm == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert metrics["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 0.5) / 3, abs=1e-4)
    assert metrics["precision_macro"] == pytest.approx((0.5 + 2 / 3 + 1.0) / 3, abs=1e-4)
    assert metrics["recall_macro"] == pytest.approx((0.5 + 1.0 + 0.5) / 3, abs=1e-4)
    assert metrics["f1_macro"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3, abs=1e-4)
    assert metrics["accuracy_wilson_95_ci"] == wilson_95_ci(4, 6)
    assert wilson_95_ci(10, 10) == [0.7225, 1.0]
    assert wilson_95_ci(1, 1) == [0.2065, 1.0]
    assert wilson_95_ci(0, 0) == [0.0, 0.0]
