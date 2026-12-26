"""Mathematical correctness tests using analytically predictable signals."""

from __future__ import annotations

import numpy as np
import pytest

from bearing_fault_detection.features import (
    FeatureConfig,
    FeatureExtractionError,
    compute_kurtosis,
    compute_rms,
    compute_single_sided_spectrum,
    extract_frequency_domain_features,
    extract_time_domain_features,
    get_feature_columns,
)


def test_rms_constant_and_sinusoid() -> None:
    assert compute_rms(np.full(500, 3.5)) == pytest.approx(3.5, rel=1e-12)
    assert compute_rms(np.zeros(500)) == 0.0

    # Integer number of cycles: exact RMS = A / sqrt(2)
    fs = 12000
    t = np.arange(fs, dtype=np.float64) / fs
    amp = 4.0
    sine = amp * np.sin(2.0 * np.pi * 250.0 * t)
    assert compute_rms(sine) == pytest.approx(amp / np.sqrt(2.0), rel=1e-6)


def test_kurtosis_conventions() -> None:
    # Constant and zero signals return 0.0 for Fisher excess kurtosis, 3.0 for Pearson
    assert compute_kurtosis(np.zeros(100), fisher=True) == 0.0
    assert compute_kurtosis(np.full(100, 7.0), fisher=True) == 0.0
    assert compute_kurtosis(np.full(100, 7.0), fisher=False) == 3.0

    # Sinusoid excess kurtosis is theoretically -1.5 (Pearson kurtosis = +1.5)
    t = np.arange(12000, dtype=np.float64) / 12000.0
    sine = np.sin(2.0 * np.pi * 100.0 * t)
    assert compute_kurtosis(sine, fisher=True) == pytest.approx(-1.5, abs=0.02)
    assert compute_kurtosis(sine, fisher=False) == pytest.approx(1.5, abs=0.02)

    # Impulsive signal must have much larger kurtosis than Gaussian noise
    rng = np.random.default_rng(0)
    gauss = rng.standard_normal(4096)
    impulsive = gauss.copy()
    impulsive[::512] += 15.0
    assert compute_kurtosis(impulsive, fisher=True) > compute_kurtosis(gauss, fisher=True) + 20.0


def test_fft_dominant_frequency_and_bin_axis() -> None:
    fs = 12000
    n = 2048
    target_bin = 100
    f0 = target_bin * fs / n  # exact FFT bin (~585.9375 Hz)
    t = np.arange(n, dtype=np.float64) / fs
    amp = 2.5
    sine = amp * np.sin(2.0 * np.pi * f0 * t)

    freqs, mag, _ = compute_single_sided_spectrum(sine, fs, fft_window="hann")
    assert freqs[0] == 0.0
    assert freqs[-1] == pytest.approx(fs / 2.0)
    assert np.diff(freqs)[0] == pytest.approx(fs / n)
    assert freqs[int(np.argmax(mag))] == pytest.approx(f0, abs=1e-9)
    assert float(np.max(mag)) == pytest.approx(amp, rel=0.02)

    fcfg = FeatureConfig()
    feats = extract_frequency_domain_features(sine, fs, cfg=fcfg)
    assert feats["fft_dominant_freq_hz"] == pytest.approx(f0, abs=1e-6)
    assert feats["fft_spectral_centroid_hz"] == pytest.approx(f0, abs=2.0)
    assert feats["fft_band_ratio_500_1500_hz"] > 0.99
    ratio_sum = sum(v for k, v in feats.items() if k.startswith("fft_band_ratio_"))
    assert ratio_sum == pytest.approx(1.0, abs=1e-9)


def test_fft_different_sampling_rates() -> None:
    for fs in (8000, 12000, 48000):
        n = 2048
        t = np.arange(n, dtype=np.float64) / fs
        f_target = 375.0
        sig = np.sin(2.0 * np.pi * f_target * t)
        fcfg = FeatureConfig(frequency_bands_hz=((0.0, fs / 4.0), (fs / 4.0, fs / 2.0)))
        feats = extract_frequency_domain_features(sig, fs, cfg=fcfg)
        assert feats["fft_dominant_freq_hz"] == pytest.approx(f_target, abs=fs / n)


def test_zero_constant_and_extreme_values_safe() -> None:
    for sig in [np.zeros(256), np.full(256, 42.0), np.full(256, 1e-200), np.sin(np.linspace(0, 50, 256)) * 1e200]:
        tf = extract_time_domain_features(sig)
        ff = extract_frequency_domain_features(sig, 12000)
        assert all(np.isfinite(v) for v in tf.values()), f"Non-finite time feat: {tf}"
        assert all(np.isfinite(v) for v in ff.values()), f"Non-finite freq feat: {ff}"

    zero_tf = extract_time_domain_features(np.zeros(256))
    assert zero_tf["rms"] == 0.0
    assert zero_tf["crest_factor"] == 0.0
    assert zero_tf["kurtosis"] == 0.0
    assert zero_tf["skewness"] == 0.0

    with pytest.raises(FeatureExtractionError):
        compute_rms(np.array([1.0, np.nan]))
    # Default ML feature set excludes 'mean' (22 features) because drop_dc_offset=True leaves ~1e-17 residual
    cols_default = get_feature_columns()
    assert len(cols_default) == 22
    assert "mean" not in cols_default
    assert len(get_feature_columns(FeatureConfig(include_mean=True))) == 23
    # Constant signal direct time-domain check still computes exact mean
    assert extract_time_domain_features(np.full(64, 3.5))["mean"] == pytest.approx(3.5)
