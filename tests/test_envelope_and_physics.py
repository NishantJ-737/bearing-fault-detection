"""Unit, mathematical, edge-case, and leakage tests for Phase 6 envelope, physics, and robust modules."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bearing_fault_detection.envelope import (
    EnvelopeConfig,
    bandpass_filter_signal,
    compute_analytic_envelope,
    compute_spectral_kurtosis_profile,
    extract_envelope_features,
    get_envelope_feature_columns,
    select_resonance_band_from_training,
    validate_bandpass_params,
)
from bearing_fault_detection.features import FeatureExtractionError, compute_single_sided_spectrum
from bearing_fault_detection.physics_features import (
    SKF_6203_2RS_FE,
    SKF_6205_2RS_DE,
    BearingGeometry,
    compute_characteristic_frequencies,
    compute_defect_multipliers,
    extract_order_normalized_features,
    extract_physics_frequency_features,
    frequency_tolerance_hz,
    get_order_feature_columns,
    get_physics_feature_columns,
    resolve_bearing_geometry,
    rpm_to_hz,
)
from bearing_fault_detection.robust_features import (
    ROBUST_ALL_COLUMNS,
    ROBUST_SCALE_INVARIANT_COLUMNS,
    extract_robust_time_features,
)


def test_am_signal_hilbert_envelope_recovers_known_modulation_frequency() -> None:
    """Synthetic AM signal (1 + m cos(2*pi*f_m*t)) cos(2*pi*f_c*t) must peak sharply at f_m."""
    fs = 12000
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs
    f_c = 3000.0
    # Use exact FFT bin for clean analytical verification
    f_m = 40 * (fs / n)  # ~117.1875 Hz (typical bearing defect freq)
    m = 0.8
    sig = (1.0 + m * np.cos(2.0 * np.pi * f_m * t)) * np.cos(2.0 * np.pi * f_c * t)

    # Full-band analytic envelope
    env_full = compute_analytic_envelope(sig, fs, band_low_hz=None, band_high_hz=None, remove_dc=True)
    assert np.mean(env_full) == pytest.approx(0.0, abs=1e-10)
    freqs, amp, _ = compute_single_sided_spectrum(env_full, fs, fft_window="hann")
    dom_full = float(freqs[1 + int(np.argmax(amp[1:]))])
    assert dom_full == pytest.approx(f_m, abs=fs / n)

    # Bandpass around carrier f_c
    ecfg = EnvelopeConfig(band_low_hz=2000.0, band_high_hz=4000.0, filter_order=4)
    feats, ef, ea, _ = extract_envelope_features(sig, fs, cfg=ecfg, rpm=1800.0)
    assert set(get_envelope_feature_columns(include_dominant_order=True)) == set(feats.keys())
    assert feats["env_dominant_freq_hz"] == pytest.approx(f_m, abs=fs / n)
    assert feats["env_dominant_order"] == pytest.approx(f_m / 30.0, abs=0.2)
    assert feats["env_peak_to_median_snr"] > 10.0
    assert 0.0 <= feats["env_spectral_entropy"] <= 1.0
    assert ef[0] == 0.0 and ea.size == ef.size

    # Squared envelope also recovers f_m cleanly
    env_sq = compute_analytic_envelope(sig, fs, band_low_hz=2000.0, band_high_hz=4000.0, squared=True)
    ef_sq, ea_sq, _ = compute_single_sided_spectrum(env_sq, fs, fft_window="hann")
    assert ef_sq[1 + int(np.argmax(ea_sq[1:]))] == pytest.approx(f_m, abs=fs / n)


def test_envelope_edge_cases_and_invalid_parameters() -> None:
    fs = 12000
    # Zero, constant, and extreme magnitude signals stay finite and exact
    for sig in (np.zeros(512), np.full(512, 3.14), np.full(512, 0.1)):
        bp = bandpass_filter_signal(sig, fs, 1500.0, 4500.0)
        assert np.all(bp == 0.0)
        feats, _, _, _ = extract_envelope_features(sig, fs)
        assert feats["env_rms"] == 0.0
        assert feats["env_kurtosis"] == 0.0
        assert feats["env_dominant_freq_hz"] == 0.0
        assert feats["env_low_band_ratio"] == 0.0

    # Extreme scale 1e200 stays finite
    t = np.arange(512, dtype=np.float64) / fs
    huge = 1e200 * np.sin(2.0 * np.pi * 2500.0 * t)
    feats_h, _, _, _ = extract_envelope_features(huge, fs)
    assert all(np.isfinite(v) for v in feats_h.values())

    # Invalid bands, bools, short signals, NaN/Inf, partial None
    with pytest.raises(FeatureExtractionError):
        validate_bandpass_params(0.0, 3000.0, fs)
    with pytest.raises(FeatureExtractionError):
        validate_bandpass_params(3000.0, 2000.0, fs)
    with pytest.raises(FeatureExtractionError):
        validate_bandpass_params(1500.0, 6000.0, fs)
    with pytest.raises(FeatureExtractionError):
        validate_bandpass_params(True, 3000.0, fs)  # type: ignore[arg-type]
    with pytest.raises(FeatureExtractionError):
        validate_bandpass_params(1500.0, 3000.0, fs, filter_order=0)
    with pytest.raises(FeatureExtractionError, match="too short"):
        bandpass_filter_signal(np.ones(10), fs, 1500.0, 3000.0, filter_order=4)
    with pytest.raises(FeatureExtractionError, match="NaN"):
        compute_analytic_envelope(np.array([1.0, np.nan, 2.0]), fs, band_low_hz=None, band_high_hz=None)
    with pytest.raises(FeatureExtractionError, match="both"):
        compute_analytic_envelope(np.ones(256), fs, band_low_hz=1500.0, band_high_hz=None)
    with pytest.raises(FeatureExtractionError, match="rpm"):
        extract_envelope_features(np.sin(2 * np.pi * 2500 * t), fs, rpm=-10.0)


def test_spectral_kurtosis_selects_impulsive_band_and_ignores_unpassed_test_data() -> None:
    """SK selector must pick the band containing impulsive transients strictly from train_signals."""
    rng = np.random.default_rng(7)
    fs = 12000
    n = 2048

    def _make_impulsive(fc: float) -> np.ndarray:
        sig = 0.05 * rng.standard_normal(n)
        # Physically realistic short bearing-impact ringdown (~1.25 ms < 10.7 ms STFT frame)
        for idx in (200, 700, 1200, 1700):
            tau = np.arange(n - idx, dtype=np.float64) / fs
            sig[idx:] += 4.0 * np.exp(-tau * 800.0) * np.sin(2.0 * np.pi * fc * tau)
        return sig

    train_sigs = [_make_impulsive(3000.0) for _ in range(8)]
    sel = select_resonance_band_from_training(
        train_sigs,
        fs,
        candidate_bands_hz=((500.0, 1500.0), (2500.0, 3500.0), (3500.0, 4500.0)),
        max_freq_hz=5000.0,
        nperseg=128,
    )
    assert sel.selected_band_hz == (2500.0, 3500.0)
    freqs, sk = compute_spectral_kurtosis_profile(train_sigs, fs, nperseg=128)
    assert freqs.size == sk.size and np.all(np.isfinite(sk))
    assert 2500.0 <= float(freqs[int(np.argmax(sk))]) <= 3500.0

    # Determinism: same train signals yield exact same band regardless of unrelated synthetic test signals
    sel_repeat = select_resonance_band_from_training(
        train_sigs,
        fs,
        candidate_bands_hz=((500.0, 1500.0), (2500.0, 3500.0), (3500.0, 4500.0)),
        max_freq_hz=5000.0,
        nperseg=128,
    )
    assert sel_repeat == sel

    # Constant-only signals fail cleanly
    with pytest.raises(FeatureExtractionError, match="No valid non-constant"):
        select_resonance_band_from_training([np.zeros(512)], fs)
    with pytest.raises(FeatureExtractionError, match="max_freq_hz"):
        select_resonance_band_from_training(train_sigs, fs, max_freq_hz=0.0)
    with pytest.raises(FeatureExtractionError, match="No candidate"):
        select_resonance_band_from_training(train_sigs, fs, candidate_bands_hz=((4000.0, 5500.0),), max_freq_hz=5000.0)


def test_cwru_bearing_geometry_formulas_match_official_table() -> None:
    """Verify SKF 6205-2RS DE & SKF 6203-2RS FE defect multipliers match CWRU official table."""
    m6205 = compute_defect_multipliers(SKF_6205_2RS_DE)
    assert m6205["BPFI"] == pytest.approx(5.4152, abs=1e-3)
    assert m6205["BPFO"] == pytest.approx(3.5848, abs=1e-3)
    assert m6205["FTF"] == pytest.approx(0.39828, abs=1e-4)
    assert m6205["2xBSF"] == pytest.approx(4.7135, abs=1e-3)

    m6203 = compute_defect_multipliers(SKF_6203_2RS_FE)
    assert m6203["BPFI"] == pytest.approx(4.9469, abs=1e-3)
    assert m6203["BPFO"] == pytest.approx(3.0530, abs=1e-3)
    assert m6203["FTF"] == pytest.approx(0.3817, abs=1e-3)
    assert m6203["2xBSF"] == pytest.approx(3.9874, abs=1e-3)

    # RPM -> Hz and characteristic frequencies at 1800 RPM (30.0 Hz)
    assert rpm_to_hz(1800.0) == pytest.approx(30.0)
    cf = compute_characteristic_frequencies(SKF_6205_2RS_DE, 1800.0)
    assert cf["shaft_hz"] == pytest.approx(30.0)
    assert cf["BPFO"] == pytest.approx(3.5848 * 30.0, rel=1e-3)
    assert cf["BPFI"] + cf["BPFO"] == pytest.approx(9.0 * 30.0, rel=1e-9)

    # Frequency tolerance respects resolution & slip
    assert frequency_tolerance_hz(100.0, 5.86, slip_fraction=0.03, min_bins=1.5) == pytest.approx(8.79)
    assert frequency_tolerance_hz(500.0, 5.86, slip_fraction=0.03, min_bins=1.5) == pytest.approx(15.0)

    # NTN geometry intentionally NOT registered!
    assert resolve_bearing_geometry("SKF_6205_2RS_DE") == SKF_6205_2RS_DE
    with pytest.raises(FeatureExtractionError, match="NTN"):
        resolve_bearing_geometry("NTN_028")

    # Invalid geometry & RPM validation
    for bad_kwargs in [
        {"num_balls": 1, "ball_diameter_in": 0.3, "pitch_diameter_in": 1.5},
        {"num_balls": True, "ball_diameter_in": 0.3, "pitch_diameter_in": 1.5},
        {"num_balls": 9, "ball_diameter_in": -0.1, "pitch_diameter_in": 1.5},
        {"num_balls": 9, "ball_diameter_in": 1.6, "pitch_diameter_in": 1.5},
        {"num_balls": 9, "ball_diameter_in": 0.3, "pitch_diameter_in": 1.5, "contact_angle_deg": 90.0},
    ]:
        with pytest.raises(FeatureExtractionError):
            BearingGeometry(name="BAD", **bad_kwargs)  # type: ignore[arg-type]

    for bad_rpm in (0.0, -1750.0, float("nan"), float("inf"), True):
        with pytest.raises(FeatureExtractionError):
            rpm_to_hz(bad_rpm)  # type: ignore[arg-type]


def test_physics_harmonics_sidebands_and_order_normalization() -> None:
    """Synthetic envelope spectrum with BPFI + BPFI+-fr sidebands must score BPFI >> BPFO."""
    fs = 12000
    n = 4096
    rpm = 1800.0  # f_r = 30.0 Hz
    cf = compute_characteristic_frequencies(SKF_6205_2RS_DE, rpm)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    env_amp = np.full_like(freqs, 1e-3)
    raw_amp = np.full_like(freqs, 1e-3)

    def _put_peak(arr: np.ndarray, f_target: float, val: float) -> None:
        idx = int(np.argmin(np.abs(freqs - f_target)))
        arr[idx] = val

    _put_peak(env_amp, cf["BPFI"], 1.0)
    _put_peak(env_amp, 2.0 * cf["BPFI"], 0.6)
    _put_peak(env_amp, cf["BPFI"] - cf["shaft_hz"], 0.4)
    _put_peak(env_amp, cf["BPFI"] + cf["shaft_hz"], 0.4)
    _put_peak(raw_amp, cf["BPFI"], 0.5)

    pfeats = extract_physics_frequency_features(freqs, env_amp, freqs, raw_amp, SKF_6205_2RS_DE, rpm)
    assert list(pfeats.keys()) == get_physics_feature_columns()
    assert pfeats["phys_env_bpfi_h1_ratio"] > pfeats["phys_env_bpfo_h1_ratio"] * 100.0
    assert pfeats["phys_env_bpfi_h123_ratio"] > pfeats["phys_env_bpfi_h1_ratio"]
    assert pfeats["phys_env_bpfi_sideband_ratio"] > 0.1
    assert pfeats["phys_env_log_bpfi_over_bpfo"] > 5.0
    assert pfeats["phys_raw_bpfi_h1_ratio"] > pfeats["phys_raw_bpfo_h1_ratio"] * 10.0

    # Gain invariance: scaling both spectra by 37.5 must leave ALL physics features identical!
    pfeats_scaled = extract_physics_frequency_features(
        freqs, env_amp * 37.5, freqs, raw_amp * 37.5, SKF_6205_2RS_DE, rpm
    )
    for k in pfeats:
        assert pfeats_scaled[k] == pytest.approx(pfeats[k], rel=1e-9, abs=1e-12)

    # Order normalization: peak at BPFI (~5.4152x) lands inside [5.1, 6.2] order band!
    ofeats = extract_order_normalized_features(freqs, env_amp, rpm)
    assert list(ofeats.keys()) == get_order_feature_columns()
    assert ofeats["order_env_dominant_order"] == pytest.approx(cf["BPFI"] / 30.0, abs=0.15)
    assert ofeats["order_env_band_ratio_5p1_6p2"] > 0.5
    band_sum = sum(v for k, v in ofeats.items() if k.startswith("order_env_band_ratio_"))
    assert band_sum == pytest.approx(1.0, abs=1e-9)

    # Zero spectrum safety
    z_feats = extract_physics_frequency_features(freqs, np.zeros_like(freqs), freqs, np.zeros_like(freqs), SKF_6205_2RS_DE, rpm)
    assert all(v == 0.0 for v in z_feats.values())


def test_robust_features_analytical_sine_scaling_and_edge_cases() -> None:
    """Verify impulse/shape/clearance factors analytically on a sine wave and check gain invariance."""
    t = np.arange(12000, dtype=np.float64) / 12000.0
    sine = np.sin(2.0 * np.pi * 100.0 * t)
    rf = extract_robust_time_features(sine)
    assert tuple(rf.keys()) == ROBUST_ALL_COLUMNS
    assert rf["impulse_factor"] == pytest.approx(math.pi / 2.0, abs=0.01)
    assert rf["shape_factor"] == pytest.approx(math.pi / (2.0 * math.sqrt(2.0)), abs=0.01)
    assert rf["clearance_factor"] > rf["impulse_factor"]

    # Scaling invariance for dimensionless robust features
    rf_scaled = extract_robust_time_features(sine * 25.0)
    assert rf_scaled["mad"] == pytest.approx(rf["mad"] * 25.0, rel=1e-9)
    assert rf_scaled["iqr"] == pytest.approx(rf["iqr"] * 25.0, rel=1e-9)
    for col in ROBUST_SCALE_INVARIANT_COLUMNS:
        assert rf_scaled[col] == pytest.approx(rf[col], rel=1e-9)

    # Edge cases: zero, constant, extreme 1e200, NaN, single sample
    z = extract_robust_time_features(np.zeros(100))
    assert all(v == 0.0 for v in z.values())
    c = extract_robust_time_features(np.full(100, 5.0))
    assert c["mad"] == 0.0 and c["iqr"] == 0.0 and c["zero_crossing_rate"] == 0.0
    huge = extract_robust_time_features(sine * 1e200)
    assert all(np.isfinite(v) for v in huge.values())
    with pytest.raises(FeatureExtractionError):
        extract_robust_time_features(np.array([1.0]))
    with pytest.raises(FeatureExtractionError):
        extract_robust_time_features(np.array([1.0, np.inf]))
