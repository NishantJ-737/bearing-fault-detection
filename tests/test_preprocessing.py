"""Tests for preprocessing, anti-aliased resampling, and window segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from bearing_fault_detection.preprocessing import (
    PreprocessingError,
    apply_matched_lowpass,
    resample_signal,
    segment_recording,
    validate_window_params,
)
from tests.conftest import make_recording


def test_window_count_and_provenance() -> None:
    rec = make_recording("IR007_0", "InnerRace", fault_diameter_in=0.007, motor_load_hp=0, n_samples=4096)
    wins, rejected = segment_recording(rec, window_length=2048, overlap=0.5)
    assert rejected == 0
    # Starts: 0, 1024, 2048 -> 3 windows
    assert len(wins) == 3
    assert [w.start_sample for w in wins] == [0, 1024, 2048]
    assert all(w.recording_id == "IR007_0" for w in wins)
    assert all(w.source_hash == rec.signal_sha256 for w in wins)
    assert all(abs(float(np.mean(w.signal))) < 1e-12 for w in wins)


def test_exact_window_length_and_shorter_rejected() -> None:
    rec_exact = make_recording("N0", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=2048)
    wins, _ = segment_recording(rec_exact, window_length=2048, overlap=0.5)
    assert len(wins) == 1

    rec_short = make_recording("N1", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=100)
    with pytest.raises(PreprocessingError, match="shorter than window_length"):
        segment_recording(rec_short, window_length=2048, overlap=0.5)


@pytest.mark.parametrize("wlen,overlap", [(0, 0.5), (1, 0.0), (-8, 0.5), (256, -0.1), (256, 1.0), (256, 1.2)])
def test_invalid_window_params(wlen: int, overlap: float) -> None:
    with pytest.raises(PreprocessingError):
        validate_window_params(wlen, overlap)


def test_nan_policies() -> None:
    rec = make_recording("N0", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=4096)
    bad = rec.signal.copy()
    bad[50] = np.nan
    bad_rec = type(rec)(**{**rec.__dict__, "signal": bad})

    wins, rej = segment_recording(bad_rec, window_length=1024, overlap=0.0, nan_policy="reject_window")
    assert rej == 1
    assert len(wins) == 3

    with pytest.raises(PreprocessingError, match="reject_recording"):
        segment_recording(bad_rec, window_length=1024, overlap=0.0, nan_policy="reject_recording")

    wins_interp, rej_interp = segment_recording(
        bad_rec, window_length=1024, overlap=0.0, nan_policy="linear_interpolate"
    )
    assert rej_interp == 0
    assert len(wins_interp) == 4
    assert all(np.all(np.isfinite(w.signal)) for w in wins_interp)


def test_resample_48k_to_12k_preserves_low_freq_and_attenuates_alias() -> None:
    fs_src = 48000
    fs_dst = 12000
    t = np.arange(fs_src, dtype=np.float64) / fs_src
    # 120 Hz survives; 10000 Hz exceeds 6000 Hz Nyquist and should be attenuated by anti-alias filter
    sig = np.sin(2.0 * np.pi * 120.0 * t) + np.sin(2.0 * np.pi * 10000.0 * t)
    down = resample_signal(sig, fs_src, fs_dst)
    assert down.size == fs_dst
    freqs = np.fft.rfftfreq(down.size, d=1.0 / fs_dst)
    mag = np.abs(np.fft.rfft(down)) / (down.size / 2.0)
    idx_120 = int(np.argmin(np.abs(freqs - 120.0)))
    idx_alias = int(np.argmin(np.abs(freqs - 2000.0)))  # 10 kHz aliased to 2 kHz if unfiltered
    assert mag[idx_120] > 0.9
    assert mag[idx_alias] < 0.05


def test_matched_lowpass_attenuates_above_cutoff_and_validates() -> None:
    fs = 12000
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs
    f_pass = 341 * fs / n  # ~999.02 Hz (exact FFT bin -> no rectangular spectral leakage)
    f_stop = 1911 * fs / n  # ~5598.63 Hz (exact FFT bin above 5000 Hz cutoff)
    sig = np.sin(2.0 * np.pi * f_pass * t) + np.sin(2.0 * np.pi * f_stop * t)
    filt = apply_matched_lowpass(sig, fs, 5000.0)
    freqs = np.fft.rfftfreq(filt.size, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(filt)) / (filt.size / 2.0)
    assert mag[int(np.argmin(np.abs(freqs - f_pass)))] > 0.99
    assert mag[int(np.argmin(np.abs(freqs - f_stop)))] < 0.05

    with pytest.raises(PreprocessingError, match="lowpass_cutoff_hz"):
        apply_matched_lowpass(sig, fs, 7000.0)
    with pytest.raises(PreprocessingError, match="too short"):
        apply_matched_lowpass(np.ones(10), fs, 5000.0)
