"""Hilbert envelope demodulation and training-only Spectral Kurtosis band selection.

References:
  - Antoni, J. (2006). The spectral kurtosis: a useful tool for characterising
    non-stationary signals. Mechanical Systems and Signal Processing, 20(2), 282-307.
  - Randall, R. B., & Antoni, J. (2011). Rolling element bearing diagnostics--A tutorial.
    Mechanical Systems and Signal Processing, 25(2), 485-520.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, stft

from bearing_fault_detection.features import (
    FeatureExtractionError,
    compute_kurtosis,
    compute_rms,
    compute_single_sided_spectrum,
    extract_time_domain_features,
)

DEFAULT_CANDIDATE_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (500.0, 1500.0),
    (1500.0, 2500.0),
    (2500.0, 3500.0),
    (3500.0, 4500.0),
    (1500.0, 4500.0),
    (2000.0, 4500.0),
)

DEFAULT_FIXED_RESONANCE_BAND_HZ: tuple[float, float] = (1500.0, 4500.0)


@dataclass(frozen=True)
class EnvelopeConfig:
    """Configuration for bandpass Hilbert envelope extraction."""

    band_low_hz: float = 1500.0
    band_high_hz: float = 4500.0
    filter_order: int = 4
    fft_window: str = "hann"
    low_band_hz: tuple[float, float] = (10.0, 200.0)
    use_squared_envelope: bool = False


@dataclass(frozen=True)
class SpectralKurtosisSelection:
    """Result of training-only Spectral Kurtosis resonance-band selection."""

    selected_band_hz: tuple[float, float]
    band_scores: dict[str, float]
    n_training_windows: int
    nperseg: int
    sampling_rate_hz: int
    max_freq_hz: float


def validate_bandpass_params(
    low_hz: float,
    high_hz: float,
    sampling_rate_hz: int,
    filter_order: int = 4,
) -> None:
    """Validate Butterworth bandpass filter cutoffs, order, and sampling rate."""
    if isinstance(sampling_rate_hz, bool) or sampling_rate_hz <= 0:
        raise FeatureExtractionError(
            f"sampling_rate_hz must be a positive integer, got {sampling_rate_hz!r}."
        )
    if isinstance(filter_order, bool) or not isinstance(filter_order, int) or filter_order < 1:
        raise FeatureExtractionError(
            f"filter_order must be an integer >= 1, got {filter_order!r}."
        )
    if isinstance(low_hz, bool) or isinstance(high_hz, bool):
        raise FeatureExtractionError("Bandpass cutoffs cannot be booleans.")
    lo = float(low_hz)
    hi = float(high_hz)
    nyquist = float(sampling_rate_hz) / 2.0
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise FeatureExtractionError(f"Bandpass cutoffs must be finite, got ({lo}, {hi}).")
    if lo <= 0.0 or hi <= lo or hi >= nyquist:
        raise FeatureExtractionError(
            f"Bandpass ({lo}, {hi}) Hz must satisfy 0 < low < high < Nyquist ({nyquist} Hz)."
        )


@lru_cache(maxsize=64)
def _cached_bandpass_sos(
    filter_order: int,
    low_hz: float,
    high_hz: float,
    sampling_rate_hz: int,
) -> np.ndarray:
    sos = butter(
        filter_order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=float(sampling_rate_hz),
        output="sos",
    )
    return np.asarray(sos, dtype=np.float64)


def bandpass_filter_signal(
    signal: np.ndarray,
    sampling_rate_hz: int,
    low_hz: float,
    high_hz: float,
    *,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter safely (handles constant/zero signals)."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise FeatureExtractionError("Bandpass input must be a 1-D signal with >= 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Bandpass input contains NaN or Inf values.")
    validate_bandpass_params(low_hz, high_hz, sampling_rate_hz, filter_order=filter_order)

    # scipy sosfiltfilt requires padlen = 3 * (2 * n_sections + 1 - min_zeros);
    # for bandpass order N, sos has N sections -> padlen = 3 * (2*N + 1) max.
    min_len = 3 * (2 * filter_order + 1) + 1
    if arr.size < min_len:
        raise FeatureExtractionError(
            f"Signal length ({arr.size}) is too short for order-{filter_order} zero-phase "
            f"bandpass filter (minimum {min_len} samples)."
        )

    if bool(np.all(arr == arr[0])):
        return np.zeros_like(arr)

    scale = float(np.max(np.abs(arr - float(np.mean(arr)))))
    if scale == 0.0:
        return np.zeros_like(arr)

    centered_norm = (arr - float(np.mean(arr))) / scale
    sos = _cached_bandpass_sos(filter_order, float(low_hz), float(high_hz), int(sampling_rate_hz))
    filtered_norm = sosfiltfilt(sos, centered_norm)
    return np.asarray(filtered_norm * scale, dtype=np.float64)


def compute_analytic_envelope(
    signal: np.ndarray,
    sampling_rate_hz: int,
    *,
    band_low_hz: float | None = 1500.0,
    band_high_hz: float | None = 4500.0,
    filter_order: int = 4,
    remove_dc: bool = True,
    squared: bool = False,
) -> np.ndarray:
    """Extract the (optionally bandpass-filtered & DC-removed) Hilbert amplitude envelope.

    When both band_low_hz and band_high_hz are None, demodulates the full-band DC-removed
    signal directly (useful for clean synthetic AM tests).
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise FeatureExtractionError("Envelope requires a 1-D signal with >= 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Envelope input contains NaN or Inf values.")

    if (band_low_hz is None) != (band_high_hz is None):
        raise FeatureExtractionError("Specify both band_low_hz and band_high_hz, or neither.")

    if band_low_hz is not None and band_high_hz is not None:
        bp = bandpass_filter_signal(
            arr,
            sampling_rate_hz,
            band_low_hz,
            band_high_hz,
            filter_order=filter_order,
        )
    else:
        bp = arr - float(np.mean(arr))

    if float(np.max(np.abs(bp))) == 0.0:
        return np.zeros_like(bp)

    # Scale to avoid overflow/underflow inside Hilbert FFT for extreme magnitudes.
    scale = float(np.max(np.abs(bp)))
    analytic = hilbert(bp / scale)
    mag_norm = np.abs(analytic)
    if squared:
        env = mag_norm * mag_norm
        if remove_dc:
            env = env - float(np.mean(env))
        with np.errstate(over="ignore"):
            out = env * (scale * scale)
        out = np.where(np.isfinite(out), out, float(np.finfo(np.float64).max))
        return np.asarray(out, dtype=np.float64)

    if remove_dc:
        mag_norm = mag_norm - float(np.mean(mag_norm))
    return np.asarray(mag_norm * scale, dtype=np.float64)


def compute_spectral_kurtosis_profile(
    signals: Sequence[np.ndarray],
    sampling_rate_hz: int,
    *,
    nperseg: int = 128,
    noverlap: int | None = None,
    pooling: str = "per_window_mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute STFT Spectral Kurtosis SK(f) = E[|X(t,f)|^4] / E[|X(t,f)|^2]^2 - 2.

    Follows Antoni (2006) Eq. (17) for complex analytic STFT envelopes, where stationary
    Gaussian noise yields SK ~ 0 and impulsive bearing transients yield SK > 0.

    Pooling modes:
      - "per_window_mean" (default): computes SK_w(f) per window and averages across
        windows, eliminating cross-class spectral-shape mixture bias when heterogeneous
        classes (Normal + faults) are supplied together.
      - "per_window_median": median of SK_w(f) across windows (robust to outlier bursts).
      - "pooled": pools unit-normalized |X|^2 and |X|^4 moments across windows (retained
        for reproducing archived Phase 6 runs; note that pooling across heterogeneous
        stationary spectra inflates SK via between-window spectral variance).
    """
    if pooling not in {"per_window_mean", "per_window_median", "pooled"}:
        raise FeatureExtractionError(
            f"Unsupported pooling mode {pooling!r}; expected 'per_window_mean', 'per_window_median', or 'pooled'."
        )
    if sampling_rate_hz <= 0:
        raise FeatureExtractionError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")
    if not signals:
        raise FeatureExtractionError("Cannot compute spectral kurtosis on an empty signal list.")
    if nperseg < 8:
        raise FeatureExtractionError(f"nperseg must be >= 8, got {nperseg}.")
    ov = nperseg // 2 if noverlap is None else int(noverlap)
    if not (0 <= ov < nperseg):
        raise FeatureExtractionError(f"noverlap must satisfy 0 <= noverlap < {nperseg}, got {ov}.")

    sum_m2: np.ndarray | None = None
    sum_m4: np.ndarray | None = None
    per_win_sk: list[np.ndarray] = []
    freqs_ref: np.ndarray | None = None
    total_frames = 0

    for sig in signals:
        arr = np.asarray(sig, dtype=np.float64)
        if arr.ndim != 1 or arr.size < nperseg or not np.all(np.isfinite(arr)):
            continue
        if bool(np.all(arr == arr[0])):
            continue
        centered = arr - float(np.mean(arr))
        scale = float(np.max(np.abs(centered)))
        if scale == 0.0:
            continue
        freqs, _, zxx = stft(
            centered / scale,
            fs=float(sampling_rate_hz),
            window="hann",
            nperseg=nperseg,
            noverlap=ov,
            boundary=None,
            padded=False,
        )
        if zxx.shape[1] == 0:
            continue
        mag2 = np.abs(zxx) ** 2
        mag4 = mag2 * mag2
        row_m2 = np.mean(mag2, axis=1)
        row_m4 = np.mean(mag4, axis=1)
        norm_factor = float(np.mean(row_m2))
        if norm_factor <= 0.0 or not np.isfinite(norm_factor):
            continue
        if pooling == "pooled":
            row_m2 = row_m2 / norm_factor
            row_m4 = row_m4 / (norm_factor * norm_factor)
            if sum_m2 is None or sum_m4 is None:
                sum_m2 = row_m2
                sum_m4 = row_m4
                freqs_ref = freqs
            else:
                sum_m2 = sum_m2 + row_m2
                sum_m4 = sum_m4 + row_m4
        else:
            sk_w = np.zeros_like(row_m2)
            valid_w = row_m2 > 1e-12
            sk_w[valid_w] = (row_m4[valid_w] / (row_m2[valid_w] * row_m2[valid_w])) - 2.0
            sk_w = np.where(np.isfinite(sk_w), sk_w, 0.0)
            per_win_sk.append(sk_w)
            freqs_ref = freqs
        total_frames += 1

    if freqs_ref is None or total_frames == 0:
        raise FeatureExtractionError("No valid non-constant signals available for spectral kurtosis.")

    if pooling == "pooled":
        assert sum_m2 is not None and sum_m4 is not None
        m2 = sum_m2 / float(total_frames)
        m4 = sum_m4 / float(total_frames)
        sk = np.zeros_like(m2)
        valid = m2 > 1e-12
        sk[valid] = (m4[valid] / (m2[valid] * m2[valid])) - 2.0
        sk = np.where(np.isfinite(sk), sk, 0.0)
        return freqs_ref, sk

    sk_mat = np.vstack(per_win_sk)
    agg = np.mean(sk_mat, axis=0) if pooling == "per_window_mean" else np.median(sk_mat, axis=0)
    return freqs_ref, np.where(np.isfinite(agg), agg, 0.0)


def select_resonance_band_from_training(
    train_signals: Sequence[np.ndarray],
    sampling_rate_hz: int,
    *,
    candidate_bands_hz: Sequence[tuple[float, float]] = DEFAULT_CANDIDATE_BANDS_HZ,
    max_freq_hz: float | None = None,
    nperseg: int = 128,
    pooling: str = "per_window_mean",
) -> SpectralKurtosisSelection:
    """Select the highest mean positive-excess Spectral Kurtosis band on TRAINING data only."""
    nyquist = float(sampling_rate_hz) / 2.0
    upper_limit = min(nyquist, float(max_freq_hz)) if max_freq_hz is not None else nyquist
    if upper_limit <= 0.0:
        raise FeatureExtractionError(f"max_freq_hz must be positive, got {max_freq_hz}.")

    valid_candidates: list[tuple[float, float]] = []
    for lo, hi in candidate_bands_hz:
        validate_bandpass_params(lo, hi, sampling_rate_hz, filter_order=4)
        if float(hi) <= upper_limit - 1e-9 or (max_freq_hz is None and float(hi) < nyquist):
            valid_candidates.append((float(lo), float(hi)))
    if not valid_candidates:
        raise FeatureExtractionError(
            f"No candidate resonance bands lie strictly below {upper_limit} Hz."
        )

    freqs, sk = compute_spectral_kurtosis_profile(
        train_signals, sampling_rate_hz, nperseg=nperseg, pooling=pooling
    )
    scores: dict[str, float] = {}
    best_band = valid_candidates[0]
    best_score = -np.inf
    for lo, hi in valid_candidates:
        mask = (freqs >= lo) & (freqs <= hi)
        score = float(np.mean(sk[mask])) if np.any(mask) else -np.inf
        key = f"{int(round(lo))}_{int(round(hi))}_hz"
        scores[key] = round(score, 6)
        if score > best_score:
            best_score = score
            best_band = (lo, hi)

    return SpectralKurtosisSelection(
        selected_band_hz=best_band,
        band_scores=scores,
        n_training_windows=len(train_signals),
        nperseg=nperseg,
        sampling_rate_hz=sampling_rate_hz,
        max_freq_hz=upper_limit,
    )


def get_envelope_feature_columns(*, include_dominant_order: bool = False) -> list[str]:
    """Return canonical ordered list of Hilbert envelope feature names."""
    cols = [
        "env_rms",
        "env_kurtosis",
        "env_skewness",
        "env_crest_factor",
        "env_spectral_entropy",
        "env_dominant_freq_hz",
        "env_peak_to_median_snr",
        "env_low_band_energy",
        "env_low_band_ratio",
    ]
    if include_dominant_order:
        cols.append("env_dominant_order")
    return cols


def extract_envelope_features(
    signal: np.ndarray,
    sampling_rate_hz: int,
    cfg: EnvelopeConfig | None = None,
    *,
    rpm: float | None = None,
    kurtosis_fisher: bool = True,
    kurtosis_bias: bool = True,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Extract Hilbert envelope features and return (features, env_freqs, env_amp, env_power)."""
    ecfg = cfg or EnvelopeConfig()
    env = compute_analytic_envelope(
        signal,
        sampling_rate_hz,
        band_low_hz=ecfg.band_low_hz,
        band_high_hz=ecfg.band_high_hz,
        filter_order=ecfg.filter_order,
        remove_dc=True,
        squared=ecfg.use_squared_envelope,
    )
    freqs, amp, power = compute_single_sided_spectrum(
        env,
        sampling_rate_hz,
        fft_window=ecfg.fft_window,
        remove_mean=True,
    )

    # Dynamic (AC) bins only
    freqs_ac = freqs[1:]
    amp_ac = amp[1:]
    power_ac = power[1:]

    max_amp = float(np.max(amp_ac)) if amp_ac.size else 0.0
    if max_amp == 0.0 or float(np.max(np.abs(env))) == 0.0:
        feats: dict[str, float] = {
            "env_rms": 0.0,
            "env_kurtosis": 0.0 if kurtosis_fisher else 3.0,
            "env_skewness": 0.0,
            "env_crest_factor": 0.0,
            "env_spectral_entropy": 0.0,
            "env_dominant_freq_hz": 0.0,
            "env_peak_to_median_snr": 0.0,
            "env_low_band_energy": 0.0,
            "env_low_band_ratio": 0.0,
        }
        if rpm is not None:
            feats["env_dominant_order"] = 0.0
        return feats, freqs, amp, power

    td = extract_time_domain_features(
        env, kurtosis_fisher=kurtosis_fisher, kurtosis_bias=kurtosis_bias
    )
    env_rms = compute_rms(env)
    env_kurt = compute_kurtosis(env, fisher=kurtosis_fisher, bias=kurtosis_bias)

    amp_scaled = amp_ac / max_amp
    power_scaled = amp_scaled * amp_scaled
    total_power_scaled = float(np.sum(power_scaled))
    p_norm = power_scaled / total_power_scaled
    nz = p_norm[p_norm > 0.0]
    entropy = (
        float(np.clip(-np.sum(nz * np.log(nz)) / np.log(float(p_norm.size)), 0.0, 1.0))
        if p_norm.size > 1
        else 0.0
    )

    # Restrict dominant envelope frequency search to physical demodulation band (<= band BW / 2)
    # and strictly above 0 Hz to avoid sub-bin drift.
    band_bw = float(ecfg.band_high_hz - ecfg.band_low_hz)
    search_hi = min(float(sampling_rate_hz) / 2.0, max(ecfg.low_band_hz[1] * 2.5, band_bw / 2.0))
    search_mask = (freqs_ac >= max(1.0, ecfg.low_band_hz[0] / 2.0)) & (freqs_ac <= search_hi)
    if np.any(search_mask):
        sub_freqs = freqs_ac[search_mask]
        sub_amp = amp_ac[search_mask]
        dom_idx = int(np.argmax(sub_amp))
        dom_freq = float(sub_freqs[dom_idx])
        med_amp = float(np.median(sub_amp))
        snr = float(sub_amp[dom_idx] / med_amp) if med_amp > 0.0 else float(sub_amp[dom_idx] / (max_amp * 1e-6))
        if not np.isfinite(snr):
            snr = 0.0
    else:
        dom_freq = float(freqs_ac[int(np.argmax(amp_ac))])
        snr = 0.0

    lo_b, hi_b = ecfg.low_band_hz
    low_mask = (freqs_ac >= lo_b) & (freqs_ac <= hi_b)
    with np.errstate(over="ignore"):
        low_energy = float(np.sum(power_ac[low_mask]))
    if not np.isfinite(low_energy):
        low_energy = float(np.finfo(np.float64).max)
    low_ratio = float(np.sum(power_scaled[low_mask]) / total_power_scaled)

    feats = {
        "env_rms": float(env_rms),
        "env_kurtosis": float(env_kurt),
        "env_skewness": float(td["skewness"]),
        "env_crest_factor": float(td["crest_factor"]),
        "env_spectral_entropy": float(entropy),
        "env_dominant_freq_hz": float(dom_freq),
        "env_peak_to_median_snr": float(min(snr, 1e6)),
        "env_low_band_energy": float(low_energy),
        "env_low_band_ratio": float(low_ratio),
    }
    if rpm is not None:
        if isinstance(rpm, bool) or not np.isfinite(float(rpm)) or float(rpm) <= 0.0:
            raise FeatureExtractionError(f"rpm must be finite and > 0, got {rpm!r}.")
        feats["env_dominant_order"] = float(dom_freq / (float(rpm) / 60.0))

    return feats, freqs, amp, power
