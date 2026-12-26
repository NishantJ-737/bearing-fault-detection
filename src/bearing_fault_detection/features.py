"""Time-domain and FFT frequency-domain feature extraction with strict schema definitions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from bearing_fault_detection.preprocessing import SignalWindow

EPS = 1e-12

# Provenance / target / metadata columns that MUST NEVER be used as ML features.
METADATA_COLUMNS: tuple[str, ...] = (
    "recording_id",
    "filename",
    "source_hash",
    "window_index",
    "start_sample",
    "end_sample",
    "sampling_rate_hz",
    "fault_type",
    "condition",
    "fault_diameter_in",
    "motor_load_hp",
    "outer_race_pos",
    "bearing_make",
    "resampled_from_hz",
)

TIME_FEATURE_DEFINITIONS: dict[str, dict[str, str]] = {
    "mean": {"unit": "g", "formula": "sum(x_i) / N"},
    "std": {"unit": "g", "formula": "sqrt(sum((x_i - mean)^2) / N) [ddof=0]"},
    "var": {"unit": "g^2", "formula": "std^2"},
    "rms": {"unit": "g", "formula": "sqrt(sum(x_i^2) / N)"},
    "peak": {"unit": "g", "formula": "max(|x_i|)"},
    "peak_to_peak": {"unit": "g", "formula": "max(x) - min(x)"},
    "skewness": {"unit": "dimensionless", "formula": "E[((x-mu)/sigma)^3] [bias=True]"},
    "kurtosis": {
        "unit": "dimensionless",
        "formula": "Excess (Fisher) kurtosis: E[((x-mu)/sigma)^4] - 3 [fisher=True, bias=True]",
    },
    "crest_factor": {"unit": "dimensionless", "formula": "peak / rms (0.0 when rms == 0)"},
    "signal_energy": {"unit": "g^2*samples", "formula": "sum(x_i^2)"},
}


class FeatureExtractionError(ValueError):
    """Raised when feature extraction fails validation."""


@dataclass(frozen=True)
class FeatureConfig:
    """Explicit feature-extraction contract stored alongside trained models."""

    fft_window: str = "hann"
    kurtosis_fisher: bool = True
    kurtosis_bias: bool = True
    include_mean: bool = False
    frequency_bands_hz: tuple[tuple[float, float], ...] = (
        (0.0, 500.0),
        (500.0, 1500.0),
        (1500.0, 3000.0),
        (3000.0, 6000.0),
    )


def _band_name(prefix: str, low: float, high: float) -> str:
    return f"{prefix}_{int(round(low))}_{int(round(high))}_hz"


def get_feature_columns(cfg: FeatureConfig | None = None) -> list[str]:
    """Return canonical ordered list of numeric ML feature names.

    By default, 'mean' is excluded because preprocessing removes per-window DC offset;
    including a ~1e-17 rounding-residual column causes StandardScaler to amplify
    floating-point noise into a full-variance feature for SVM.
    """
    fcfg = cfg or FeatureConfig()
    cols = [
        k for k in TIME_FEATURE_DEFINITIONS.keys() if (fcfg.include_mean or k != "mean")
    ]
    cols.extend(
        [
            "fft_dominant_freq_hz",
            "fft_dominant_amp",
            "fft_spectral_centroid_hz",
            "fft_spectral_bandwidth_hz",
            "fft_spectral_entropy",
        ]
    )
    for low, high in fcfg.frequency_bands_hz:
        cols.append(_band_name("fft_band_energy", low, high))
    for low, high in fcfg.frequency_bands_hz:
        cols.append(_band_name("fft_band_ratio", low, high))
    return cols


def get_fft_window_weights(length: int, window_name: str) -> np.ndarray:
    """Return 1-D taper window weights for FFT spectral-leakage suppression."""
    if length < 2:
        raise FeatureExtractionError(f"FFT window length must be >= 2, got {length}.")
    name = window_name.lower()
    if name == "hann":
        return np.hanning(length)
    if name == "hamming":
        return np.hamming(length)
    if name == "blackman":
        return np.blackman(length)
    if name == "rect":
        return np.ones(length, dtype=np.float64)
    raise FeatureExtractionError(f"Unsupported FFT window {window_name!r}.")


def compute_rms(signal: np.ndarray) -> float:
    """Compute Root Mean Square sqrt(mean(x^2)) safely without overflow on huge scales."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("RMS requires a non-empty finite 1-D signal.")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return 0.0
    norm = arr / scale
    return float(scale * np.sqrt(np.mean(norm * norm)))


def compute_kurtosis(signal: np.ndarray, *, fisher: bool = True, bias: bool = True) -> float:
    """Compute kurtosis with explicit convention; returns 0.0 (or 3.0) for constant signals."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Kurtosis requires >= 2 finite samples.")
    centered = arr - float(np.mean(arr))
    scale = float(np.max(np.abs(centered)))
    if scale == 0.0:
        return 0.0 if fisher else 3.0
    norm = centered / scale
    peak_raw = float(np.max(np.abs(arr)))
    std_norm = float(np.std(norm, ddof=0))
    if std_norm * scale <= EPS * max(1.0, peak_raw):
        return 0.0 if fisher else 3.0
    val = float(scipy_kurtosis(norm, fisher=fisher, bias=bias))
    return 0.0 if not np.isfinite(val) else val


def compute_single_sided_spectrum(
    signal: np.ndarray,
    sampling_rate_hz: int,
    *,
    fft_window: str = "hann",
    remove_mean: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (freqs_hz, amplitude_spectrum, power_spectrum) using coherent-gain scaling."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise FeatureExtractionError("Spectrum requires a 1-D signal of length >= 2.")
    if sampling_rate_hz <= 0:
        raise FeatureExtractionError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")
    if not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Spectrum input contains NaN or Inf.")

    if remove_mean and float(np.ptp(arr)) == 0.0:
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sampling_rate_hz))
        zeros = np.zeros_like(freqs)
        return freqs, zeros, zeros

    x = arr - float(np.mean(arr)) if remove_mean else arr.copy()
    weights = get_fft_window_weights(x.size, fft_window)
    weight_sum = float(np.sum(weights))
    # Prevent overflow on extreme amplitudes by scaling before FFT
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sampling_rate_hz))
        zeros = np.zeros_like(freqs)
        return freqs, zeros, zeros

    x_norm = x / scale
    spectrum = np.fft.rfft(x_norm * weights)
    amp = (np.abs(spectrum) / weight_sum) * scale
    if amp.size > 2:
        if x.size % 2 == 0:
            amp[1:-1] *= 2.0
        else:
            amp[1:] *= 2.0
    elif amp.size == 2 and x.size % 2 == 1:
        amp[1] *= 2.0
    freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sampling_rate_hz))
    with np.errstate(over="ignore"):
        power = amp * amp
        power = np.where(np.isfinite(power), power, float(np.finfo(np.float64).max))
    return freqs, amp, power


def extract_time_domain_features(
    signal: np.ndarray,
    *,
    kurtosis_fisher: bool = True,
    kurtosis_bias: bool = True,
) -> dict[str, float]:
    """Compute documented time-domain statistical features on one 1-D window."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise FeatureExtractionError("Time-domain features require a 1-D array with >= 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Signal contains NaN or Inf values.")

    mean_val = float(np.mean(arr))
    peak_val = float(np.max(np.abs(arr)))
    ptp_val = float(np.max(arr) - np.min(arr))
    rms_val = compute_rms(arr)

    # Scale centered values before std/var/skew/kurtosis to prevent overflow on huge floats.
    centered = arr - mean_val
    c_scale = float(np.max(np.abs(centered)))
    if c_scale == 0.0:
        std_val = 0.0
        var_val = 0.0
        skew_val = 0.0
        kurt_val = 0.0 if kurtosis_fisher else 3.0
    else:
        c_norm = centered / c_scale
        std_norm = float(np.std(c_norm, ddof=0))
        std_val = float(std_norm * c_scale)
        with np.errstate(over="ignore"):
            raw_var = std_val * std_val
        var_val = float(raw_var) if np.isfinite(raw_var) else float(np.finfo(np.float64).max)
        if std_val <= EPS * max(1.0, peak_val):
            skew_val = 0.0
            kurt_val = 0.0 if kurtosis_fisher else 3.0
        else:
            raw_skew = float(scipy_skew(c_norm, bias=True))
            skew_val = raw_skew if np.isfinite(raw_skew) else 0.0
            raw_kurt = float(scipy_kurtosis(c_norm, fisher=kurtosis_fisher, bias=kurtosis_bias))
            kurt_val = raw_kurt if np.isfinite(raw_kurt) else 0.0

    # Safe energy computation without float64 overflow warning
    if peak_val == 0.0:
        energy_val = 0.0
    else:
        a_norm = arr / peak_val
        norm_sum_sq = float(np.sum(a_norm * a_norm))
        with np.errstate(over="ignore"):
            raw_energy = norm_sum_sq * peak_val * peak_val
        energy_val = (
            float(raw_energy) if np.isfinite(raw_energy) else float(np.finfo(np.float64).max)
        )

    crest_val = float(peak_val / rms_val) if rms_val > 0.0 else 0.0

    return {
        "mean": mean_val,
        "std": std_val,
        "var": var_val,
        "rms": rms_val,
        "peak": peak_val,
        "peak_to_peak": ptp_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "crest_factor": crest_val,
        "signal_energy": energy_val,
    }


def extract_frequency_domain_features(
    signal: np.ndarray,
    sampling_rate_hz: int,
    cfg: FeatureConfig | None = None,
) -> dict[str, float]:
    """Compute FFT-derived numerical features respecting sampling rate and windowing."""
    fcfg = cfg or FeatureConfig()
    freqs, amp, power = compute_single_sided_spectrum(
        signal,
        sampling_rate_hz,
        fft_window=fcfg.fft_window,
        remove_mean=True,
    )

    # Exclude DC bin (index 0) for vibration dynamics
    freqs_ac = freqs[1:]
    amp_ac = amp[1:]
    power_ac = power[1:]

    # Use normalized power weights to avoid overflow/underflow for very small or huge signals
    max_amp = float(np.max(amp_ac)) if amp_ac.size else 0.0
    if max_amp == 0.0:
        features: dict[str, float] = {
            "fft_dominant_freq_hz": 0.0,
            "fft_dominant_amp": 0.0,
            "fft_spectral_centroid_hz": 0.0,
            "fft_spectral_bandwidth_hz": 0.0,
            "fft_spectral_entropy": 0.0,
        }
        for low, high in fcfg.frequency_bands_hz:
            features[_band_name("fft_band_energy", low, high)] = 0.0
        for low, high in fcfg.frequency_bands_hz:
            features[_band_name("fft_band_ratio", low, high)] = 0.0
        return features

    amp_scaled = amp_ac / max_amp
    power_scaled = amp_scaled * amp_scaled
    total_power_scaled = float(np.sum(power_scaled))
    with np.errstate(over="ignore"):
        total_power_true = float(np.sum(power_ac))
    if not np.isfinite(total_power_true):
        total_power_true = float(np.finfo(np.float64).max)

    dom_idx = int(np.argmax(amp_ac))
    dom_freq = float(freqs_ac[dom_idx])
    dom_amp = float(amp_ac[dom_idx])

    p_norm = power_scaled / total_power_scaled
    centroid = float(np.sum(freqs_ac * p_norm))
    bandwidth = float(np.sqrt(max(0.0, np.sum(((freqs_ac - centroid) ** 2) * p_norm))))

    nonzero = p_norm[p_norm > 0.0]
    if p_norm.size <= 1:
        entropy = 0.0
    else:
        entropy = float(-np.sum(nonzero * np.log(nonzero)) / np.log(float(p_norm.size)))
        entropy = float(np.clip(entropy, 0.0, 1.0))

    features = {
        "fft_dominant_freq_hz": dom_freq,
        "fft_dominant_amp": dom_amp,
        "fft_spectral_centroid_hz": centroid,
        "fft_spectral_bandwidth_hz": bandwidth,
        "fft_spectral_entropy": entropy,
    }

    nyquist = sampling_rate_hz / 2.0
    sorted_bands = sorted(fcfg.frequency_bands_hz, key=lambda b: (b[0], b[1]))
    for idx in range(1, len(sorted_bands)):
        if sorted_bands[idx][0] < sorted_bands[idx - 1][1]:
            raise FeatureExtractionError(
                f"Overlapping frequency bands detected: {sorted_bands[idx - 1]} and {sorted_bands[idx]}."
            )
    max_band_edge = max(hi for _, hi in sorted_bands)
    total_band_power_scaled = 0.0
    band_powers_scaled: dict[tuple[float, float], float] = {}
    band_powers_true: dict[tuple[float, float], float] = {}
    for low, high in fcfg.frequency_bands_hz:
        if low < 0 or high <= low:
            raise FeatureExtractionError(f"Invalid frequency band ({low}, {high}).")
        if high > nyquist + 1e-9:
            raise FeatureExtractionError(
                f"Frequency band ({low}, {high}) exceeds Nyquist {nyquist} Hz."
            )
        # Upper edge inclusive on the highest configured band edge so boundary bins count once
        if abs(high - nyquist) <= 1e-9 or abs(high - max_band_edge) <= 1e-9:
            mask = (freqs_ac >= low) & (freqs_ac <= high)
        else:
            mask = (freqs_ac >= low) & (freqs_ac < high)
        with np.errstate(over="ignore"):
            band_power_true = float(np.sum(power_ac[mask]))
        if not np.isfinite(band_power_true):
            band_power_true = float(np.finfo(np.float64).max)
        p_band_s = float(np.sum(power_scaled[mask]))
        band_powers_true[(low, high)] = band_power_true
        band_powers_scaled[(low, high)] = p_band_s
        total_band_power_scaled += p_band_s

    denom = total_band_power_scaled if (max_band_edge < nyquist - 1e-9 and total_band_power_scaled > 0.0) else total_power_scaled
    for low, high in fcfg.frequency_bands_hz:
        features[_band_name("fft_band_energy", low, high)] = band_powers_true[(low, high)]
        features[_band_name("fft_band_ratio", low, high)] = float(band_powers_scaled[(low, high)] / denom)

    return features


def extract_window_features(
    window: SignalWindow,
    cfg: FeatureConfig | None = None,
) -> dict[str, object]:
    """Extract ordered feature dictionary + provenance metadata for one window."""
    fcfg = cfg or FeatureConfig()
    time_feats = extract_time_domain_features(
        window.signal,
        kurtosis_fisher=fcfg.kurtosis_fisher,
        kurtosis_bias=fcfg.kurtosis_bias,
    )
    freq_feats = extract_frequency_domain_features(
        window.signal,
        window.sampling_rate_hz,
        cfg=fcfg,
    )

    expected_cols = get_feature_columns(fcfg)
    merged_feats = {**time_feats, **freq_feats}
    ordered_feats = {col: float(merged_feats[col]) for col in expected_cols}

    meta: dict[str, object] = {
        "recording_id": window.recording_id,
        "filename": window.filename,
        "source_hash": window.source_hash,
        "window_index": window.window_index,
        "start_sample": window.start_sample,
        "end_sample": window.end_sample,
        "sampling_rate_hz": window.sampling_rate_hz,
        "fault_type": window.fault_type,
        "condition": window.condition,
        "fault_diameter_in": window.fault_diameter_in,
        "motor_load_hp": window.motor_load_hp,
        "outer_race_pos": window.outer_race_pos,
        "bearing_make": window.bearing_make,
        "resampled_from_hz": window.resampled_from_hz,
    }
    return {**meta, **ordered_feats}


def extract_features_table(
    windows: Sequence[SignalWindow],
    cfg: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build a DataFrame containing provenance metadata followed by ordered ML features."""
    if not windows:
        raise FeatureExtractionError("Cannot extract features from an empty window list.")
    fcfg = cfg or FeatureConfig()
    rows = [extract_window_features(w, cfg=fcfg) for w in windows]
    ordered_cols = list(METADATA_COLUMNS) + get_feature_columns(fcfg)
    return pd.DataFrame(rows, columns=ordered_cols)
