"""Robust statistical and dimensionless shape/impulsiveness vibration features."""

from __future__ import annotations

import numpy as np

from bearing_fault_detection.features import FeatureExtractionError

ROBUST_SCALE_INVARIANT_COLUMNS: tuple[str, ...] = (
    "mad_to_iqr_ratio",
    "robust_crest_factor",
    "impulse_factor",
    "shape_factor",
    "clearance_factor",
    "zero_crossing_rate",
)

ROBUST_ALL_COLUMNS: tuple[str, ...] = (
    "mad",
    "iqr",
    *ROBUST_SCALE_INVARIANT_COLUMNS,
)


def extract_robust_time_features(signal: np.ndarray) -> dict[str, float]:
    """Compute overflow-safe robust spread and dimensionless impulse/shape factors.

    Definitions (on DC-removed or raw 1-D window x of length N >= 2):
      - mad = median(|x - median(x)|)
      - iqr = Q75(x) - Q25(x)
      - mad_to_iqr_ratio = mad / iqr (0.0 when iqr == 0; ~0.500 for Gaussian)
      - robust_crest_factor = Q99(|x - median(x)|) / (1.4826 * mad)
      - impulse_factor = max(|x|) / mean(|x|) (pi/2 ~ 1.571 for pure sine)
      - shape_factor = RMS(x) / mean(|x|) (pi/(2*sqrt(2)) ~ 1.111 for pure sine)
      - clearance_factor = max(|x|) / (mean(sqrt(|x|)))^2
      - zero_crossing_rate = fraction of sign changes between consecutive samples
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise FeatureExtractionError("Robust features require a 1-D array with >= 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise FeatureExtractionError("Signal contains NaN or Inf values.")

    peak_abs = float(np.max(np.abs(arr)))
    if peak_abs == 0.0:
        return {c: 0.0 for c in ROBUST_ALL_COLUMNS}

    # Normalize by peak_abs to prevent overflow/underflow on extreme float64 magnitudes
    x_norm = arr / peak_abs
    med_norm = float(np.median(x_norm))
    abs_dev_norm = np.abs(x_norm - med_norm)
    mad_norm = float(np.median(abs_dev_norm))
    q25, q75 = np.percentile(x_norm, [25.0, 75.0])
    iqr_norm = float(q75 - q25)

    mad_val = float(mad_norm * peak_abs)
    iqr_val = float(iqr_norm * peak_abs)
    mad_iqr_ratio = float(mad_norm / iqr_norm) if iqr_norm > 0.0 else 0.0

    q99_dev = float(np.percentile(abs_dev_norm, 99.0))
    robust_cf = float(q99_dev / (1.4826 * mad_norm)) if mad_norm > 0.0 else 0.0

    abs_norm = np.abs(x_norm)
    mean_abs_norm = float(np.mean(abs_norm))
    rms_norm = float(np.sqrt(np.mean(x_norm * x_norm)))
    mean_sqrt_abs_norm = float(np.mean(np.sqrt(abs_norm)))

    impulse_factor = float(1.0 / mean_abs_norm) if mean_abs_norm > 0.0 else 0.0
    shape_factor = float(rms_norm / mean_abs_norm) if mean_abs_norm > 0.0 else 0.0
    clearance_factor = (
        float(1.0 / (mean_sqrt_abs_norm * mean_sqrt_abs_norm))
        if mean_sqrt_abs_norm > 0.0
        else 0.0
    )

    # Zero-crossing rate computed around signal mean so DC-shifted waves remain informative
    signs = np.signbit(x_norm - float(np.mean(x_norm)))
    zcr = float(np.mean(signs[1:] != signs[:-1])) if float(np.ptp(x_norm)) > 0.0 else 0.0

    return {
        "mad": mad_val,
        "iqr": iqr_val,
        "mad_to_iqr_ratio": float(np.clip(mad_iqr_ratio, 0.0, 1.0)) if np.isfinite(mad_iqr_ratio) else 0.0,
        "robust_crest_factor": float(min(robust_cf, 1e6)) if np.isfinite(robust_cf) else 0.0,
        "impulse_factor": float(min(impulse_factor, 1e6)) if np.isfinite(impulse_factor) else 0.0,
        "shape_factor": float(min(shape_factor, 1e6)) if np.isfinite(shape_factor) else 0.0,
        "clearance_factor": float(min(clearance_factor, 1e6)) if np.isfinite(clearance_factor) else 0.0,
        "zero_crossing_rate": zcr,
    }
