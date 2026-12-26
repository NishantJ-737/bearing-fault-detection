"""Stateless signal preprocessing, anti-aliased resampling, and window segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from bearing_fault_detection.config import VALID_NAN_POLICIES
from bearing_fault_detection.data_loader import RawRecording


class PreprocessingError(ValueError):
    """Raised when signal preprocessing or segmentation inputs are invalid."""


@dataclass(frozen=True)
class SignalWindow:
    """Single fixed-length vibration window retaining full recording provenance."""

    recording_id: str
    filename: str
    source_hash: str
    window_index: int
    start_sample: int
    end_sample: int
    sampling_rate_hz: int
    signal: np.ndarray
    fault_type: str
    condition: str
    fault_diameter_in: float | None
    motor_load_hp: int | None
    outer_race_pos: str | None
    bearing_make: str
    resampled_from_hz: int | None = None


def validate_window_params(window_length: int, overlap: float) -> int:
    """Validate window_length and overlap ratio, returning integer hop size."""
    if not isinstance(window_length, (int, np.integer)) or isinstance(window_length, bool):
        raise PreprocessingError(f"window_length must be an integer, got {type(window_length).__name__}.")
    window_length = int(window_length)
    if window_length < 2:
        raise PreprocessingError(f"window_length must be >= 2, got {window_length}.")
    if isinstance(overlap, bool) or not np.isfinite(overlap) or not (0.0 <= float(overlap) < 1.0):
        raise PreprocessingError(f"overlap must satisfy 0.0 <= overlap < 1.0, got {overlap}.")
    hop = int(round(window_length * (1.0 - float(overlap))))
    if hop < 1:
        hop = 1
    if hop > window_length:
        hop = window_length
    return hop


def resample_signal(signal: np.ndarray, source_fs: int, target_fs: int) -> np.ndarray:
    """Resample a 1-D signal using anti-aliased polyphase FIR filtering."""
    if source_fs <= 0 or target_fs <= 0:
        raise PreprocessingError(
            f"Sampling rates must be positive, got source_fs={source_fs}, target_fs={target_fs}."
        )
    if source_fs == target_fs:
        return np.asarray(signal, dtype=np.float64).copy()

    # Check exact rational ratio via gcd first (fast for 48000 -> 12000 = 1/4)
    common = gcd(int(target_fs), int(source_fs))
    up = int(target_fs) // common
    down = int(source_fs) // common
    if max(up, down) > 1000:
        frac = Fraction(int(target_fs), int(source_fs)).limit_denominator(1000)
        up, down = frac.numerator, frac.denominator

    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 2:
        raise PreprocessingError("Cannot resample a signal shorter than 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise PreprocessingError("Cannot resample a signal containing NaN or Inf values.")

    resampled = resample_poly(arr, up=up, down=down)
    return np.asarray(resampled, dtype=np.float64)


def _interpolate_nonfinite(signal: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN/Inf positions; raises if fewer than 2 finite samples exist."""
    arr = np.asarray(signal, dtype=np.float64).copy()
    finite_mask = np.isfinite(arr)
    if finite_mask.all():
        return arr
    finite_idx = np.flatnonzero(finite_mask)
    if finite_idx.size < 2:
        raise PreprocessingError("Cannot interpolate non-finite values with fewer than 2 finite samples.")
    bad_idx = np.flatnonzero(~finite_mask)
    arr[bad_idx] = np.interp(bad_idx, finite_idx, arr[finite_idx])
    return arr


def apply_matched_lowpass(signal: np.ndarray, sampling_rate_hz: int, cutoff_hz: float) -> np.ndarray:
    """Apply an 8th-order zero-phase Butterworth low-pass filter to equalize bandwidth."""
    nyquist = sampling_rate_hz / 2.0
    if not (0.0 < cutoff_hz < nyquist):
        raise PreprocessingError(
            f"lowpass_cutoff_hz must satisfy 0 < cutoff < {nyquist} Hz, got {cutoff_hz}."
        )
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 28:
        raise PreprocessingError(
            f"Signal length ({arr.size}) is too short for 8th-order zero-phase low-pass filtering."
        )
    if not np.all(np.isfinite(arr)):
        raise PreprocessingError("Cannot low-pass filter a signal containing NaN or Inf values.")
    centered = arr - float(np.mean(arr))
    sos = butter(8, cutoff_hz, btype="lowpass", fs=float(sampling_rate_hz), output="sos")
    return np.asarray(sosfiltfilt(sos, centered), dtype=np.float64)


def segment_recording(
    recording: RawRecording,
    *,
    window_length: int = 2048,
    overlap: float = 0.5,
    target_sampling_rate_hz: int | None = None,
    allow_resampling: bool = True,
    nan_policy: str = "reject_window",
    drop_dc_offset: bool = True,
    lowpass_cutoff_hz: float | None = None,
) -> tuple[list[SignalWindow], int]:
    """Preprocess and segment one recording into fixed-length windows.

    Returns (windows, rejected_window_count).
    Note: No statistics are learned across windows or across recordings.
    """
    if nan_policy not in VALID_NAN_POLICIES:
        raise PreprocessingError(
            f"Unsupported nan_policy {nan_policy!r}; expected one of {sorted(VALID_NAN_POLICIES)}."
        )
    hop = validate_window_params(window_length, overlap)

    sig = np.asarray(recording.signal, dtype=np.float64)
    if sig.ndim != 1:
        raise PreprocessingError(f"Expected 1-D signal for {recording.recording_id}, got shape {sig.shape}.")
    if sig.size == 0:
        raise PreprocessingError(f"Signal for {recording.recording_id} is empty.")
    if recording.sampling_rate_hz <= 0:
        raise PreprocessingError(
            f"Invalid sampling rate {recording.sampling_rate_hz} Hz for {recording.recording_id}."
        )

    has_nonfinite = not np.all(np.isfinite(sig))
    if has_nonfinite:
        if nan_policy == "reject_recording":
            raise PreprocessingError(
                f"Recording {recording.recording_id} contains NaN or Inf values (policy=reject_recording)."
            )
        if nan_policy == "linear_interpolate":
            sig = _interpolate_nonfinite(sig)

    effective_fs = recording.sampling_rate_hz
    resampled_from: int | None = None
    if target_sampling_rate_hz is not None and effective_fs != target_sampling_rate_hz:
        if not allow_resampling:
            raise PreprocessingError(
                f"Sampling rate {effective_fs} Hz does not match target {target_sampling_rate_hz} Hz "
                f"for {recording.recording_id} and resampling is disabled."
            )
        if not np.all(np.isfinite(sig)):
            raise PreprocessingError(
                f"Cannot resample {recording.recording_id} while NaN/Inf values remain "
                "(use nan_policy='linear_interpolate' or clean input first)."
            )
        sig = resample_signal(sig, effective_fs, target_sampling_rate_hz)
        resampled_from = effective_fs
        effective_fs = int(target_sampling_rate_hz)

    if lowpass_cutoff_hz is not None:
        if not np.all(np.isfinite(sig)):
            raise PreprocessingError(
                f"Cannot low-pass filter {recording.recording_id} while NaN/Inf values remain."
            )
        sig = apply_matched_lowpass(sig, effective_fs, float(lowpass_cutoff_hz))

    if sig.size < window_length:
        raise PreprocessingError(
            f"Recording {recording.recording_id} length ({sig.size} samples at {effective_fs} Hz) "
            f"is shorter than window_length ({window_length})."
        )

    windows: list[SignalWindow] = []
    rejected = 0
    win_idx = 0
    for start in range(0, sig.size - window_length + 1, hop):
        end = start + window_length
        chunk = sig[start:end].copy()
        if not np.all(np.isfinite(chunk)):
            rejected += 1
            continue
        if drop_dc_offset:
            # Stateless per-window mean subtraction removes sensor DC bias before RMS/FFT.
            chunk = chunk - float(np.mean(chunk))
        windows.append(
            SignalWindow(
                recording_id=recording.recording_id,
                filename=recording.filename,
                source_hash=recording.signal_sha256,
                window_index=win_idx,
                start_sample=start,
                end_sample=end,
                sampling_rate_hz=effective_fs,
                signal=chunk,
                fault_type=recording.fault_type,
                condition=recording.condition,
                fault_diameter_in=recording.fault_diameter_in,
                motor_load_hp=recording.motor_load_hp,
                outer_race_pos=recording.outer_race_pos,
                bearing_make=recording.bearing_make,
                resampled_from_hz=resampled_from,
            )
        )
        win_idx += 1

    if not windows:
        raise PreprocessingError(
            f"All windows from {recording.recording_id} were rejected (rejected={rejected})."
        )
    return windows, rejected
