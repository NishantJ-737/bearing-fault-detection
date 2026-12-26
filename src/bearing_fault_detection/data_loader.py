"""MATLAB .mat and compatible vibration signal loader with strict validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from bearing_fault_detection.cwru_catalog import CatalogEntry

VALID_SENSORS = {"DE", "FE", "BA"}


class DataLoadError(ValueError):
    """Raised when a vibration recording file cannot be safely loaded."""


@dataclass(frozen=True)
class RawRecording:
    """In-memory representation of one validated single-channel vibration recording."""

    recording_id: str
    filename: str
    filepath: str
    sensor_channel: str
    signal: np.ndarray
    sampling_rate_hz: int
    rpm: float | None
    rpm_source: str
    signal_sha256: str
    mat_variable: str
    condition: str = "Unknown"
    fault_type: str = "Unknown"
    fault_diameter_in: float | None = None
    fault_depth_in: float | None = None
    motor_load_hp: int | None = None
    outer_race_pos: str | None = None
    bearing_make: str = "Unknown"
    primary_subset: bool = True
    available_keys: tuple[str, ...] = ()


def compute_signal_sha256(signal: np.ndarray) -> str:
    """Hash contiguous float64 signal values to detect duplicate recordings."""
    arr = np.ascontiguousarray(signal, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _flatten_1d_numeric(value: Any, label: str) -> np.ndarray:
    """Validate and convert an array-like object into a 1-D float64 NumPy array."""
    arr = np.asarray(value)
    if arr.size == 0:
        raise DataLoadError(f"Signal '{label}' is empty.")
    if arr.dtype.kind not in {"i", "u", "f"}:
        raise DataLoadError(f"Signal '{label}' must be numeric, got dtype {arr.dtype}.")
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim != 1:
        raise DataLoadError(
            f"Signal '{label}' must be 1-D (or Nx1 / 1xN), got shape {arr.shape}."
        )
    return arr.astype(np.float64, copy=True)


def _extract_rpm(mat_dict: dict[str, Any], sensor_key: str) -> float | None:
    """Extract optional RPM scalar from a CWRU .mat dict."""
    prefix = sensor_key.split("_")[0]
    exact_rpm_key = f"{prefix}RPM"
    candidates = [exact_rpm_key] if exact_rpm_key in mat_dict else [
        k for k in mat_dict.keys() if not k.startswith("__") and k.upper().endswith("RPM")
    ]
    if not candidates:
        return None
    val = np.asarray(mat_dict[candidates[0]])
    if val.size != 1 or val.dtype.kind not in {"i", "u", "f"}:
        return None
    rpm_val = float(val.reshape(-1)[0])
    if not np.isfinite(rpm_val) or rpm_val <= 0:
        return None
    return rpm_val


def resolve_cwru_signal_key(
    keys: list[str],
    sensor_channel: str = "DE",
    file_stem: str | None = None,
) -> str:
    """Locate the unique vibration time-series variable key for the requested sensor.

    Some official CWRU files (notably 99.mat) retain a stale variable from an earlier
    recording in the same MATLAB workspace (e.g., both X098_DE_time and X099_DE_time).
    When multiple candidates match '*_{sensor}_time' and file_stem is numeric, prefer
    the exact CWRU-formatted key 'X{int(file_stem):03d}_{sensor}_time'.
    """
    if sensor_channel not in VALID_SENSORS:
        raise DataLoadError(
            f"Unsupported sensor channel {sensor_channel!r}; expected one of {sorted(VALID_SENSORS)}."
        )
    data_keys = [k for k in keys if not k.startswith("__")]
    suffix = f"_{sensor_channel}_time"
    matches = sorted(k for k in data_keys if k.endswith(suffix))
    if not matches:
        raise DataLoadError(
            f"No '*{suffix}' variable found in .mat file. Available variables: {sorted(data_keys)}"
        )
    if len(matches) > 1:
        if file_stem is not None and file_stem.isdigit():
            expected_key = f"X{int(file_stem):03d}_{sensor_channel}_time"
            if expected_key in matches:
                return expected_key
        raise DataLoadError(
            f"Ambiguous sensor keys matching '*{suffix}': {matches}."
        )
    return matches[0]


def load_cwru_mat(
    filepath: str | Path,
    *,
    sensor_channel: str = "DE",
    sampling_rate_hz: int | None = None,
    catalog_entry: CatalogEntry | None = None,
) -> RawRecording:
    """Load one CWRU MATLAB .mat recording into a RawRecording instance."""
    path = Path(filepath)
    if not path.exists():
        raise DataLoadError(f"Recording file does not exist: {path}")
    if path.suffix.lower() != ".mat":
        raise DataLoadError(f"Expected a .mat file, got: {path.name}")
    if path.stat().st_size == 0:
        raise DataLoadError(f"Recording file is empty: {path}")

    try:
        mat = loadmat(str(path))
    except Exception as exc:
        raise DataLoadError(f"Failed to read MATLAB file '{path}': {exc}") from exc

    data_keys = tuple(sorted(k for k in mat.keys() if not k.startswith("__")))
    signal_key = resolve_cwru_signal_key(
        list(data_keys),
        sensor_channel=sensor_channel,
        file_stem=path.stem,
    )
    signal = _flatten_1d_numeric(mat[signal_key], signal_key)

    fs = sampling_rate_hz
    if fs is None:
        if catalog_entry is not None:
            fs = catalog_entry.documented_sampling_rate_hz
        else:
            raise DataLoadError(
                f"sampling_rate_hz must be provided when no catalog entry exists for {path.name}."
            )
    if fs <= 0:
        raise DataLoadError(f"sampling_rate_hz must be positive, got {fs}.")

    mat_rpm = _extract_rpm(mat, signal_key)
    if mat_rpm is not None:
        rpm: float | None = mat_rpm
        rpm_source = "mat_file"
    elif catalog_entry is not None:
        rpm = float(catalog_entry.approx_rpm)
        rpm_source = "catalog_approx"
    else:
        rpm = None
        rpm_source = "missing"

    return RawRecording(
        recording_id=catalog_entry.recording_id if catalog_entry else path.stem,
        filename=path.name,
        filepath=str(path),
        sensor_channel=sensor_channel,
        signal=signal,
        sampling_rate_hz=int(fs),
        rpm=rpm,
        rpm_source=rpm_source,
        signal_sha256=compute_signal_sha256(signal),
        mat_variable=signal_key,
        condition=catalog_entry.condition if catalog_entry else "Unknown",
        fault_type=catalog_entry.fault_type if catalog_entry else "Unknown",
        fault_diameter_in=catalog_entry.fault_diameter_in if catalog_entry else None,
        fault_depth_in=catalog_entry.fault_depth_in if catalog_entry else None,
        motor_load_hp=catalog_entry.motor_load_hp if catalog_entry else None,
        outer_race_pos=catalog_entry.outer_race_pos if catalog_entry else None,
        bearing_make=catalog_entry.bearing_make if catalog_entry else "Unknown",
        primary_subset=catalog_entry.primary_subset if catalog_entry else True,
        available_keys=data_keys,
    )


def load_generic_signal_file(
    filepath: str | Path,
    *,
    sampling_rate_hz: int,
    sensor_channel: str = "DE",
    csv_column: str | None = None,
) -> RawRecording:
    """Load a compatible vibration recording from .mat, .csv, or .npy for inference."""
    path = Path(filepath)
    if not path.exists():
        raise DataLoadError(f"Input file does not exist: {path}")
    if sampling_rate_hz <= 0:
        raise DataLoadError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")

    suffix = path.suffix.lower()
    if suffix == ".mat":
        return load_cwru_mat(path, sensor_channel=sensor_channel, sampling_rate_hz=sampling_rate_hz)

    if suffix == ".npy":
        try:
            raw = np.load(str(path), allow_pickle=False)
        except Exception as exc:
            raise DataLoadError(f"Failed to read NumPy file '{path}': {exc}") from exc
        signal = _flatten_1d_numeric(raw, path.name)
        return RawRecording(
            recording_id=path.stem,
            filename=path.name,
            filepath=str(path),
            sensor_channel=sensor_channel,
            signal=signal,
            sampling_rate_hz=int(sampling_rate_hz),
            rpm=None,
            rpm_source="missing",
            signal_sha256=compute_signal_sha256(signal),
            mat_variable="npy_array",
        )

    if suffix == ".csv":
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise DataLoadError(f"Failed to read CSV file '{path}': {exc}") from exc
        if df.empty:
            raise DataLoadError(f"CSV file '{path}' contains no rows.")
        if csv_column is not None:
            if csv_column not in df.columns:
                raise DataLoadError(
                    f"Column {csv_column!r} not found in CSV. Available: {list(df.columns)}"
                )
            series = df[csv_column]
        elif df.shape[1] == 1:
            series = df.iloc[:, 0]
        elif "signal" in df.columns:
            series = df["signal"]
        elif "amplitude" in df.columns:
            series = df["amplitude"]
        else:
            raise DataLoadError(
                f"CSV file '{path}' has multiple columns {list(df.columns)}; "
                "specify --csv-column or provide a single column / 'signal' column."
            )
        orig_na = int(series.isna().sum())
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().all():
            raise DataLoadError(f"CSV column '{series.name}' contains no numeric values.")
        coerced_bad = int(numeric.isna().sum()) - orig_na
        if coerced_bad > 0:
            raise DataLoadError(
                f"CSV column '{series.name}' contains {coerced_bad} non-numeric string value(s)."
            )
        signal = _flatten_1d_numeric(numeric.to_numpy(dtype=np.float64), str(series.name))
        return RawRecording(
            recording_id=path.stem,
            filename=path.name,
            filepath=str(path),
            sensor_channel=sensor_channel,
            signal=signal,
            sampling_rate_hz=int(sampling_rate_hz),
            rpm=None,
            rpm_source="missing",
            signal_sha256=compute_signal_sha256(signal),
            mat_variable=f"csv:{series.name}",
        )

    raise DataLoadError(
        f"Unsupported input format '{suffix}'. Supported formats: .mat, .csv, .npy."
    )
