"""Shared pytest fixtures (synthetic signals strictly for unit/math/pipeline tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.data_loader import RawRecording, compute_signal_sha256
from bearing_fault_detection.features import FeatureConfig, extract_features_table
from bearing_fault_detection.preprocessing import segment_recording


def make_synthetic_mat(
    path: Path,
    signal: np.ndarray,
    *,
    prefix: str = "X999",
    rpm: float | None = 1797.0,
    sensor: str = "DE",
) -> Path:
    """Save a minimal CWRU-like .mat file for deterministic unit testing."""
    payload: dict[str, object] = {f"{prefix}_{sensor}_time": np.asarray(signal, dtype=np.float64).reshape(-1, 1)}
    if rpm is not None:
        payload[f"{prefix}RPM"] = np.array([[rpm]], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(path), payload)
    return path


def make_recording(
    recording_id: str,
    fault_type: str,
    *,
    fault_diameter_in: float | None,
    motor_load_hp: int,
    seed: int = 0,
    n_samples: int = 8192,
    fs: int = 12000,
) -> RawRecording:
    """Generate a reproducible RawRecording for unit/integration tests."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    if fault_type == "Normal":
        sig = 0.05 * np.sin(2.0 * np.pi * 30.0 * t) + 0.02 * rng.standard_normal(n_samples)
    elif fault_type == "InnerRace":
        amp = 0.4 + (fault_diameter_in or 0.007) * 20.0
        sig = amp * np.sin(2.0 * np.pi * 160.0 * t) + 0.05 * rng.standard_normal(n_samples)
        sig[::75] += 2.5 * amp
    elif fault_type == "Ball":
        amp = 0.3 + (fault_diameter_in or 0.007) * 15.0
        sig = amp * np.sin(2.0 * np.pi * 1400.0 * t) + 0.05 * rng.standard_normal(n_samples)
    else:  # OuterRace
        amp = 0.5 + (fault_diameter_in or 0.007) * 25.0
        sig = amp * np.sin(2.0 * np.pi * 2800.0 * t) + 0.05 * rng.standard_normal(n_samples)
        sig[::110] += 3.0 * amp

    return RawRecording(
        recording_id=recording_id,
        filename=f"{recording_id}.mat",
        filepath=f"{recording_id}.mat",
        sensor_channel="DE",
        signal=sig,
        sampling_rate_hz=fs,
        rpm=1797.0 - 22.0 * motor_load_hp,
        rpm_source="mat_file",
        signal_sha256=compute_signal_sha256(sig),
        mat_variable=f"X{recording_id}_DE_time",
        condition="Normal" if fault_type == "Normal" else "Faulty",
        fault_type=fault_type,
        fault_diameter_in=fault_diameter_in,
        fault_depth_in=None if fault_type == "Normal" else 0.011,
        motor_load_hp=motor_load_hp,
        outer_race_pos="@6:00" if fault_type == "OuterRace" else None,
        bearing_make="SKF",
        primary_subset=True,
    )


@pytest.fixture
def synthetic_feature_df() -> pd.DataFrame:
    """Small multi-load, multi-diameter feature table mimicking CWRU SKF structure."""
    all_windows = []
    seed = 1
    for load in (0, 1, 2, 3):
        rec = make_recording(f"Normal_{load}", "Normal", fault_diameter_in=None, motor_load_hp=load, seed=seed)
        seed += 1
        wins, _ = segment_recording(rec, window_length=1024, overlap=0.5, target_sampling_rate_hz=12000)
        all_windows.extend(wins)
    for diam in (0.007, 0.014, 0.021):
        mil = int(round(diam * 1000))
        for ftype, tag in [("InnerRace", "IR"), ("Ball", "B"), ("OuterRace", "OR@6")]:
            for load in (0, 1, 2, 3):
                rec = make_recording(
                    f"{tag}{mil:03d}_{load}",
                    ftype,
                    fault_diameter_in=diam,
                    motor_load_hp=load,
                    seed=seed,
                )
                seed += 1
                wins, _ = segment_recording(rec, window_length=1024, overlap=0.5, target_sampling_rate_hz=12000)
                all_windows.extend(wins)
    return extract_features_table(all_windows, cfg=FeatureConfig())


@pytest.fixture
def default_config() -> ProjectConfig:
    return ProjectConfig()
