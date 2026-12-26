"""Unified Phase 6 feature extraction guaranteeing train/inference schema parity."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bearing_fault_detection.envelope import (
    EnvelopeConfig,
    extract_envelope_features,
    get_envelope_feature_columns,
)
from bearing_fault_detection.features import (
    METADATA_COLUMNS,
    FeatureConfig,
    FeatureExtractionError,
    compute_single_sided_spectrum,
    extract_frequency_domain_features,
    extract_time_domain_features,
    get_feature_columns,
)
from bearing_fault_detection.physics_features import (
    DEFAULT_ORDER_BANDS,
    BearingGeometry,
    extract_order_normalized_features,
    extract_physics_frequency_features,
    get_order_feature_columns,
    get_physics_feature_columns,
)
from bearing_fault_detection.preprocessing import SignalWindow
from bearing_fault_detection.robust_features import (
    ROBUST_ALL_COLUMNS,
    ROBUST_SCALE_INVARIANT_COLUMNS,
    extract_robust_time_features,
)

FEATURE_SET_NAMES: tuple[str, ...] = (
    "A_baseline_22",
    "B_baseline_plus_envelope",
    "C_baseline_plus_physics_freq",
    "D_baseline_plus_order_norm",
    "E_scale_invariant_robust",
    "F_combined_physics_robust",
)


def feature_set_requirements(feature_set: str) -> dict[str, bool]:
    """Return explicit runtime input requirements for a named Phase 6 feature set."""
    if feature_set not in FEATURE_SET_NAMES:
        raise FeatureExtractionError(
            f"Unknown feature_set {feature_set!r}; expected one of {FEATURE_SET_NAMES}."
        )
    return {
        "requires_envelope": feature_set != "A_baseline_22",
        "requires_rpm": feature_set
        in {
            "C_baseline_plus_physics_freq",
            "D_baseline_plus_order_norm",
            "E_scale_invariant_robust",
            "F_combined_physics_robust",
        },
        "requires_bearing_geometry": feature_set
        in {
            "C_baseline_plus_physics_freq",
            "E_scale_invariant_robust",
            "F_combined_physics_robust",
        },
    }


def _dedupe_preserve_order(cols: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def get_phase6_feature_columns(
    feature_set: str,
    base_cfg: FeatureConfig | None = None,
    *,
    order_bands: tuple[tuple[float, float], ...] = DEFAULT_ORDER_BANDS,
) -> list[str]:
    """Return canonical ordered ML feature column list for Phase 6 config A-F."""
    fcfg = base_cfg or FeatureConfig()
    base_cols = get_feature_columns(fcfg)
    env_cols = get_envelope_feature_columns(include_dominant_order=False)
    phys_cols = get_physics_feature_columns()
    order_cols = [*get_order_feature_columns(order_bands=order_bands, prefix="order_env"), "env_dominant_order"]

    if feature_set == "A_baseline_22":
        return base_cols
    if feature_set == "B_baseline_plus_envelope":
        return _dedupe_preserve_order([*base_cols, *env_cols])
    if feature_set == "C_baseline_plus_physics_freq":
        return _dedupe_preserve_order([*base_cols, *phys_cols])
    if feature_set == "D_baseline_plus_order_norm":
        return _dedupe_preserve_order([*base_cols, *order_cols])
    if feature_set == "E_scale_invariant_robust":
        base_scale_inv = [
            c
            for c in base_cols
            if c in {"skewness", "kurtosis", "crest_factor", "fft_dominant_freq_hz", "fft_spectral_centroid_hz", "fft_spectral_bandwidth_hz", "fft_spectral_entropy"}
            or c.startswith("fft_band_ratio_")
        ]
        env_scale_inv = [
            "env_kurtosis",
            "env_skewness",
            "env_crest_factor",
            "env_spectral_entropy",
            "env_peak_to_median_snr",
            "env_low_band_ratio",
        ]
        return _dedupe_preserve_order(
            [
                *base_scale_inv,
                *ROBUST_SCALE_INVARIANT_COLUMNS,
                *env_scale_inv,
                *phys_cols,
                *order_cols,
            ]
        )
    if feature_set == "F_combined_physics_robust":
        return _dedupe_preserve_order(
            [*base_cols, *ROBUST_ALL_COLUMNS, *env_cols, *phys_cols, *order_cols]
        )
    raise FeatureExtractionError(
        f"Unknown feature_set {feature_set!r}; expected one of {FEATURE_SET_NAMES}."
    )


def extract_phase6_window_features(
    window: SignalWindow,
    *,
    feature_set: str,
    base_cfg: FeatureConfig | None = None,
    envelope_cfg: EnvelopeConfig | None = None,
    rpm: float | None = None,
    geometry: BearingGeometry | None = None,
    slip_fraction: float = 0.03,
    min_tol_bins: float = 1.5,
    order_bands: tuple[tuple[float, float], ...] = DEFAULT_ORDER_BANDS,
) -> dict[str, object]:
    """Extract ordered features + provenance metadata for one window under config A-F."""
    reqs = feature_set_requirements(feature_set)
    fcfg = base_cfg or FeatureConfig()
    ecfg = envelope_cfg or EnvelopeConfig()

    if reqs["requires_rpm"] and rpm is None:
        raise FeatureExtractionError(
            f"Feature set '{feature_set}' requires explicit finite rpm > 0."
        )
    if reqs["requires_bearing_geometry"] and geometry is None:
        raise FeatureExtractionError(
            f"Feature set '{feature_set}' requires an explicit verified BearingGeometry."
        )

    merged: dict[str, float] = {}
    merged.update(
        extract_time_domain_features(
            window.signal,
            kurtosis_fisher=fcfg.kurtosis_fisher,
            kurtosis_bias=fcfg.kurtosis_bias,
        )
    )
    merged.update(
        extract_frequency_domain_features(
            window.signal,
            window.sampling_rate_hz,
            cfg=fcfg,
        )
    )

    if feature_set in {"E_scale_invariant_robust", "F_combined_physics_robust"}:
        merged.update(extract_robust_time_features(window.signal))

    if reqs["requires_envelope"]:
        env_feats, env_freqs, env_amp, _ = extract_envelope_features(
            window.signal,
            window.sampling_rate_hz,
            cfg=ecfg,
            rpm=rpm if reqs["requires_rpm"] else None,
            kurtosis_fisher=fcfg.kurtosis_fisher,
            kurtosis_bias=fcfg.kurtosis_bias,
        )
        merged.update(env_feats)

        if reqs["requires_rpm"] and rpm is not None:
            merged.update(
                extract_order_normalized_features(
                    env_freqs,
                    env_amp,
                    rpm,
                    order_bands=order_bands,
                    prefix="order_env",
                )
            )
            if reqs["requires_bearing_geometry"] and geometry is not None:
                raw_freqs, raw_amp, _ = compute_single_sided_spectrum(
                    window.signal,
                    window.sampling_rate_hz,
                    fft_window=fcfg.fft_window,
                    remove_mean=True,
                )
                merged.update(
                    extract_physics_frequency_features(
                        env_freqs,
                        env_amp,
                        raw_freqs,
                        raw_amp,
                        geometry,
                        rpm,
                        slip_fraction=slip_fraction,
                        min_tol_bins=min_tol_bins,
                    )
                )

    cols = get_phase6_feature_columns(feature_set, base_cfg=fcfg, order_bands=order_bands)
    ordered = {c: float(merged[c]) for c in cols}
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
    return {**meta, **ordered}


def extract_phase6_features_table(
    windows: Sequence[SignalWindow],
    *,
    feature_set: str,
    base_cfg: FeatureConfig | None = None,
    envelope_cfg: EnvelopeConfig | None = None,
    rpm_by_recording: dict[str, float] | None = None,
    geometry_by_recording: dict[str, BearingGeometry] | None = None,
    default_geometry: BearingGeometry | None = None,
    slip_fraction: float = 0.03,
    min_tol_bins: float = 1.5,
    order_bands: tuple[tuple[float, float], ...] = DEFAULT_ORDER_BANDS,
) -> pd.DataFrame:
    """Extract a complete feature DataFrame for a sequence of windows under config A-F."""
    if not windows:
        raise FeatureExtractionError("Cannot extract features from an empty window list.")
    reqs = feature_set_requirements(feature_set)
    rows: list[dict[str, object]] = []
    for w in windows:
        rpm_val: float | None = None
        if reqs["requires_rpm"]:
            if rpm_by_recording is None or w.recording_id not in rpm_by_recording:
                raise FeatureExtractionError(
                    f"Missing RPM for recording '{w.recording_id}' required by '{feature_set}'."
                )
            rpm_val = float(rpm_by_recording[w.recording_id])
        geom_val: BearingGeometry | None = None
        if reqs["requires_bearing_geometry"]:
            if geometry_by_recording is not None and w.recording_id in geometry_by_recording:
                geom_val = geometry_by_recording[w.recording_id]
            else:
                geom_val = default_geometry
            if geom_val is None:
                raise FeatureExtractionError(
                    f"Missing BearingGeometry for recording '{w.recording_id}' required by '{feature_set}'."
                )
        rows.append(
            extract_phase6_window_features(
                w,
                feature_set=feature_set,
                base_cfg=base_cfg,
                envelope_cfg=envelope_cfg,
                rpm=rpm_val,
                geometry=geom_val,
                slip_fraction=slip_fraction,
                min_tol_bins=min_tol_bins,
                order_bands=order_bands,
            )
        )
    cols = list(METADATA_COLUMNS) + get_phase6_feature_columns(
        feature_set, base_cfg=base_cfg, order_bands=order_bands
    )
    return pd.DataFrame(rows, columns=cols)
