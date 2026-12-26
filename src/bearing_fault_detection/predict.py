"""Inference pipeline predicting bearing condition on a compatible new recording."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.data_loader import load_generic_signal_file
from bearing_fault_detection.envelope import EnvelopeConfig, validate_bandpass_params
from bearing_fault_detection.features import (
    FeatureConfig,
    extract_features_table,
    get_feature_columns,
)
from bearing_fault_detection.persistence import ArtifactError, ModelBundle, load_model_bundle
from bearing_fault_detection.phase6_features import (
    extract_phase6_features_table,
    feature_set_requirements,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import BearingGeometry, resolve_bearing_geometry
from bearing_fault_detection.preprocessing import segment_recording

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    """Structured window-level and recording-level prediction output."""

    input_file: str
    model_name: str
    model_path: str
    predicted_label: str
    mean_probabilities: dict[str, float] | None
    window_count: int
    rejected_window_count: int
    window_vote_counts: dict[str, int]
    input_sampling_rate_hz: int
    target_sampling_rate_hz: int
    resampled: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_feature_schema(expected_cols: list[str], actual_cols: list[str]) -> None:
    """Ensure inference feature count and exact ordering match the trained model."""
    if len(expected_cols) != len(actual_cols):
        raise ArtifactError(
            f"Feature count mismatch: model expects {len(expected_cols)} features, "
            f"got {len(actual_cols)}."
        )
    if list(expected_cols) != list(actual_cols):
        raise ArtifactError(
            "Feature ordering mismatch between saved model schema and extracted features."
        )


def _load_geometry_input(
    bearing_model: str | None,
    geometry_json: str | Path | None,
) -> BearingGeometry | None:
    if bearing_model is not None and geometry_json is not None:
        raise ValueError("Specify either --bearing-model or --geometry-json, not both.")
    if bearing_model is not None:
        return resolve_bearing_geometry(bearing_model)
    if geometry_json is not None:
        p = Path(geometry_json)
        if not p.exists():
            raise ValueError(f"Geometry JSON file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed geometry JSON '{p}': {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Geometry JSON '{p}' must be a JSON object.")
        required = ("num_balls", "ball_diameter_in", "pitch_diameter_in")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Geometry JSON '{p}' missing required field(s): {missing}")
        if isinstance(data["num_balls"], bool) or not isinstance(data["num_balls"], int):
            raise ValueError(
                f"Geometry JSON '{p}' field 'num_balls' must be an integer, got {data['num_balls']!r}."
            )
        return BearingGeometry(
            name=str(data.get("name", p.stem)),
            num_balls=data["num_balls"],
            ball_diameter_in=float(data["ball_diameter_in"]),
            pitch_diameter_in=float(data["pitch_diameter_in"]),
            contact_angle_deg=float(data.get("contact_angle_deg", 0.0)),
            source_note=str(data.get("source_note", f"Loaded from {p.name}")),
        )
    return None


def predict_recording(
    input_path: str | Path,
    model_path: str | Path,
    *,
    sampling_rate_hz: int | None = None,
    sensor_channel: str = "DE",
    csv_column: str | None = None,
    rpm: float | None = None,
    bearing_model: str | None = None,
    geometry_json: str | Path | None = None,
    verify_checksum: bool = True,
) -> PredictionResult:
    """Predict bearing condition on a .mat, .csv, or .npy recording using a saved bundle.

    For schema_version=2 physics-informed models, required shaft speed (rpm) and bearing
    geometry are validated strictly and never silently guessed for arbitrary inputs.
    """
    bundle: ModelBundle = load_model_bundle(model_path, verify_checksum=verify_checksum)
    meta = bundle.metadata

    target_fs = int(meta["target_sampling_rate_hz"])
    if sampling_rate_hz is None:
        fname = Path(input_path).name.lower()
        catalog_map = {e.filename.lower(): e for e in build_cwru_catalog(include_off_center_outer_race=True, include_ntn_028=True)}
        if fname in catalog_map and catalog_map[fname].documented_sampling_rate_hz != target_fs:
            expected_fs = catalog_map[fname].documented_sampling_rate_hz
            raise ValueError(
                f"Input '{fname}' matches official CWRU file documented at {expected_fs} Hz, "
                f"which differs from model target {target_fs} Hz. "
                f"Pass --sampling-rate {expected_fs} explicitly to avoid silent bandwidth misinterpretation."
            )
    input_fs = int(sampling_rate_hz) if sampling_rate_hz is not None else target_fs
    if input_fs <= 0:
        raise ValueError(f"sampling_rate_hz must be positive, got {input_fs}.")

    recording = load_generic_signal_file(
        input_path,
        sampling_rate_hz=input_fs,
        sensor_channel=sensor_channel,
        csv_column=csv_column,
    )

    prep = meta["preprocessing"]
    windows, rejected = segment_recording(
        recording,
        window_length=int(prep["window_length"]),
        overlap=float(prep["overlap"]),
        target_sampling_rate_hz=target_fs,
        allow_resampling=bool(prep["allow_resampling"]),
        nan_policy=str(prep["nan_policy"]),
        drop_dc_offset=bool(prep["drop_dc_offset"]),
        lowpass_cutoff_hz=(
            float(prep["lowpass_cutoff_hz"])
            if prep.get("lowpass_cutoff_hz") is not None
            else None
        ),
    )

    fmeta = meta["features"]
    fcfg = FeatureConfig(
        fft_window=str(fmeta["fft_window"]),
        kurtosis_fisher=bool(fmeta["kurtosis_fisher"]),
        kurtosis_bias=bool(fmeta["kurtosis_bias"]),
        include_mean=bool(fmeta.get("include_mean", False)),
        frequency_bands_hz=tuple((float(lo), float(hi)) for lo, hi in fmeta["frequency_bands_hz"]),
    )
    expected_cols = [str(c) for c in meta["feature_columns"]]
    schema_version = int(meta.get("schema_version", 1))
    if schema_version == 2 and fmeta.get("feature_set_name") is not None:
        feature_set_name = str(fmeta["feature_set_name"])
        canonical_reqs = feature_set_requirements(feature_set_name)
        meta_req_rpm = bool(fmeta.get("requires_rpm", False))
        meta_req_geom = bool(fmeta.get("requires_bearing_geometry", False))
        if meta_req_rpm != canonical_reqs["requires_rpm"]:
            raise ArtifactError(
                f"Metadata requires_rpm={meta_req_rpm} conflicts with feature set '{feature_set_name}' "
                f"(expected {canonical_reqs['requires_rpm']})."
            )
        if meta_req_geom != canonical_reqs["requires_bearing_geometry"]:
            raise ArtifactError(
                f"Metadata requires_bearing_geometry={meta_req_geom} conflicts with feature set "
                f"'{feature_set_name}' (expected {canonical_reqs['requires_bearing_geometry']})."
            )
        requires_rpm = canonical_reqs["requires_rpm"]
        requires_geom = canonical_reqs["requires_bearing_geometry"]

        resolved_rpm: float | None = None
        if rpm is not None:
            if isinstance(rpm, bool) or not np.isfinite(float(rpm)) or float(rpm) <= 0.0:
                raise ValueError(f"rpm must be finite and > 0, got {rpm!r}.")
            resolved_rpm = float(rpm)
            if recording.rpm_source == "mat_file" and recording.rpm is not None and abs(resolved_rpm - recording.rpm) > 1e-6:
                logger.warning(
                    "Explicit --rpm %.2f overrides embedded .mat RPM %.2f for %s.",
                    resolved_rpm,
                    recording.rpm,
                    recording.filename,
                )
        elif recording.rpm_source == "mat_file" and recording.rpm is not None:
            resolved_rpm = float(recording.rpm)

        if requires_rpm and resolved_rpm is None:
            raise ValueError(
                f"Model '{meta.get('model_name', Path(model_path).stem)}' ({feature_set_name}) "
                "requires explicit shaft speed (--rpm) because input file has no embedded RPM key. "
                "Refusing to guess RPM."
            )

        resolved_geom = _load_geometry_input(bearing_model, geometry_json)
        if requires_geom and resolved_geom is None:
            raise ValueError(
                f"Model '{meta.get('model_name', Path(model_path).stem)}' ({feature_set_name}) "
                "requires explicit --bearing-model or --geometry-json. "
                "Refusing to assume SKF 6205 geometry for arbitrary inputs."
            )

        band_raw = fmeta.get("envelope_band_hz", [1500.0, 4500.0])
        if not isinstance(band_raw, (list, tuple)) or len(band_raw) != 2:
            raise ArtifactError(f"Invalid envelope_band_hz in model metadata: {band_raw!r}.")
        band_lo, band_hi = float(band_raw[0]), float(band_raw[1])
        filter_order = int(fmeta.get("envelope_filter_order", 4))
        if canonical_reqs["requires_envelope"]:
            validate_bandpass_params(band_lo, band_hi, target_fs, filter_order=filter_order)
            lp_cut = prep.get("lowpass_cutoff_hz")
            if lp_cut is not None and band_hi > float(lp_cut) + 1e-9:
                raise ArtifactError(
                    f"Model envelope_band_hz upper edge ({band_hi} Hz) exceeds preprocessing "
                    f"lowpass_cutoff_hz ({lp_cut} Hz)."
                )
        order_bands = tuple(
            (float(lo), float(hi))
            for lo, hi in fmeta.get(
                "order_bands",
                [[0.2, 2.0], [2.0, 4.2], [4.2, 5.1], [5.1, 6.2], [6.2, 12.0], [12.0, 40.0]],
            )
        )
        ecfg = EnvelopeConfig(
            band_low_hz=band_lo,
            band_high_hz=band_hi,
            filter_order=filter_order,
            fft_window=str(fmeta["fft_window"]),
            use_squared_envelope=bool(fmeta.get("use_squared_envelope", False)),
        )
        actual_cols = get_phase6_feature_columns(
            feature_set_name, base_cfg=fcfg, order_bands=order_bands
        )
        validate_feature_schema(expected_cols, actual_cols)
        feat_df = extract_phase6_features_table(
            windows,
            feature_set=feature_set_name,
            base_cfg=fcfg,
            envelope_cfg=ecfg,
            rpm_by_recording=({recording.recording_id: resolved_rpm} if resolved_rpm is not None else None),
            default_geometry=resolved_geom,
            slip_fraction=float(fmeta.get("slip_fraction", 0.03)),
            min_tol_bins=float(fmeta.get("min_tol_bins", 1.5)),
            order_bands=order_bands,
        )
    else:
        actual_cols = get_feature_columns(fcfg)
        validate_feature_schema(expected_cols, actual_cols)
        feat_df = extract_features_table(windows, cfg=fcfg)
    X = feat_df.loc[:, expected_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError("Extracted features contain NaN or Inf values; cannot predict.")

    preds = [str(p) for p in bundle.estimator.predict(X)]
    vote_counts = dict(sorted(Counter(preds).items()))

    mean_probs: dict[str, float] | None = None
    est_classes = [str(c) for c in getattr(bundle.estimator, "classes_", meta["classes"])]
    if hasattr(bundle.estimator, "predict_proba"):
        probs = np.asarray(bundle.estimator.predict_proba(X), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] != len(est_classes) or not np.all(np.isfinite(probs)):
            raise ArtifactError(
                f"Model predict_proba returned invalid shape {probs.shape} or non-finite values."
            )
        avg = probs.mean(axis=0)
        mean_probs = {cls: round(float(p), 4) for cls, p in zip(est_classes, avg, strict=True)}
        predicted_label = est_classes[int(np.argmax(avg))]
    else:
        predicted_label = sorted(vote_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    return PredictionResult(
        input_file=str(Path(input_path)),
        model_name=str(meta.get("model_name", Path(model_path).stem)),
        model_path=str(bundle.model_path),
        predicted_label=predicted_label,
        mean_probabilities=mean_probs,
        window_count=len(windows),
        rejected_window_count=rejected,
        window_vote_counts=vote_counts,
        input_sampling_rate_hz=input_fs,
        target_sampling_rate_hz=target_fs,
        resampled=(input_fs != target_fs),
    )
