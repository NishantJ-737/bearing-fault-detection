"""Reusable backend service for the Streamlit demonstration app.

Delegates ALL loading, preprocessing, feature extraction, schema verification,
and inference directly to the verified core modules so the UI never diverges
from the CLI pipeline.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.data_loader import RawRecording, load_generic_signal_file
from bearing_fault_detection.envelope import (
    EnvelopeConfig,
    compute_analytic_envelope,
    compute_single_sided_spectrum,
    validate_bandpass_params,
)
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
from bearing_fault_detection.physics_features import (
    BEARING_GEOMETRY_REGISTRY,
    BearingGeometry,
    compute_characteristic_frequencies,
)
from bearing_fault_detection.predict import validate_feature_schema
from bearing_fault_detection.preprocessing import SignalWindow, segment_recording

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".mat", ".csv", ".npy"})
BLOCKED_MODEL_EXTENSIONS = frozenset({".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".onnx"})


class DemoValidationError(ValueError):
    """Raised when uploaded data, model selection, or demo parameters fail validation."""


@dataclass(frozen=True)
class ModelOption:
    """Trusted local model artifact surfaced in the Streamlit selector."""

    label: str
    model_path: Path
    meta_path: Path
    model_name: str
    feature_set_name: str
    schema_version: int
    n_features: int
    target_sampling_rate_hz: int
    requires_envelope: bool
    requires_rpm: bool
    requires_bearing_geometry: bool
    envelope_band_hz: tuple[float, float] | None
    lowpass_cutoff_hz: float | None
    protocol_name: str
    model_sha256_prefix: str


@dataclass(frozen=True)
class ExampleRecording:
    """Verified local CWRU example recording option."""

    label: str
    filepath: Path
    sampling_rate_hz: int
    sensor_channel: str
    approx_rpm: float | None
    bearing_model: str
    reference_note: str


@dataclass(frozen=True)
class DemoAnalysisResult:
    """Structured real-data output powering all Streamlit tabs and downloadable reports."""

    input_name: str
    input_source: str
    model_option: ModelOption
    recording_id: str
    sensor_channel: str
    input_sampling_rate_hz: int
    target_sampling_rate_hz: int
    resampled: bool
    rpm_used: float | None
    rpm_origin: str
    geometry_used: BearingGeometry | None
    raw_signal_preview: np.ndarray
    processed_window_signal: np.ndarray
    fft_freqs_hz: np.ndarray
    fft_amp: np.ndarray
    envelope_freqs_hz: np.ndarray | None
    envelope_amp: np.ndarray | None
    envelope_band_hz: tuple[float, float] | None
    characteristic_freqs_hz: dict[str, float] | None
    predicted_label: str
    mean_probabilities: dict[str, float] | None
    window_count: int
    rejected_window_count: int
    window_vote_counts: dict[str, int]
    windows_df: pd.DataFrame
    feature_summary_df: pd.DataFrame
    warnings: tuple[str, ...]
    generated_at_utc: str
    model_sha256: str


def _parse_model_option(mpath: Path, group_label: str) -> ModelOption | None:
    meta_path = mpath.with_suffix(".meta.json")
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    sv = meta.get("schema_version")
    if isinstance(sv, bool) or sv not in (1, 2):
        return None
    fmeta = meta.get("features", {})
    prep = meta.get("preprocessing", {})
    fset = str(fmeta.get("feature_set_name") or "A_baseline_22")
    if sv == 2 and fmeta.get("feature_set_name"):
        try:
            reqs = feature_set_requirements(fset)
        except ValueError:
            return None
    else:
        reqs = {"requires_envelope": False, "requires_rpm": False, "requires_bearing_geometry": False}

    band_raw = fmeta.get("envelope_band_hz")
    env_band: tuple[float, float] | None = None
    if reqs["requires_envelope"] and isinstance(band_raw, list) and len(band_raw) == 2:
        env_band = (float(band_raw[0]), float(band_raw[1]))

    lp_raw = prep.get("lowpass_cutoff_hz")
    lp_val = float(lp_raw) if lp_raw is not None else None
    model_name = str(meta.get("model_name", mpath.stem))
    sha = str(meta.get("model_sha256", ""))
    label = f"{group_label} | {fset} | {model_name} (v{sv})"
    return ModelOption(
        label=label,
        model_path=mpath,
        meta_path=meta_path,
        model_name=model_name,
        feature_set_name=fset,
        schema_version=int(sv),
        n_features=len(meta.get("feature_columns", [])),
        target_sampling_rate_hz=int(meta.get("target_sampling_rate_hz", 12000)),
        requires_envelope=bool(reqs["requires_envelope"]),
        requires_rpm=bool(reqs["requires_rpm"]),
        requires_bearing_geometry=bool(reqs["requires_bearing_geometry"]),
        envelope_band_hz=env_band,
        lowpass_cutoff_hz=lp_val,
        protocol_name=str(meta.get("protocol_name", "unspecified")),
        model_sha256_prefix=sha[:12],
    )


def discover_trusted_models(repo_root: Path) -> list[ModelOption]:
    """Scan ONLY trusted local artifact directories for verified .joblib bundles."""
    options: list[ModelOption] = []
    v1_dir = repo_root / "artifacts" / "models"
    if v1_dir.exists():
        for mpath in sorted(v1_dir.glob("*.joblib")):
            opt = _parse_model_option(mpath, "v1 Baseline")
            if opt is not None:
                options.append(opt)

    p6_dir = repo_root / "artifacts" / "phase6" / "models"
    if p6_dir.exists():
        for sub in sorted(p6_dir.iterdir()):
            if not sub.is_dir():
                continue
            for mpath in sorted(sub.glob("*.joblib")):
                opt = _parse_model_option(mpath, "Phase 6")
                if opt is not None:
                    options.append(opt)
    return options


def discover_example_recordings(repo_root: Path) -> list[ExampleRecording]:
    """Return verified official CWRU recordings available locally on disk."""
    candidates: list[ExampleRecording] = [
        ExampleRecording(
            label="Normal_3 (100.mat, 48 kHz DE, 3 HP held-out)",
            filepath=repo_root / "data" / "raw" / "100.mat",
            sampling_rate_hz=48000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Official CWRU 48 kHz healthy baseline (load 3 HP; uses embedded RPM).",
        ),
        ExampleRecording(
            label="Normal_0 (97.mat, 48 kHz DE, 0 HP unloaded)",
            filepath=repo_root / "data" / "raw" / "97.mat",
            sampling_rate_hz=48000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Unloaded healthy baseline (hardest Normal recording for SVM; uses embedded RPM).",
        ),
        ExampleRecording(
            label="IR007_3 (108.mat, 12 kHz DE, 0.007\" Inner Race, 3 HP)",
            filepath=repo_root / "data" / "raw" / "108.mat",
            sampling_rate_hz=12000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Official CWRU 12 kHz DE inner-race fault (held-out 3 HP; uses embedded RPM).",
        ),
        ExampleRecording(
            label="B007_3 (121.mat, 12 kHz DE, 0.007\" Ball, 3 HP)",
            filepath=repo_root / "data" / "raw" / "121.mat",
            sampling_rate_hz=12000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Official CWRU 12 kHz DE rolling-element fault (held-out 3 HP; uses embedded RPM).",
        ),
        ExampleRecording(
            label="OR007@6_3 (133.mat, 12 kHz DE, 0.007\" Outer Race @6:00, 3 HP)",
            filepath=repo_root / "data" / "raw" / "133.mat",
            sampling_rate_hz=12000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Official CWRU 12 kHz DE centered outer-race fault (held-out 3 HP; uses embedded RPM).",
        ),
        ExampleRecording(
            label="OR014@6_3 (200.mat, 12 kHz DE, 0.014\" Outer Race @6:00, 3 HP — hard case)",
            filepath=repo_root / "data" / "raw" / "200.mat",
            sampling_rate_hz=12000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="SKF_6205_2RS_DE",
            reference_note="Non-monotonic low-RMS 0.014\" fault (~0.096 g, close to Normal; uses embedded RPM).",
        ),
        ExampleRecording(
            label="FE_IR007_0 (278.mat, 12 kHz FE, SKF 6203-2RS — cross-model shift)",
            filepath=repo_root / "data" / "raw_fe" / "278.mat",
            sampling_rate_hz=12000,
            sensor_channel="FE",
            approx_rpm=None,
            bearing_model="SKF_6203_2RS_FE",
            reference_note="Same CWRU rig, different bearing model (SKF 6203-2RS JEM; uses embedded RPM).",
        ),
        ExampleRecording(
            label="IR028_0 (3001.mat, 12 kHz DE, NTN 0.028\" — OOD stress test)",
            filepath=repo_root / "data" / "raw" / "3001.mat",
            sampling_rate_hz=12000,
            sensor_channel="DE",
            approx_rpm=None,
            bearing_model="",
            reference_note="NTN bearing (depth 0.050\", unpublished geometry); OOD failure test.",
        ),
    ]
    return [c for c in candidates if c.filepath.exists()]


def validate_upload_bytes(filename: str, size_bytes: int, *, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """Validate uploaded filename extension and size, strictly blocking model artifacts."""
    safe_name = Path(filename).name
    if not safe_name:
        raise DemoValidationError("Uploaded file has an empty filename.")
    suffix = Path(safe_name).suffix.lower()
    if suffix in BLOCKED_MODEL_EXTENSIONS:
        raise DemoValidationError(
            f"Refusing '{safe_name}': uploading model/pickle binaries ({suffix}) is prohibited for security reasons. "
            "Select a trusted local model artifact instead."
        )
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise DemoValidationError(
            f"Unsupported file extension '{suffix or '(none)'}'. Supported vibration inputs: .mat, .csv, .npy."
        )
    if size_bytes <= 0:
        raise DemoValidationError(f"Uploaded file '{safe_name}' is empty (0 bytes).")
    if size_bytes > max_bytes:
        raise DemoValidationError(
            f"Uploaded file '{safe_name}' ({size_bytes / (1024 * 1024):.1f} MB) exceeds the "
            f"{max_bytes / (1024 * 1024):.0f} MB upload limit."
        )


def _check_cwru_catalog_guards(
    filename: str,
    input_fs: int,
    target_fs: int,
    requires_geom: bool,
) -> list[str]:
    """Check known CWRU sampling-rate mismatches (hard error) and NTN OOD warnings."""
    fname = Path(filename).name.lower()
    catalog_map = {
        e.filename.lower(): e
        for e in build_cwru_catalog(include_off_center_outer_race=True, include_ntn_028=True)
    }
    warnings_list: list[str] = []
    if fname in catalog_map:
        entry = catalog_map[fname]
        if entry.documented_sampling_rate_hz != input_fs:
            warnings_list.append(
                f"Input '{fname}' matches an official CWRU file documented at "
                f"{entry.documented_sampling_rate_hz} Hz, but {input_fs} Hz was provided. "
                "Verify the sampling frequency to avoid bandwidth misinterpretation."
            )
        if entry.bearing_make == "NTN":
            msg = (
                f"'{fname}' is a CWRU NTN 0.028\" bearing (pit depth 0.050\" vs SKF 0.011\"), "
                "which is severely out-of-distribution for SKF-trained models."
            )
            if requires_geom:
                msg += " NTN internal geometry is unpublished by CWRU; predictions using SKF geometry are physically invalid."
            warnings_list.append(msg)
    elif input_fs != target_fs:
        warnings_list.append(
            f"Input sampling rate ({input_fs} Hz) differs from model target ({target_fs} Hz); "
            "anti-aliased polyphase resampling was applied."
        )
    return warnings_list


def run_demo_analysis(
    input_path: str | Path,
    model_option: ModelOption,
    *,
    sampling_rate_hz: int,
    sensor_channel: str = "DE",
    csv_column: str | None = None,
    rpm: float | None = None,
    geometry: BearingGeometry | None = None,
    display_name: str | None = None,
    input_source: str = "local_file",
) -> DemoAnalysisResult:
    """Run full verified preprocessing, feature extraction, signal analysis, and inference."""
    if isinstance(sampling_rate_hz, bool) or not isinstance(sampling_rate_hz, int) or sampling_rate_hz <= 0:
        raise DemoValidationError(f"Sampling frequency must be a positive integer (Hz), got {sampling_rate_hz!r}.")

    bundle: ModelBundle = load_model_bundle(model_option.model_path, verify_checksum=True)
    meta = bundle.metadata
    target_fs = int(meta["target_sampling_rate_hz"])
    prep = meta["preprocessing"]
    fmeta = meta["features"]
    schema_version = int(meta["schema_version"])

    # Strict schema_version=2 requirement verification (matching predict.py)
    feature_set_name = str(fmeta.get("feature_set_name") or "A_baseline_22")
    if schema_version == 2 and fmeta.get("feature_set_name") is not None:
        canonical_reqs = feature_set_requirements(feature_set_name)
        if bool(fmeta.get("requires_rpm", False)) != canonical_reqs["requires_rpm"]:
            raise ArtifactError("Model metadata requires_rpm conflicts with canonical feature set.")
        if bool(fmeta.get("requires_bearing_geometry", False)) != canonical_reqs["requires_bearing_geometry"]:
            raise ArtifactError("Model metadata requires_bearing_geometry conflicts with canonical feature set.")
    else:
        canonical_reqs = {"requires_envelope": False, "requires_rpm": False, "requires_bearing_geometry": False}

    shown_name = display_name or Path(input_path).name
    warnings_list = _check_cwru_catalog_guards(
        shown_name,
        sampling_rate_hz,
        target_fs,
        canonical_reqs["requires_bearing_geometry"],
    )

    recording: RawRecording = load_generic_signal_file(
        input_path,
        sampling_rate_hz=sampling_rate_hz,
        sensor_channel=sensor_channel,
        csv_column=csv_column or None,
    )

    # Resolve RPM without silent guessing when required
    rpm_used: float | None = None
    rpm_origin = "not_used"
    if rpm is not None:
        if isinstance(rpm, bool) or not np.isfinite(float(rpm)) or float(rpm) <= 0.0:
            raise DemoValidationError(f"RPM must be finite and > 0, got {rpm!r}.")
        rpm_used = float(rpm)
        rpm_origin = "user_input"
        if recording.rpm_source == "mat_file" and recording.rpm is not None and abs(rpm_used - recording.rpm) > 1e-6:
            warnings_list.append(
                f"User RPM ({rpm_used:.1f}) overrides embedded .mat RPM ({recording.rpm:.1f})."
            )
    elif recording.rpm_source == "mat_file" and recording.rpm is not None:
        rpm_used = float(recording.rpm)
        rpm_origin = "mat_file"

    if canonical_reqs["requires_rpm"] and rpm_used is None:
        raise DemoValidationError(
            f"Model '{model_option.model_name}' ({feature_set_name}) requires explicit shaft speed (RPM) "
            "because the input file has no embedded RPM key."
        )
    if canonical_reqs["requires_bearing_geometry"] and geometry is None:
        raise DemoValidationError(
            f"Model '{model_option.model_name}' ({feature_set_name}) requires an explicit verified bearing geometry."
        )

    windows: list[SignalWindow]
    windows, rejected = segment_recording(
        recording,
        window_length=int(prep["window_length"]),
        overlap=float(prep["overlap"]),
        target_sampling_rate_hz=target_fs,
        allow_resampling=bool(prep["allow_resampling"]),
        nan_policy=str(prep["nan_policy"]),
        drop_dc_offset=bool(prep["drop_dc_offset"]),
        lowpass_cutoff_hz=(
            float(prep["lowpass_cutoff_hz"]) if prep.get("lowpass_cutoff_hz") is not None else None
        ),
    )

    fcfg = FeatureConfig(
        fft_window=str(fmeta["fft_window"]),
        kurtosis_fisher=bool(fmeta["kurtosis_fisher"]),
        kurtosis_bias=bool(fmeta["kurtosis_bias"]),
        include_mean=bool(fmeta.get("include_mean", False)),
        frequency_bands_hz=tuple((float(lo), float(hi)) for lo, hi in fmeta["frequency_bands_hz"]),
    )
    expected_cols = [str(c) for c in meta["feature_columns"]]

    env_band_used: tuple[float, float] | None = None
    env_order = int(fmeta.get("envelope_filter_order", 4))
    env_squared = bool(fmeta.get("use_squared_envelope", False))
    if schema_version == 2 and fmeta.get("feature_set_name") is not None:
        band_raw = fmeta.get("envelope_band_hz", [1500.0, 4500.0])
        if not isinstance(band_raw, (list, tuple)) or len(band_raw) != 2:
            raise ArtifactError(f"Invalid envelope_band_hz in model metadata: {band_raw!r}.")
        band_lo, band_hi = float(band_raw[0]), float(band_raw[1])
        if canonical_reqs["requires_envelope"]:
            validate_bandpass_params(band_lo, band_hi, target_fs, filter_order=env_order)
            lp_cut = prep.get("lowpass_cutoff_hz")
            if lp_cut is not None and band_hi > float(lp_cut) + 1e-9:
                raise ArtifactError(
                    f"Model envelope_band_hz upper edge ({band_hi} Hz) exceeds lowpass_cutoff_hz ({lp_cut} Hz)."
                )
            env_band_used = (band_lo, band_hi)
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
            filter_order=env_order,
            fft_window=fcfg.fft_window,
            use_squared_envelope=env_squared,
        )
        actual_cols = get_phase6_feature_columns(feature_set_name, base_cfg=fcfg, order_bands=order_bands)
        validate_feature_schema(expected_cols, actual_cols)
        feat_df = extract_phase6_features_table(
            windows,
            feature_set=feature_set_name,
            base_cfg=fcfg,
            envelope_cfg=ecfg,
            rpm_by_recording=({recording.recording_id: rpm_used} if rpm_used is not None else None),
            default_geometry=geometry,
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
        raise DemoValidationError("Extracted features contain NaN or Inf values; cannot run inference.")

    preds = [str(p) for p in bundle.estimator.predict(X)]
    vote_counts = dict(sorted(Counter(preds).items()))
    est_classes = [str(c) for c in getattr(bundle.estimator, "classes_", meta["classes"])]

    mean_probs: dict[str, float] | None = None
    win_df_data: dict[str, Any] = {
        "window_index": feat_df["window_index"].astype(int).to_numpy(),
        "start_sample": feat_df["start_sample"].astype(int).to_numpy(),
        "end_sample": feat_df["end_sample"].astype(int).to_numpy(),
        "predicted_label": preds,
    }
    if hasattr(bundle.estimator, "predict_proba"):
        probs = np.asarray(bundle.estimator.predict_proba(X), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] != len(est_classes) or not np.all(np.isfinite(probs)):
            raise ArtifactError(
                f"Model predict_proba returned invalid shape {probs.shape} or non-finite values."
            )
        avg = probs.mean(axis=0)
        mean_probs = {cls: round(float(p), 4) for cls, p in zip(est_classes, avg, strict=True)}
        predicted_label = est_classes[int(np.argmax(avg))]
        for idx, cls in enumerate(est_classes):
            win_df_data[f"prob_{cls}"] = np.round(probs[:, idx], 4)
        win_df_data["max_prob"] = np.round(np.max(probs, axis=1), 4)
        mean_max_conf = float(np.mean(np.max(probs, axis=1)))
        if mean_max_conf < 0.70:
            warnings_list.append(
                f"Low mean window confidence ({mean_max_conf:.2f} < 0.70); treat prediction as uncertain or possible OOD."
            )
    else:
        predicted_label = sorted(vote_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    # Always disclose known model uncertainty limitation
    if model_option.model_name == "svm_rbf":
        warnings_list.append(
            "Calibration limitation: Platt-calibrated RBF SVM showed severe overconfidence on OOD tests "
            "(97-100% false acceptance on @12:00 / FE 6203). Do not interpret SVM probabilities as guaranteed reliability."
        )
    if len(vote_counts) > 1:
        warnings_list.append(
            f"Mixed window predictions detected ({vote_counts}); inspect window-level probabilities."
        )
    if rejected > 0:
        warnings_list.append(f"{rejected} window(s) were rejected due to non-finite sample values.")

    # Real signal & spectral visualizations from the actual processed first window
    first_win = windows[0].signal
    fft_freqs, fft_amp, _ = compute_single_sided_spectrum(
        first_win, target_fs, fft_window=fcfg.fft_window, remove_mean=True
    )
    env_freqs: np.ndarray | None = None
    env_amp: np.ndarray | None = None
    if env_band_used is not None:
        env_sig = compute_analytic_envelope(
            first_win,
            target_fs,
            band_low_hz=env_band_used[0],
            band_high_hz=env_band_used[1],
            filter_order=env_order,
            remove_dc=True,
            squared=env_squared,
        )
        env_freqs, env_amp, _ = compute_single_sided_spectrum(
            env_sig, target_fs, fft_window=fcfg.fft_window, remove_mean=True
        )

    char_freqs = (
        compute_characteristic_frequencies(geometry, rpm_used)
        if (geometry is not None and rpm_used is not None)
        else None
    )

    feat_stats = feat_df.loc[:, expected_cols].agg(["mean", "std", "min", "max"]).T.reset_index()
    feat_stats.columns = ["feature", "mean", "std", "min", "max"]
    feat_stats["std"] = feat_stats["std"].fillna(0.0)

    raw_preview_len = min(recording.signal.size, max(4096, int(prep["window_length"]) * 2))
    return DemoAnalysisResult(
        input_name=shown_name,
        input_source=input_source,
        model_option=model_option,
        recording_id=recording.recording_id,
        sensor_channel=sensor_channel,
        input_sampling_rate_hz=sampling_rate_hz,
        target_sampling_rate_hz=target_fs,
        resampled=(sampling_rate_hz != target_fs),
        rpm_used=rpm_used,
        rpm_origin=rpm_origin,
        geometry_used=geometry,
        raw_signal_preview=recording.signal[:raw_preview_len].copy(),
        processed_window_signal=first_win.copy(),
        fft_freqs_hz=fft_freqs,
        fft_amp=fft_amp,
        envelope_freqs_hz=env_freqs,
        envelope_amp=env_amp,
        envelope_band_hz=env_band_used,
        characteristic_freqs_hz=char_freqs,
        predicted_label=predicted_label,
        mean_probabilities=mean_probs,
        window_count=len(windows),
        rejected_window_count=rejected,
        window_vote_counts=vote_counts,
        windows_df=pd.DataFrame(win_df_data),
        feature_summary_df=feat_stats,
        warnings=tuple(warnings_list),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=str(meta["model_sha256"]),
    )


def run_demo_analysis_from_bytes(
    filename: str,
    payload: bytes,
    model_option: ModelOption,
    *,
    sampling_rate_hz: int,
    sensor_channel: str = "DE",
    csv_column: str | None = None,
    rpm: float | None = None,
    geometry: BearingGeometry | None = None,
) -> DemoAnalysisResult:
    """Validate uploaded bytes safely, run analysis in an isolated temp dir, and clean up."""
    validate_upload_bytes(filename, len(payload))
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(payload)
        return run_demo_analysis(
            tmp_path,
            model_option,
            sampling_rate_hz=sampling_rate_hz,
            sensor_channel=sensor_channel,
            csv_column=csv_column,
            rpm=rpm,
            geometry=geometry,
            display_name=safe_name,
            input_source="user_upload",
        )


def build_prediction_report_json(result: DemoAnalysisResult) -> str:
    """Serialize analysis output into a self-contained JSON report."""
    payload: dict[str, Any] = {
        "disclaimer": (
            "Experimental bearing fault classification demonstration trained on CWRU laboratory data. "
            "NOT an industrial safety or condition-monitoring system."
        ),
        "generated_at_utc": result.generated_at_utc,
        "input": {
            "name": result.input_name,
            "source": result.input_source,
            "sensor_channel": result.sensor_channel,
            "input_sampling_rate_hz": result.input_sampling_rate_hz,
            "target_sampling_rate_hz": result.target_sampling_rate_hz,
            "resampled": result.resampled,
            "rpm_used": result.rpm_used,
            "rpm_origin": result.rpm_origin,
            "bearing_geometry": result.geometry_used.name if result.geometry_used else None,
        },
        "model": {
            "label": result.model_option.label,
            "model_name": result.model_option.model_name,
            "feature_set_name": result.model_option.feature_set_name,
            "schema_version": result.model_option.schema_version,
            "n_features": result.model_option.n_features,
            "envelope_band_hz": list(result.envelope_band_hz) if result.envelope_band_hz else None,
            "model_sha256": result.model_sha256,
        },
        "prediction": {
            "recording_level_label": result.predicted_label,
            "mean_probabilities": result.mean_probabilities,
            "window_count": result.window_count,
            "rejected_window_count": result.rejected_window_count,
            "window_vote_counts": result.window_vote_counts,
        },
        "warnings": list(result.warnings),
        "feature_summary": result.feature_summary_df.round(6).to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2)


def build_prediction_report_markdown(result: DemoAnalysisResult) -> str:
    """Serialize analysis output into a concise human-readable Markdown report."""
    lines = [
        "# Bearing Fault Detection — Prediction Report",
        "",
        "> **Experimental Notice:** Laboratory research demonstration trained on CWRU data. NOT an industrial safety or condition-monitoring system.",
        "",
        f"- **Generated (UTC):** `{result.generated_at_utc}`",
        f"- **Input:** `{result.input_name}` (`{result.input_source}`, sensor `{result.sensor_channel}`)",
        f"- **Sampling Rate:** `{result.input_sampling_rate_hz} Hz` → target `{result.target_sampling_rate_hz} Hz` (resampled: `{result.resampled}`)",
        f"- **RPM:** `{result.rpm_used}` (`{result.rpm_origin}`)",
        f"- **Bearing Geometry:** `{result.geometry_used.name if result.geometry_used else 'not required / not provided'}`",
        f"- **Model:** `{result.model_option.label}` (SHA-256: `{result.model_sha256[:16]}…`)",
        "",
        "## Prediction Summary",
        f"- **Recording-level predicted condition:** **{result.predicted_label}**",
        f"- **Windows analyzed:** `{result.window_count}` (`{result.rejected_window_count}` rejected)",
        f"- **Window vote counts:** `{result.window_vote_counts}`",
        f"- **Mean probabilities:** `{result.mean_probabilities}`",
        "",
    ]
    if result.warnings:
        lines.append("## Uncertainty & OOD Warnings")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append("")
    lines.extend(["## Top Feature Summary (Across Windows)", "", "| Feature | Mean | Std | Min | Max |", "|---|---:|---:|---:|---:|"])
    for _, row in result.feature_summary_df.head(15).iterrows():
        lines.append(
            f"| `{row['feature']}` | {row['mean']:.5g} | {row['std']:.5g} | {row['min']:.5g} | {row['max']:.5g} |"
        )
    return "\n".join(lines) + "\n"


def load_experiment_comparison_tables(repo_root: Path) -> dict[str, pd.DataFrame | None]:
    """Load actual committed experimental CSV summaries (never hardcoded values)."""
    v1_csv = repo_root / "reports" / "model_comparison.csv"
    p6_csv = repo_root / "reports" / "phase6" / "ablation_protocol_b_summary.csv"
    return {
        "v1_comparison": pd.read_csv(v1_csv) if v1_csv.exists() else None,
        "phase6_ablation_b": pd.read_csv(p6_csv) if p6_csv.exists() else None,
    }


def list_verified_geometries() -> dict[str, BearingGeometry]:
    """Return verified CWRU bearing geometry presets."""
    return dict(BEARING_GEOMETRY_REGISTRY)
