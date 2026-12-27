"""Reusable backend service for the Streamlit demonstration app.

Delegates ALL loading, preprocessing, feature extraction, schema verification,
and inference directly to the verified core modules so the UI never diverges
from the CLI pipeline.

Security model for public deployments:
- When loading pinned deployment artifacts (require_manifest=True), ONLY model
  bundles listed in deploy/model_manifest.json are surfaced or deserialized.
  Both the .joblib file and .meta.json sidecar are verified against SHA-256
  digests and byte sizes pinned in trusted repository configuration.
- User-uploaded model/pickle binaries are unconditionally rejected.
- Uploaded .mat files undergo bounded MAT v5 miCOMPRESSED zlib preflight
  decompression before scipy.io.loadmat() is called.
- Uploaded signals are capped in byte size, sample count, and CSV column count,
  processed inside an isolated TemporaryDirectory, and never retained or logged.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import struct
import tempfile
import urllib.parse
import uuid
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import sklearn

from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.data_loader import (
    DataLoadError,
    RawRecording,
    compute_signal_sha256,
    load_generic_signal_file,
)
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
from bearing_fault_detection.synthetic_demo import (
    SYNTHETIC_DEMO_CATALOG,
    SyntheticDemoSignal,
    generate_synthetic_demo_signal,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload cap
MAX_OFFICIAL_FETCH_BYTES = 12 * 1024 * 1024  # 12 MB cap for single official CWRU .mat fetch
MAX_MAT_EXPANDED_BYTES = 128 * 1024 * 1024  # 128 MB post-decompression cap
MAX_SAMPLES = 1_000_000  # ~83 s at 12 kHz, ~20 s at 48 kHz
MAX_CSV_COLUMNS = 50
MAX_SAMPLING_RATE_HZ = 200_000
MAX_RPM = 60_000.0
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".mat", ".csv", ".npy"})
BLOCKED_MODEL_EXTENSIONS = frozenset({".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".onnx"})
DEPLOY_MANIFEST_REL = Path("deploy") / "model_manifest.json"
DEPLOY_MODELS_REL = Path("deploy") / "models"
OFFICIAL_CWRU_HOST = "engineering.case.edu"
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_MAT_MI_MATRIX = 14
_MAT_MI_COMPRESSED = 15

# Concise human-readable labels for narrow desktop/mobile sidebars (manifest ID kept in provenance).
_SHORT_MODEL_LABELS: dict[str, str] = {
    "v1_baseline_rf": "Baseline RF — Time+FFT (22 feat)",
    "v1_baseline_svm": "Baseline SVM — Time+FFT (22 feat)",
    "phase6_d_rf": "Phase 6D RF — +Order Norm (33 feat, RPM)",
    "phase6_e_rf": "Phase 6E RF — Scale-Inv (53 feat, Rec.)",
    "phase6_e_svm": "Phase 6E SVM — Scale-Inv (53 feat, OOD-prone)",
}

# Verified real CWRU primary-dataset class medians (post 5 kHz LP, data/processed/features.csv)
# used purely for transparent distribution-shift diagnostics on synthetic demos (NEVER for prediction).
REAL_CWRU_CLASS_MEDIANS: dict[str, dict[str, float]] = {
    "Normal": {
        "rms": 0.0564,
        "kurtosis": -0.0424,
        "fft_spectral_entropy": 0.6543,
        "fft_dominant_freq_hz": 357.4,
        "fft_band_ratio_3000_5000_hz": 0.3983,
    },
    "InnerRace": {
        "rms": 0.2959,
        "kurtosis": 4.6629,
        "fft_spectral_entropy": 0.7100,
        "fft_dominant_freq_hz": 2882.8,
        "fft_band_ratio_3000_5000_hz": 0.4373,
    },
    "Ball": {
        "rms": 0.1345,
        "kurtosis": 0.2987,
        "fft_spectral_entropy": 0.6791,
        "fft_dominant_freq_hz": 3304.7,
        "fft_band_ratio_3000_5000_hz": 0.7024,
    },
    "OuterRace": {
        "rms": 0.5574,
        "kurtosis": 4.7732,
        "fft_spectral_entropy": 0.7002,
        "fft_dominant_freq_hz": 3392.6,
        "fft_band_ratio_3000_5000_hz": 0.7109,
    },
}

SYNTHETIC_DEMO_WARNING = (
    "SYNTHETIC DEMONSTRATION SIGNAL — mathematically generated for pipeline illustration only. "
    "This is NOT a real CWRU experimental recording and does NOT represent diagnostic accuracy."
)


@dataclass(frozen=True)
class OfficialCWRUExample:
    """Metadata for one official CWRU recording fetched on demand (NOT redistributed in Git)."""

    filename: str
    label: str
    url: str
    expected_bytes: int
    expected_sha256: str
    sampling_rate_hz: int
    sensor_channel: str
    bearing_model: str
    true_condition_note: str


OFFICIAL_CWRU_EXAMPLES: tuple[OfficialCWRUExample, ...] = (
    OfficialCWRUExample(
        filename="100.mat",
        label="Normal_3 — 100.mat (48 kHz DE, 7.4 MB)",
        url="https://engineering.case.edu/sites/default/files/100.mat",
        expected_bytes=7770624,
        expected_sha256="88a5990cb541320e91505a1d72139e1993500ffe6e292a451011667f4138ca78",
        sampling_rate_hz=48000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU healthy baseline, 3 HP held-out load (embedded RPM ~1725).",
    ),
    OfficialCWRUExample(
        filename="97.mat",
        label="Normal_0 — 97.mat (48 kHz DE, 3.7 MB)",
        url="https://engineering.case.edu/sites/default/files/97.mat",
        expected_bytes=3903344,
        expected_sha256="16bf48babcf1c7ac224bc1a81cd9eafdb27e42d5cf559761907e067e8eeadf3c",
        sampling_rate_hz=48000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU unloaded healthy baseline (hardest Normal case for v1 SVM).",
    ),
    OfficialCWRUExample(
        filename="108.mat",
        label="IR007_3 — 108.mat (12 kHz DE, 2.8 MB)",
        url="https://engineering.case.edu/sites/default/files/108.mat",
        expected_bytes=2950416,
        expected_sha256="d415f0e65128bfa0b118c2051c988fb0dc6ce3e4c8aa45fdc5ad1d0967462e7d",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU 0.007\" Inner Race fault, 3 HP held-out (embedded RPM ~1721).",
    ),
    OfficialCWRUExample(
        filename="121.mat",
        label="B007_3 — 121.mat (12 kHz DE, 2.8 MB)",
        url="https://engineering.case.edu/sites/default/files/121.mat",
        expected_bytes=2917752,
        expected_sha256="52f686e984ba8e9b04a047a57416271cdb322cee57ee105dce58926a24b966cb",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU 0.007\" Ball fault, 3 HP held-out load.",
    ),
    OfficialCWRUExample(
        filename="133.mat",
        label="OR007@6_3 — 133.mat (12 kHz DE, 2.8 MB)",
        url="https://engineering.case.edu/sites/default/files/133.mat",
        expected_bytes=2942112,
        expected_sha256="53f076cb0d905cf46bffaee7736abce8224ffed777deed03c0c863d762a90c71",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU 0.007\" Outer Race @6:00, 3 HP held-out load.",
    ),
    OfficialCWRUExample(
        filename="200.mat",
        label="OR014@6_3 — 200.mat (hard case, 2.8 MB)",
        url="https://engineering.case.edu/sites/default/files/200.mat",
        expected_bytes=2928192,
        expected_sha256="2526483d2701220a700df8e6c9db0c527641b0887225907f4096610dd7120f4b",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        bearing_model="SKF_6205_2RS_DE",
        true_condition_note="Real CWRU 0.014\" Outer Race @6:00 (~0.094 g low-RMS hard case).",
    ),
    OfficialCWRUExample(
        filename="278.mat",
        label="FE_IR007_0 — 278.mat (SKF 6203, 2.8 MB)",
        url="https://engineering.case.edu/sites/default/files/278.mat",
        expected_bytes=2937304,
        expected_sha256="1ad584953158dcdf4eb1ceba71dee781e5596163aad37a2619b0649213f9e3dd",
        sampling_rate_hz=12000,
        sensor_channel="FE",
        bearing_model="SKF_6203_2RS_FE",
        true_condition_note="Real CWRU 12k Fan-End SKF 6203-2RS Inner Race (cross-model shift).",
    ),
    OfficialCWRUExample(
        filename="3001.mat",
        label="IR028_0 — 3001.mat (NTN OOD, 0.9 MB)",
        url="https://engineering.case.edu/sites/default/files/3001.mat",
        expected_bytes=966608,
        expected_sha256="2e7400f922b75888dbee1fc3ab8c7cd770822127aa97353b7b622de103e79d46",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        bearing_model="",
        true_condition_note="Real CWRU NTN 0.028\" (pit depth 0.050\", unpublished geometry — OOD stress test).",
    ),
)


class DemoValidationError(ValueError):
    """Raised when uploaded data, model selection, or demo parameters fail validation."""


@dataclass(frozen=True)
class ModelOption:
    """Trusted local or manifest-pinned model artifact surfaced in the selector."""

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
    pinned_model_sha256: str | None = None
    pinned_meta_sha256: str | None = None
    pinned_model_bytes: int | None = None
    pinned_meta_bytes: int | None = None
    manifest_id: str | None = None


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
    """Structured real-data or clearly labeled synthetic output for Streamlit tabs & reports."""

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
    intended_label: str | None = None
    disagreement_explanation: str | None = None
    disagreement_details: tuple[str, ...] = ()
    max_scaler_abs_z: float | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_display_name(name: str) -> str:
    cleaned = "".join(ch for ch in Path(name).name if ch.isprintable() and ch not in "\r\n\t")
    return cleaned or "recording"


def _resolve_under_root(root: Path, rel_path: str, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ArtifactError(f"Pinned manifest {label} must be a non-empty relative path string.")
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ArtifactError(f"Pinned manifest {label} must be relative, got {rel_path!r}.")
    root_resolved = root.resolve()
    target = (root_resolved / rel).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ArtifactError(f"Pinned manifest {label} escapes allowed directory: {rel_path!r}.") from exc
    return target


def _verify_pinned_files(
    *,
    model_path: Path,
    meta_path: Path,
    expected_model_sha: str,
    expected_meta_sha: str,
    expected_model_bytes: int | None = None,
    expected_meta_bytes: int | None = None,
) -> None:
    if not model_path.exists():
        raise ArtifactError(f"Pinned model artifact missing: {model_path.name}")
    if not meta_path.exists():
        raise ArtifactError(f"Pinned model metadata sidecar missing: {meta_path.name}")
    if expected_model_bytes is not None and model_path.stat().st_size != expected_model_bytes:
        raise ArtifactError(
            f"Pinned size mismatch for '{model_path.name}': expected {expected_model_bytes} bytes, "
            f"got {model_path.stat().st_size} bytes."
        )
    if expected_meta_bytes is not None and meta_path.stat().st_size != expected_meta_bytes:
        raise ArtifactError(
            f"Pinned size mismatch for '{meta_path.name}': expected {expected_meta_bytes} bytes, "
            f"got {meta_path.stat().st_size} bytes."
        )
    actual_model_sha = _sha256_file(model_path)
    if actual_model_sha != expected_model_sha:
        raise ArtifactError(
            f"Pinned SHA-256 mismatch for '{model_path.name}': artifact may be corrupted or modified."
        )
    actual_meta_sha = _sha256_file(meta_path)
    if actual_meta_sha != expected_meta_sha:
        raise ArtifactError(
            f"Pinned SHA-256 mismatch for '{meta_path.name}': sidecar metadata may be corrupted or modified."
        )


def _parse_model_option(
    mpath: Path,
    group_label: str,
    *,
    meta_path_override: Path | None = None,
    pinned_model_sha256: str | None = None,
    pinned_meta_sha256: str | None = None,
    pinned_model_bytes: int | None = None,
    pinned_meta_bytes: int | None = None,
    manifest_id: str | None = None,
) -> ModelOption | None:
    meta_path = meta_path_override or mpath.with_suffix(".meta.json")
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
    sha = pinned_model_sha256 or str(meta.get("model_sha256", ""))
    if manifest_id and manifest_id in _SHORT_MODEL_LABELS:
        label = _SHORT_MODEL_LABELS[manifest_id]
    else:
        pin_tag = " [pinned]" if pinned_model_sha256 else ""
        label = f"{group_label} | {fset} | {model_name} (v{sv}){pin_tag}"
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
        pinned_model_sha256=pinned_model_sha256,
        pinned_meta_sha256=pinned_meta_sha256,
        pinned_model_bytes=pinned_model_bytes,
        pinned_meta_bytes=pinned_meta_bytes,
        manifest_id=manifest_id,
    )


def load_deployment_models(repo_root: Path) -> tuple[list[ModelOption], list[str]]:
    """Load ONLY maintainer-pinned models verified against deploy/model_manifest.json.

    Returns (verified_options, integrity_errors). Never falls back to unpinned artifacts.
    """
    manifest_path = repo_root / DEPLOY_MANIFEST_REL
    if not manifest_path.exists():
        return [], [f"Pinned deployment manifest not found: {DEPLOY_MANIFEST_REL.as_posix()}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], [f"Corrupted deployment manifest ({DEPLOY_MANIFEST_REL.as_posix()}): {exc}"]
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
        return [], ["Unsupported deployment manifest version; expected manifest_version == 1."]
    entries = manifest.get("models")
    if not isinstance(entries, list):
        return [], ["Deployment manifest 'models' field must be a list."]

    options: list[ModelOption] = []
    errors: list[str] = []
    models_root = repo_root / DEPLOY_MODELS_REL
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Manifest entry #{idx} is not an object.")
            continue
        eid = str(entry.get("id", f"entry_{idx}"))
        try:
            mpath = _resolve_under_root(repo_root, str(entry.get("model_path", "")), f"{eid}.model_path")
            jpath = _resolve_under_root(repo_root, str(entry.get("meta_path", "")), f"{eid}.meta_path")
            # Enforce strictly inside deploy/models/
            mpath.relative_to(models_root.resolve())
            jpath.relative_to(models_root.resolve())
            m_sha = str(entry.get("model_sha256", "")).lower()
            j_sha = str(entry.get("meta_sha256", "")).lower()
            if len(m_sha) != 64 or len(j_sha) != 64:
                raise ArtifactError(f"Manifest entry '{eid}' contains invalid SHA-256 hex length.")
            m_bytes = entry.get("model_bytes")
            j_bytes = entry.get("meta_bytes")
            if m_bytes is not None and (isinstance(m_bytes, bool) or not isinstance(m_bytes, int) or m_bytes <= 0):
                raise ArtifactError(f"Manifest entry '{eid}' has invalid model_bytes.")
            if j_bytes is not None and (isinstance(j_bytes, bool) or not isinstance(j_bytes, int) or j_bytes <= 0):
                raise ArtifactError(f"Manifest entry '{eid}' has invalid meta_bytes.")

            _verify_pinned_files(
                model_path=mpath,
                meta_path=jpath,
                expected_model_sha=m_sha,
                expected_meta_sha=j_sha,
                expected_model_bytes=m_bytes,
                expected_meta_bytes=j_bytes,
            )
            opt = _parse_model_option(
                mpath,
                str(entry.get("group_label", "Pinned")),
                meta_path_override=jpath,
                pinned_model_sha256=m_sha,
                pinned_meta_sha256=j_sha,
                pinned_model_bytes=m_bytes,
                pinned_meta_bytes=j_bytes,
                manifest_id=eid,
            )
            if opt is None:
                raise ArtifactError(f"Metadata sidecar for '{eid}' failed schema validation.")
            options.append(opt)
        except (ArtifactError, ValueError) as exc:
            logger.warning("Skipping pinned model '%s': %s", eid, exc)
            errors.append(f"{eid}: {exc}")
    return options, errors


def discover_trusted_models(repo_root: Path, *, require_manifest: bool = False) -> list[ModelOption]:
    """Discover trusted local model bundles.

    Public deployments pass require_manifest=True to allow ONLY bundles verified
    against deploy/model_manifest.json.
    """
    if require_manifest or (repo_root / DEPLOY_MANIFEST_REL).exists():
        options, _ = load_deployment_models(repo_root)
        return options

    options = []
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


def discover_synthetic_demo_signals() -> list[SyntheticDemoSignal]:
    """Return clearly labeled synthetic demonstration signals (NOT real CWRU data)."""
    return list(SYNTHETIC_DEMO_CATALOG)


def discover_official_cwru_examples() -> list[OfficialCWRUExample]:
    """Return allowlisted official CWRU recordings fetchable on demand (no Git redistribution)."""
    return list(OFFICIAL_CWRU_EXAMPLES)


def default_cwru_cache_dir() -> Path:
    """Return an isolated temp cache directory outside the Git repository."""
    return Path(tempfile.gettempdir()) / "bearing_fd_cwru_cache"


def fetch_official_cwru_example(
    filename: str,
    *,
    cache_dir: Path | None = None,
    timeout_sec: int = 30,
) -> tuple[OfficialCWRUExample, Path, bool]:
    """Download one allowlisted official CWRU .mat file on explicit user request.

    Verifies HTTPS host allowlist, max byte cap, exact expected byte length, and
    exact pinned SHA-256 digest from committed repository manifests.
    Returns (example_spec, local_path, was_cached).
    """
    spec_map = {ex.filename: ex for ex in OFFICIAL_CWRU_EXAMPLES}
    if filename not in spec_map:
        raise DemoValidationError(
            f"Refusing '{filename}': not in the allowlisted official CWRU catalog."
        )
    spec = spec_map[filename]
    parsed = urllib.parse.urlparse(spec.url)
    if parsed.scheme != "https" or parsed.hostname != OFFICIAL_CWRU_HOST:
        raise DemoValidationError(f"Refusing non-allowlisted CWRU URL: {spec.url}")

    target_dir = cache_dir or default_cwru_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / spec.filename
    if dest.exists():
        if dest.stat().st_size == spec.expected_bytes and _sha256_file(dest) == spec.expected_sha256:
            return spec, dest, True
        dest.unlink(missing_ok=True)

    tmp = target_dir / f"{spec.filename}.{uuid.uuid4().hex}.tmp"
    try:
        try:
            with requests.get(
                spec.url,
                timeout=timeout_sec,
                stream=True,
                headers={"User-Agent": "bearing-fault-detection-demo/0.2.2"},
            ) as resp:
                resp.raise_for_status()
                downloaded = 0
                digest = hashlib.sha256()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_OFFICIAL_FETCH_BYTES:
                            raise DemoValidationError(
                                f"Downloaded '{spec.filename}' exceeded the "
                                f"{MAX_OFFICIAL_FETCH_BYTES // (1024 * 1024)} MB safety limit."
                            )
                        digest.update(chunk)
                        fh.write(chunk)
        except requests.RequestException as exc:
            raise DemoValidationError(
                f"Could not reach official CWRU server for '{spec.filename}' ({exc}). "
                "Try again later, upload your own file, or run `bearing-fd download` locally."
            ) from exc

        actual_sha = digest.hexdigest()
        if downloaded != spec.expected_bytes or actual_sha != spec.expected_sha256:
            raise DemoValidationError(
                f"Integrity check failed for '{spec.filename}' "
                f"(size {downloaded} vs {spec.expected_bytes}, SHA-256 mismatch). File discarded."
            )
        validate_mat_decompression_bounds(tmp)
        tmp.replace(dest)
        return spec, dest, False
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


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
            reference_note="Non-monotonic low-RMS 0.014\" fault (~0.094 g, close to Normal; uses embedded RPM).",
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
            "Select a pinned repository model artifact instead."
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


def validate_mat_decompression_bounds(
    path: Path,
    *,
    max_expanded_bytes: int = MAX_MAT_EXPANDED_BYTES,
) -> None:
    """Inspect a MATLAB v5 .mat file and block excessive zlib miCOMPRESSED expansion.

    Also cleanly rejects MAT v7.3 (HDF5) and malformed/truncated headers before calling SciPy.
    """
    raw_size = path.stat().st_size
    if raw_size == 0:
        raise DemoValidationError("Uploaded .mat file is empty.")
    with path.open("rb") as fh:
        header = fh.read(128)
    if header.startswith(HDF5_MAGIC):
        raise DemoValidationError(
            "MATLAB v7.3 (HDF5) .mat files are not supported. Export as MATLAB v5, CSV, or NPY."
        )
    if len(header) < 128:
        raise DataLoadError(
            "Uploaded .mat file is shorter than a valid 128-byte MATLAB v5 header."
        )
    endian_tag = header[126:128]
    if endian_tag == b"IM":
        endian = "<"
    elif endian_tag == b"MI":
        endian = ">"
    else:
        raise DataLoadError(
            "Unrecognized .mat header endian indicator (expected MATLAB v5 file)."
        )
    version = struct.unpack(endian + "H", header[124:126])[0]
    if version != 0x0100:
        raise DataLoadError(
            f"Unsupported .mat version 0x{version:04x} (expected MATLAB v5 0x0100)."
        )

    expanded_total = 0
    with path.open("rb") as fh:
        fh.seek(128)
        while fh.tell() < raw_size:
            tag = fh.read(8)
            if len(tag) < 8:
                raise DemoValidationError("Truncated tag in MATLAB v5 .mat file.")
            dtype_hi, nbytes_or_small = struct.unpack(endian + "II", tag)
            # Small data element format stores byte count in upper 16 bits of first uint32
            upper_len = (dtype_hi >> 16) & 0xFFFF
            if upper_len != 0:
                if upper_len > 4:
                    raise DemoValidationError("Invalid small-data-element tag in .mat file.")
                expanded_total += upper_len
                if expanded_total > max_expanded_bytes:
                    raise DemoValidationError(
                        f"Uploaded .mat expands beyond the {max_expanded_bytes // (1024 * 1024)} MB safety limit."
                    )
                continue

            elem_type = dtype_hi
            elem_bytes = nbytes_or_small
            padded = (elem_bytes + 7) & ~7
            if elem_bytes > raw_size - fh.tell():
                raise DemoValidationError("Corrupted element size in MATLAB v5 .mat file.")

            if elem_type == _MAT_MI_COMPRESSED:
                remaining_budget = max_expanded_bytes - expanded_total
                decompressor = zlib.decompressobj()
                bytes_left = elem_bytes
                while bytes_left > 0:
                    chunk = fh.read(min(65536, bytes_left))
                    if not chunk:
                        raise DemoValidationError("Truncated compressed stream in .mat file.")
                    bytes_left -= len(chunk)
                    try:
                        out = decompressor.decompress(chunk, remaining_budget + 1)
                    except zlib.error as exc:
                        raise DataLoadError(
                            f"Corrupted compressed payload inside .mat file: {exc}"
                        ) from exc
                    expanded_total += len(out)
                    remaining_budget = max_expanded_bytes - expanded_total
                    if remaining_budget < 0:
                        raise DemoValidationError(
                            f"Compressed .mat file exceeds the {max_expanded_bytes // (1024 * 1024)} MB "
                            "decompression safety limit."
                        )
                try:
                    tail = decompressor.flush()
                except zlib.error as exc:
                    raise DemoValidationError(
                        f"Corrupted compressed stream terminator in .mat file: {exc}"
                    ) from exc
                expanded_total += len(tail)
                if expanded_total > max_expanded_bytes:
                    raise DemoValidationError(
                        f"Compressed .mat file exceeds the {max_expanded_bytes // (1024 * 1024)} MB "
                        "decompression safety limit."
                    )
                if padded > elem_bytes:
                    fh.seek(padded - elem_bytes, 1)
            else:
                expanded_total += elem_bytes
                if expanded_total > max_expanded_bytes:
                    raise DemoValidationError(
                        f"Uploaded .mat file exceeds the {max_expanded_bytes // (1024 * 1024)} MB safety limit."
                    )
                fh.seek(padded, 1)


def _preflight_upload_file(path: Path, *, max_samples: int = MAX_SAMPLES) -> None:
    """Apply format-specific memory & expansion safety caps before full array parsing."""
    suffix = path.suffix.lower()
    if suffix == ".mat":
        validate_mat_decompression_bounds(path)
    elif suffix == ".npy":
        try:
            with path.open("rb") as fh:
                major, minor = np.lib.format.read_magic(fh)
                if (major, minor) == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(fh)
                elif (major, minor) == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(fh)
                elif (major, minor) == (3, 0):
                    hlen_bytes = fh.read(4)
                    if len(hlen_bytes) < 4:
                        raise DemoValidationError("Truncated .npy v3.0 header.")
                    hlen = struct.unpack("<I", hlen_bytes)[0]
                    if hlen > 65536:
                        raise DemoValidationError("Excessively large .npy header.")
                    header_dict = ast.literal_eval(fh.read(hlen).decode("utf-8"))
                    shape = tuple(header_dict["shape"])
                    dtype = np.dtype(header_dict["descr"])
                else:
                    raise DemoValidationError(f"Unsupported .npy format version ({major}, {minor}).")
        except DemoValidationError:
            raise
        except Exception as exc:
            raise DemoValidationError(f"Failed to inspect uploaded .npy file: {exc}") from exc
        if getattr(dtype, "hasobject", False):
            raise DemoValidationError("Refusing object-dtype .npy file (pickle deserialization prohibited).")
        total_elems = 1
        for dim in shape:
            total_elems *= int(dim)
            if total_elems > max_samples:
                raise DemoValidationError(
                    f"Uploaded .npy signal exceeds the {max_samples:,}-sample safety limit (shape={shape})."
                )
    elif suffix == ".csv":
        try:
            preview = pd.read_csv(path, nrows=5)
        except Exception as exc:
            raise DemoValidationError(f"Failed to inspect uploaded CSV file: {exc}") from exc
        if preview.shape[1] > MAX_CSV_COLUMNS:
            raise DemoValidationError(
                f"Uploaded CSV has {preview.shape[1]} columns, exceeding the {MAX_CSV_COLUMNS}-column limit."
            )
        # Count data rows quickly without coercing full frame into float64 memory
        row_count = 0
        with path.open("rb") as fh:
            for _ in fh:
                row_count += 1
                if row_count > max_samples + 2:  # header + trailing newline tolerance
                    raise DemoValidationError(
                        f"Uploaded CSV exceeds the {max_samples:,}-sample safety limit."
                    )


def _check_cwru_catalog_guards(
    filename: str,
    input_fs: int,
    target_fs: int,
    requires_geom: bool,
    *,
    is_synthetic: bool = False,
) -> list[str]:
    """Check known CWRU sampling-rate mismatches and NTN OOD warnings."""
    if is_synthetic:
        return [SYNTHETIC_DEMO_WARNING]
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


def _compute_scaler_shift_diagnostics(
    estimator: Any,
    feature_cols: list[str],
    feature_means: pd.Series,
) -> tuple[float | None, list[tuple[str, float, float, float]]]:
    """Inspect fitted StandardScaler inside calibrated Pipeline to quantify OOD |z| shifts."""
    cal_list = getattr(estimator, "calibrated_classifiers_", None)
    if not cal_list:
        return None, []
    inner = getattr(cal_list[0], "estimator", None)
    named_steps = getattr(inner, "named_steps", None)
    if not isinstance(named_steps, dict) or "scaler" not in named_steps:
        return None, []
    scaler = named_steps["scaler"]
    mean_ = getattr(scaler, "mean_", None)
    scale_ = getattr(scaler, "scale_", None)
    if mean_ is None or scale_ is None or len(mean_) != len(feature_cols):
        return None, []
    vals = feature_means.loc[feature_cols].to_numpy(dtype=np.float64)
    safe_scale = np.where(np.asarray(scale_, dtype=np.float64) > 0.0, scale_, 1.0)
    z_scores = (vals - np.asarray(mean_, dtype=np.float64)) / safe_scale
    if not np.all(np.isfinite(z_scores)):
        return None, []
    ranked = sorted(
        zip(feature_cols, z_scores, vals, mean_, strict=True),
        key=lambda t: abs(float(t[1])),
        reverse=True,
    )
    max_z = float(abs(ranked[0][1]))
    top = [(fn, float(zv), float(vv), float(mv)) for fn, zv, vv, mv in ranked[:4]]
    return max_z, top


def explain_synthetic_disagreement(
    *,
    intended_label: str,
    predicted_label: str,
    model_name: str,
    feature_means: pd.Series,
    max_scaler_abs_z: float | None,
    top_z_shifts: list[tuple[str, float, float, float]],
) -> tuple[str | None, tuple[str, ...]]:
    """Build a transparent, data-grounded explanation when a model disagrees with a synthetic demo."""
    if predicted_label == intended_label:
        return None, ()
    details: list[str] = []
    if max_scaler_abs_z is not None and top_z_shifts:
        if model_name == "svm_rbf" and max_scaler_abs_z >= 6.0:
            summary = (
                f"Distribution shift caused RBF kernel collapse (max |z| = {max_scaler_abs_z:.1f} vs CWRU training data). "
                "When features sit far from every support vector, exp(-γ‖x − x_sv‖²) → 0 and SVM falls back "
                "to its constant bias intercept (predicting Ball at ~97.5% on Phase 6E SVM regardless of input)."
            )
        else:
            summary = (
                f"Synthetic-to-CWRU domain shift (max |z| = {max_scaler_abs_z:.1f}): this mathematical waveform "
                f"differs structurally from real CWRU {intended_label} recordings."
            )
        for fn, zv, vv, mv in top_z_shifts[:3]:
            details.append(f"Scaler shift `{fn}`: z = {zv:+.1f} (synthetic {vv:.4g} vs CWRU train mean {mv:.4g})")
    else:
        summary = (
            f"Synthetic-to-CWRU domain shift: this mathematical waveform differs structurally from "
            f"real CWRU {intended_label} recordings (e.g., idealized pulses and white-noise floor vs "
            "real housing transmissibility and load-zone acoustics)."
        )

    ref = REAL_CWRU_CLASS_MEDIANS.get(intended_label)
    if ref is not None:
        for col, fmt, unit in (
            ("rms", ".4f", " g"),
            ("kurtosis", ".2f", ""),
            ("fft_spectral_entropy", ".3f", ""),
            ("fft_dominant_freq_hz", ".0f", " Hz"),
        ):
            if col in feature_means.index and col in ref:
                sv = float(feature_means[col])
                rv = float(ref[col])
                details.append(
                    f"`{col}`: synthetic {sv:{fmt}}{unit} vs real CWRU {intended_label} median {rv:{fmt}}{unit}"
                )
    return summary, tuple(details)


def _run_analysis_on_recording(
    recording: RawRecording,
    model_option: ModelOption,
    *,
    sampling_rate_hz: int,
    sensor_channel: str,
    rpm: float | None,
    geometry: BearingGeometry | None,
    display_name: str,
    input_source: str,
    intended_label: str | None = None,
) -> DemoAnalysisResult:
    """Shared verified inference execution path for files, uploads, and synthetic demos."""
    if recording.signal.size > MAX_SAMPLES:
        raise DemoValidationError(
            f"Recording contains {recording.signal.size:,} samples, exceeding the "
            f"{MAX_SAMPLES:,}-sample limit."
        )

    # Enforce pinned manifest SHA-256 right before deserialization if bundle is pinned.
    if model_option.pinned_model_sha256 is not None and model_option.pinned_meta_sha256 is not None:
        _verify_pinned_files(
            model_path=model_option.model_path,
            meta_path=model_option.meta_path,
            expected_model_sha=model_option.pinned_model_sha256,
            expected_meta_sha=model_option.pinned_meta_sha256,
            expected_model_bytes=model_option.pinned_model_bytes,
            expected_meta_bytes=model_option.pinned_meta_bytes,
        )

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

    shown_name = _sanitize_display_name(display_name)
    warnings_list = _check_cwru_catalog_guards(
        shown_name,
        sampling_rate_hz,
        target_fs,
        canonical_reqs["requires_bearing_geometry"],
        is_synthetic=(input_source == "synthetic_demo"),
    )

    trained_sklearn = str((meta.get("versions") or {}).get("scikit_learn", ""))
    if trained_sklearn and trained_sklearn != sklearn.__version__:
        warnings_list.append(
            f"Runtime scikit-learn ({sklearn.__version__}) differs from training version ({trained_sklearn}); "
            "predictions may differ or fail."
        )

    # Resolve RPM without silent guessing when required
    rpm_used: float | None = None
    rpm_origin = "not_used"
    if rpm is not None:
        if isinstance(rpm, bool) or not np.isfinite(float(rpm)) or not (0.0 < float(rpm) <= MAX_RPM):
            raise DemoValidationError(f"RPM must be finite and in (0, {MAX_RPM:.0f}], got {rpm!r}.")
        rpm_used = float(rpm)
        rpm_origin = "synthetic_spec" if input_source == "synthetic_demo" else "user_input"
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
            conf_str = f"{mean_max_conf:.4f}" if mean_max_conf >= 0.6995 else f"{mean_max_conf:.3f}"
            warnings_list.append(
                f"Low mean window confidence ({conf_str} < 0.70); treat prediction as uncertain or possible OOD."
            )
    else:
        predicted_label = sorted(vote_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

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

    feat_means = feat_stats.set_index("feature")["mean"]
    max_z, top_z = _compute_scaler_shift_diagnostics(bundle.estimator, expected_cols, feat_means)
    disagree_summary: str | None = None
    disagree_details: tuple[str, ...] = ()
    if input_source == "synthetic_demo" and intended_label is not None:
        disagree_summary, disagree_details = explain_synthetic_disagreement(
            intended_label=intended_label,
            predicted_label=predicted_label,
            model_name=model_option.model_name,
            feature_means=feat_means,
            max_scaler_abs_z=max_z,
            top_z_shifts=top_z,
        )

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
        intended_label=intended_label,
        disagreement_explanation=disagree_summary,
        disagreement_details=disagree_details,
        max_scaler_abs_z=max_z,
    )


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
    if (
        isinstance(sampling_rate_hz, bool)
        or not isinstance(sampling_rate_hz, int)
        or not (0 < sampling_rate_hz <= MAX_SAMPLING_RATE_HZ)
    ):
        raise DemoValidationError(
            f"Sampling frequency must be a positive integer <= {MAX_SAMPLING_RATE_HZ} Hz, got {sampling_rate_hz!r}."
        )
    path = Path(input_path)
    if input_source == "user_upload":
        _preflight_upload_file(path)

    recording: RawRecording = load_generic_signal_file(
        path,
        sampling_rate_hz=sampling_rate_hz,
        sensor_channel=sensor_channel,
        csv_column=csv_column or None,
    )
    return _run_analysis_on_recording(
        recording,
        model_option,
        sampling_rate_hz=sampling_rate_hz,
        sensor_channel=sensor_channel,
        rpm=rpm,
        geometry=geometry,
        display_name=display_name or path.name,
        input_source=input_source,
    )


def run_synthetic_demo_analysis(
    demo_id: str,
    model_option: ModelOption,
    *,
    rpm: float | None = None,
    geometry: BearingGeometry | None = None,
) -> DemoAnalysisResult:
    """Run inference on a clearly labeled mathematical synthetic demonstration waveform."""
    spec, signal = generate_synthetic_demo_signal(demo_id)
    recording = RawRecording(
        recording_id=spec.demo_id,
        filename=f"{spec.demo_id}.synthetic",
        filepath=f"<synthetic:{spec.demo_id}>",
        sensor_channel=spec.sensor_channel,
        signal=signal,
        sampling_rate_hz=spec.sampling_rate_hz,
        rpm=spec.rpm,
        rpm_source="synthetic_spec",
        signal_sha256=compute_signal_sha256(signal),
        mat_variable="synthetic_signal",
        condition="SyntheticDemo",
        fault_type="SyntheticDemo",
        bearing_make="Simulated",
        primary_subset=False,
    )
    rpm_use = rpm if rpm is not None else spec.rpm
    geom_use = geometry if geometry is not None else BEARING_GEOMETRY_REGISTRY.get(spec.bearing_model)
    return _run_analysis_on_recording(
        recording,
        model_option,
        sampling_rate_hz=spec.sampling_rate_hz,
        sensor_channel=spec.sensor_channel,
        rpm=rpm_use,
        geometry=geom_use,
        display_name=f"{spec.demo_id} (SYNTHETIC — NOT real CWRU)",
        input_source="synthetic_demo",
        intended_label=spec.intended_class,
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
    safe_name = _sanitize_display_name(filename)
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
        "is_synthetic_input": (result.input_source == "synthetic_demo"),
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
            "manifest_id": result.model_option.manifest_id,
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
            "intended_synthetic_label": result.intended_label,
            "mean_probabilities": result.mean_probabilities,
            "window_count": result.window_count,
            "rejected_window_count": result.rejected_window_count,
            "window_vote_counts": result.window_vote_counts,
            "max_scaler_abs_z": round(result.max_scaler_abs_z, 3) if result.max_scaler_abs_z is not None else None,
            "disagreement_explanation": result.disagreement_explanation,
            "disagreement_details": list(result.disagreement_details),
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
    ]
    if result.input_source == "synthetic_demo":
        lines.extend([f"> **{SYNTHETIC_DEMO_WARNING}**", ""])
    lines.extend(
        [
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
    )
    if result.disagreement_explanation:
        lines.extend(
            [
                "## Why the Model Disagreed with the Synthetic Pattern",
                result.disagreement_explanation,
                "",
            ]
        )
        for item in result.disagreement_details:
            lines.append(f"- {item}")
        lines.append("")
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
