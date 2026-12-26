"""Safe model artifact persistence with schema metadata and SHA-256 verification.

SECURITY NOTE: joblib uses Python pickle internally. Only load model artifacts that you
created or received from a trusted source. SHA-256 verification against the adjacent
.meta.json sidecar detects accidental corruption or unexpected single-file modification;
it does NOT provide cryptographic authenticity if an attacker can replace BOTH files.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import scipy
import sklearn

from bearing_fault_detection import __version__
from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.models import TrainedModel


class ArtifactError(ValueError):
    """Raised when saving, verifying, or loading a model bundle fails."""


@dataclass(frozen=True)
class ModelBundle:
    """Loaded model estimator paired with its verified training metadata."""

    estimator: Any
    metadata: dict[str, Any]
    model_path: Path
    meta_path: Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_bundle(
    trained: TrainedModel,
    config: ProjectConfig,
    output_dir: Path,
    *,
    artifact_stem: str | None = None,
    protocol_name: str = "unspecified",
    phase6_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Persist a TrainedModel and its companion JSON schema/checksum metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or f"{trained.model_name}"
    model_path = output_dir / f"{stem}.joblib"
    meta_path = output_dir / f"{stem}.meta.json"

    tmp_model = model_path.with_suffix(".joblib.tmp")
    try:
        joblib.dump(trained.estimator, tmp_model, compress=3)
        tmp_model.replace(model_path)
    except Exception as exc:
        if tmp_model.exists():
            tmp_model.unlink(missing_ok=True)
        raise ArtifactError(f"Failed to serialize model '{stem}': {exc}") from exc

    schema_ver = 2 if phase6_metadata is not None else 1
    features_block: dict[str, Any] = {
        "fft_window": config.features.fft_window,
        "kurtosis_fisher": config.features.kurtosis_fisher,
        "kurtosis_bias": config.features.kurtosis_bias,
        "include_mean": config.features.include_mean,
        "frequency_bands_hz": [
            [float(lo), float(hi)] for lo, hi in config.features.frequency_bands_hz
        ],
    }
    if phase6_metadata is not None:
        features_block.update(phase6_metadata)

    metadata: dict[str, Any] = {
        "schema_version": schema_ver,
        "package_version": __version__,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_name": protocol_name,
        "model_name": trained.model_name,
        "classes": list(trained.classes),
        "feature_columns": list(trained.feature_columns),
        "best_params": trained.best_params,
        "cv_score_f1_macro": trained.cv_score_f1_macro,
        "cv_folds_used": trained.cv_folds_used,
        "train_samples": trained.train_samples,
        "train_recordings": trained.train_recordings,
        "target_sampling_rate_hz": config.dataset.target_sampling_rate_hz,
        "preprocessing": {
            "window_length": config.preprocessing.window_length,
            "overlap": config.preprocessing.overlap,
            "nan_policy": config.preprocessing.nan_policy,
            "drop_dc_offset": config.preprocessing.drop_dc_offset,
            "allow_resampling": config.preprocessing.allow_resampling,
            "lowpass_cutoff_hz": config.preprocessing.lowpass_cutoff_hz,
        },
        "features": features_block,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "model_filename": model_path.name,
        "model_sha256": _sha256_file(model_path),
    }

    tmp_meta = meta_path.with_suffix(".meta.json.tmp")
    tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return model_path, meta_path


def load_model_bundle(model_path: str | Path, *, verify_checksum: bool = True) -> ModelBundle:
    """Verify metadata sidecar and checksum, then load a trusted model artifact."""
    mpath = Path(model_path)
    if not mpath.exists():
        raise ArtifactError(f"Model artifact not found: {mpath}")
    if mpath.stat().st_size == 0:
        raise ArtifactError(f"Model artifact is empty: {mpath}")

    meta_path = mpath.with_suffix(".meta.json")
    if not meta_path.exists():
        raise ArtifactError(
            f"Missing metadata sidecar '{meta_path.name}' required for schema/integrity verification."
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Corrupted metadata sidecar '{meta_path}': {exc}") from exc

    required_keys = {
        "schema_version",
        "classes",
        "feature_columns",
        "target_sampling_rate_hz",
        "preprocessing",
        "features",
        "model_sha256",
    }
    missing = sorted(required_keys - set(metadata.keys()))
    if missing:
        raise ArtifactError(f"Metadata sidecar '{meta_path}' missing required keys: {missing}")

    schema_ver = metadata.get("schema_version")
    if isinstance(schema_ver, bool) or schema_ver not in (1, 2):
        raise ArtifactError(
            f"Unsupported artifact schema_version {schema_ver!r}; expected integer 1 or 2."
        )
    if "model_filename" in metadata and str(metadata["model_filename"]) != mpath.name:
        import logging

        logging.getLogger(__name__).warning(
            "Artifact file '%s' differs from recorded model_filename '%s'; relying on SHA-256 verification.",
            mpath.name,
            metadata["model_filename"],
        )
    feat_cols_raw = metadata.get("feature_columns")
    if (
        not isinstance(feat_cols_raw, list)
        or not feat_cols_raw
        or not all(isinstance(c, str) and c.strip() for c in feat_cols_raw)
        or len({c.strip().lower() for c in feat_cols_raw}) != len(feat_cols_raw)
    ):
        raise ArtifactError(
            f"Invalid or duplicate feature_columns in metadata sidecar '{meta_path}'."
        )
    target_fs = metadata.get("target_sampling_rate_hz")
    if isinstance(target_fs, bool) or not isinstance(target_fs, int) or target_fs <= 0:
        raise ArtifactError(
            f"Invalid target_sampling_rate_hz {target_fs!r} in '{meta_path}'."
        )

    if verify_checksum:
        actual_sha = _sha256_file(mpath)
        expected_sha = str(metadata["model_sha256"])
        if actual_sha != expected_sha:
            raise ArtifactError(
                f"Checksum mismatch for '{mpath.name}': expected {expected_sha}, got {actual_sha}. "
                "Artifact may be corrupted or modified."
            )

    try:
        estimator = joblib.load(mpath)
    except Exception as exc:
        raise ArtifactError(f"Failed to deserialize model artifact '{mpath}': {exc}") from exc

    if not hasattr(estimator, "predict"):
        raise ArtifactError(f"Loaded object from '{mpath}' does not implement predict().")

    # Cross-validate sidecar metadata against the deserialized estimator
    est_classes = getattr(estimator, "classes_", None)
    if est_classes is not None:
        meta_classes = [str(c) for c in metadata["classes"]]
        actual_classes = [str(c) for c in est_classes]
        if meta_classes != actual_classes:
            raise ArtifactError(
                f"Metadata classes {meta_classes} do not match estimator.classes_ {actual_classes}."
            )
    n_features = getattr(estimator, "n_features_in_", None)
    if n_features is not None and len(metadata["feature_columns"]) != int(n_features):
        raise ArtifactError(
            f"Metadata feature_columns count ({len(metadata['feature_columns'])}) "
            f"does not match estimator.n_features_in_ ({int(n_features)})."
        )

    return ModelBundle(
        estimator=estimator,
        metadata=metadata,
        model_path=mpath,
        meta_path=meta_path,
    )
