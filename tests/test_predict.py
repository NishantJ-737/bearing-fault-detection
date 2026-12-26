"""Tests for end-to-end prediction pipeline and schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.features import get_feature_columns
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import ArtifactError, save_model_bundle
from bearing_fault_detection.predict import predict_recording, validate_feature_schema
from bearing_fault_detection.splitting import make_protocol_a_split
from tests.conftest import make_recording, make_synthetic_mat


def test_predict_mat_csv_npy_and_resample(
    synthetic_feature_df: pd.DataFrame,
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    trained = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [20]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )
    model_path, meta_path = save_model_bundle(
        trained["random_forest"], default_config, tmp_path / "models", artifact_stem="rf_pred"
    )

    # .mat prediction
    rec_ir = make_recording("IR_NEW", "InnerRace", fault_diameter_in=0.014, motor_load_hp=2, n_samples=6144, seed=99)
    mat_path = make_synthetic_mat(tmp_path / "dir with spaces" / "new_ir.mat", rec_ir.signal, prefix="X900")
    pred_mat = predict_recording(mat_path, model_path, sampling_rate_hz=12000)
    assert pred_mat.predicted_label in set(default_config.models.classes)
    assert pred_mat.window_count >= 1
    assert pred_mat.mean_probabilities is not None
    assert sum(pred_mat.mean_probabilities.values()) == pytest.approx(1.0, abs=0.01)

    # .csv prediction
    csv_path = tmp_path / "new_sig.csv"
    pd.DataFrame({"signal": rec_ir.signal}).to_csv(csv_path, index=False)
    pred_csv = predict_recording(csv_path, model_path, sampling_rate_hz=12000)
    assert pred_csv.predicted_label == pred_mat.predicted_label

    # .npy prediction at 48 kHz (tests resampling path inside predict)
    rec_48k = make_recording("N_48K", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=16384, fs=48000, seed=5)
    npy_path = tmp_path / "norm_48k.npy"
    np.save(str(npy_path), rec_48k.signal)
    pred_npy = predict_recording(npy_path, model_path, sampling_rate_hz=48000)
    assert pred_npy.resampled is True
    assert pred_npy.target_sampling_rate_hz == 12000

    # AUD-05 regression: omitting sampling_rate_hz on a known 48 kHz CWRU filename must raise
    cwru_norm = make_synthetic_mat(tmp_path / "100.mat", rec_48k.signal, prefix="X100")
    with pytest.raises(ValueError, match="48000 Hz"):
        predict_recording(cwru_norm, model_path, sampling_rate_hz=None)

    # Schema mismatch detection
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with pytest.raises(ArtifactError, match="count mismatch"):
        validate_feature_schema(meta["feature_columns"], meta["feature_columns"][:-1])
    swapped = list(meta["feature_columns"])
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ArtifactError, match="ordering mismatch"):
        validate_feature_schema(meta["feature_columns"], swapped)
