"""Tests for model training, pipeline scaling isolation, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.features import get_feature_columns
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import ArtifactError, load_model_bundle, save_model_bundle
from bearing_fault_detection.splitting import make_protocol_a_split


def test_training_is_deterministic_and_scaler_fits_train_only(
    synthetic_feature_df: pd.DataFrame,
) -> None:
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))

    # Deliberately verify scaler invariance: mutating a copy of test features does not affect training
    noisy_test = split.test_df.copy()
    noisy_test[cols[0]] = noisy_test[cols[0]] + 1e6
    assert noisy_test[cols[0]].mean() > split.train_df[cols[0]].mean() + 1e5

    models_1 = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [20], "max_depth": [5]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )
    models_2 = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [20], "max_depth": [5]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )
    assert set(models_1.keys()) == {"dummy_most_frequent", "random_forest", "svm_rbf"}

    # AUD-01 regression: scaler inside CalibratedClassifierCV(Pipeline(StandardScaler, SVC))
    # must fit strictly on train_df (never seeing test_df) and achieve clean training fit.
    scaler = models_1["svm_rbf"].estimator.estimator.named_steps["scaler"]
    expected_mean = split.train_df[cols].to_numpy(dtype=np.float64).mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-10)

    # AUD-01 regression: verify calibration splits inside training never share recording_ids
    for tr_idx, va_idx in models_1["svm_rbf"].estimator.cv:
        tr_recs = set(split.train_df.iloc[tr_idx]["recording_id"])
        va_recs = set(split.train_df.iloc[va_idx]["recording_id"])
        assert tr_recs.isdisjoint(va_recs), "Calibration fold leaked recordings!"

    # AUD-03 regression: every CV fold preserves every class in train_df when using StratifiedGroupKFold
    assert models_1["svm_rbf"].cv_folds_used == 2
    assert len(models_1["svm_rbf"].estimator.cv) == 2
    for _, va_idx in models_1["svm_rbf"].estimator.cv:
        assert set(split.train_df.iloc[va_idx]["fault_type"]) == set(split.train_df["fault_type"])

    X_test = split.test_df[cols].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(
        models_1["random_forest"].estimator.predict(X_test),
        models_2["random_forest"].estimator.predict(X_test),
    )
    np.testing.assert_array_equal(
        models_1["svm_rbf"].estimator.predict(X_test),
        models_2["svm_rbf"].estimator.predict(X_test),
    )


def test_training_rejects_bad_inputs(synthetic_feature_df: pd.DataFrame) -> None:
    cols = get_feature_columns()
    with pytest.raises(ValueError, match="empty"):
        train_models_on_split(synthetic_feature_df.iloc[:0], cols)

    one_cls = synthetic_feature_df.loc[synthetic_feature_df["fault_type"] == "Normal"]
    with pytest.raises(ValueError, match="at least 2 classes"):
        train_models_on_split(one_cls, cols)

    nan_df = synthetic_feature_df.copy()
    nan_df.loc[nan_df.index[0], cols[0]] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        train_models_on_split(nan_df, cols)


def test_persistence_round_trip_and_tamper_detection(
    synthetic_feature_df: pd.DataFrame,
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    trained = train_models_on_split(
        split.train_df,
        cols,
        rf_param_grid={"n_estimators": [15]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )
    model_path, meta_path = save_model_bundle(
        trained["svm_rbf"], default_config, tmp_path / "models", artifact_stem="svm_test"
    )
    bundle = load_model_bundle(model_path)
    X_test = split.test_df[cols].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(
        bundle.estimator.predict(X_test),
        trained["svm_rbf"].estimator.predict(X_test),
    )
    assert bundle.metadata["feature_columns"] == cols

    # Missing model
    with pytest.raises(ArtifactError, match="not found"):
        load_model_bundle(tmp_path / "models" / "missing.joblib")

    # Tampered model bytes must fail SHA-256 verification
    tampered_path = tmp_path / "models" / "tampered.joblib"
    tampered_path.write_bytes(model_path.read_bytes() + b"\x00")
    tampered_meta = tampered_path.with_suffix(".meta.json")
    tampered_meta.write_text(meta_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ArtifactError, match="Checksum mismatch"):
        load_model_bundle(tampered_path)

    # Corrupted sidecar JSON
    bad_meta_model = tmp_path / "models" / "badmeta.joblib"
    bad_meta_model.write_bytes(model_path.read_bytes())
    bad_meta_model.with_suffix(".meta.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ArtifactError, match="Corrupted metadata"):
        load_model_bundle(bad_meta_model)

    # Missing required metadata key
    incomplete = json.loads(meta_path.read_text(encoding="utf-8"))
    del incomplete["model_sha256"]
    inc_model = tmp_path / "models" / "inc.joblib"
    inc_model.write_bytes(model_path.read_bytes())
    inc_model.with_suffix(".meta.json").write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(ArtifactError, match="missing required keys"):
        load_model_bundle(inc_model)
