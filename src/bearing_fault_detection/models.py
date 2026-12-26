"""Model definitions and group-aware, training-only hyperparameter tuning."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """Wrapper holding a fitted estimator plus training provenance metadata."""

    model_name: str
    estimator: Any
    classes: tuple[str, ...]
    feature_columns: tuple[str, ...]
    best_params: dict[str, Any]
    cv_score_f1_macro: float | None
    cv_folds_used: int
    train_time_sec: float
    train_samples: int
    train_recordings: int


def build_base_estimators(
    random_seed: int = 42,
) -> dict[str, Any]:
    """Return un-fitted baseline, Random Forest, and scaled SVM pipeline estimators."""
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_seed,
            class_weight="balanced",
            n_jobs=1,
        ),
        "svm_rbf": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
    }


def _prefix_grid(grid: dict[str, list[Any]], prefix: str) -> dict[str, list[Any]]:
    return {f"{prefix}{k}": v for k, v in grid.items()}


def _compute_safe_group_cv_splits(groups: np.ndarray, requested_folds: int) -> int:
    unique_groups = int(len(np.unique(groups)))
    if unique_groups < 2:
        raise ValueError(
            f"Group-aware CV requires at least 2 distinct recording groups, got {unique_groups}."
        )
    if requested_folds > unique_groups:
        logger.warning(
            "Requested cv_folds=%d exceeds unique training groups=%d; clamping to %d.",
            requested_folds,
            unique_groups,
            unique_groups,
        )
        return unique_groups
    return requested_folds


def train_models_on_split(
    train_df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    *,
    classes: tuple[str, ...] = ("Normal", "InnerRace", "Ball", "OuterRace"),
    rf_param_grid: dict[str, list[Any]] | None = None,
    svm_param_grid: dict[str, list[Any]] | None = None,
    cv_folds: int = 3,
    random_seed: int = 42,
    use_group_cv: bool = True,
) -> dict[str, TrainedModel]:
    """Fit Dummy baseline, Random Forest, and scaled RBF SVM strictly on train_df.

    When use_group_cv=True (default for Protocols A & B), hyperparameter selection uses
    GroupKFold grouped by recording_id so windows from one file never span CV folds.
    """
    if train_df.empty:
        raise ValueError("train_df cannot be empty.")

    X_train = train_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X_train)):
        raise ValueError("Training feature matrix contains NaN or Inf values.")

    y_train = train_df["fault_type"].astype(str).to_numpy()
    groups = train_df["recording_id"].astype(str).to_numpy()
    present_classes = set(y_train.tolist())
    if len(present_classes) < 2:
        raise ValueError(f"Training data must contain at least 2 classes, got {sorted(present_classes)}.")

    unique_recs = int(len(np.unique(groups)))
    base_estimators = build_base_estimators(random_seed=random_seed)
    results: dict[str, TrainedModel] = {}

    # 1. Simple Baseline
    t0 = time.perf_counter()
    dummy = base_estimators["dummy_most_frequent"]
    dummy.fit(X_train, y_train)
    results["dummy_most_frequent"] = TrainedModel(
        model_name="dummy_most_frequent",
        estimator=dummy,
        classes=tuple(c for c in classes if c in present_classes),
        feature_columns=tuple(feature_columns),
        best_params={"strategy": "most_frequent"},
        cv_score_f1_macro=None,
        cv_folds_used=0,
        train_time_sec=time.perf_counter() - t0,
        train_samples=int(len(train_df)),
        train_recordings=unique_recs,
    )

    default_rf_grid = rf_param_grid or {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2],
    }
    default_svm_grid = svm_param_grid or {
        "C": [0.5, 1.0, 10.0, 50.0],
        "gamma": ["scale", "auto"],
        "kernel": ["rbf"],
    }

    if use_group_cv and unique_recs >= 2:
        # StratifiedGroupKFold preserves all classes (including rare Normal recordings)
        # across folds while keeping every recording strictly inside one fold.
        actual_folds = _compute_safe_group_cv_splits(groups, cv_folds)
        cv_obj: Any = StratifiedGroupKFold(n_splits=actual_folds)
        cv_groups: np.ndarray | None = groups
    else:
        actual_folds = 3
        cv_obj = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_seed)
        cv_groups = None

    # 2. Random Forest
    t0 = time.perf_counter()
    rf_search = GridSearchCV(
        estimator=base_estimators["random_forest"],
        param_grid=default_rf_grid,
        scoring="f1_macro",
        cv=cv_obj,
        n_jobs=1,
        refit=True,
    )
    rf_search.fit(X_train, y_train, groups=cv_groups)
    results["random_forest"] = TrainedModel(
        model_name="random_forest",
        estimator=rf_search.best_estimator_,
        classes=tuple(rf_search.best_estimator_.classes_),
        feature_columns=tuple(feature_columns),
        best_params=dict(rf_search.best_params_),
        cv_score_f1_macro=float(rf_search.best_score_),
        cv_folds_used=actual_folds,
        train_time_sec=time.perf_counter() - t0,
        train_samples=int(len(train_df)),
        train_recordings=unique_recs,
    )

    # 3. SVM (StandardScaler + RBF SVC Pipeline, then group-aware Platt calibration)
    t0 = time.perf_counter()
    svm_search = GridSearchCV(
        estimator=base_estimators["svm_rbf"],
        param_grid=_prefix_grid(default_svm_grid, "svc__"),
        scoring="f1_macro",
        cv=cv_obj,
        n_jobs=1,
        refit=True,
    )
    svm_search.fit(X_train, y_train, groups=cv_groups)
    # Build explicit calibration folds matching the outer CV grouping discipline so
    # overlapping windows from one recording never leak across calibration folds.
    cal_splits = (
        list(StratifiedGroupKFold(n_splits=actual_folds).split(X_train, y_train, groups))
        if use_group_cv and unique_recs >= 2
        else list(
            StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_seed).split(
                X_train, y_train
            )
        )
    )
    calibrated_svm = CalibratedClassifierCV(
        estimator=svm_search.best_estimator_,
        cv=cal_splits,
        ensemble=False,
    )
    calibrated_svm.fit(X_train, y_train)
    results["svm_rbf"] = TrainedModel(
        model_name="svm_rbf",
        estimator=calibrated_svm,
        classes=tuple(calibrated_svm.classes_),
        feature_columns=tuple(feature_columns),
        best_params=dict(svm_search.best_params_),
        cv_score_f1_macro=float(svm_search.best_score_),
        cv_folds_used=actual_folds,
        train_time_sec=time.perf_counter() - t0,
        train_samples=int(len(train_df)),
        train_recordings=unique_recs,
    )

    return results
