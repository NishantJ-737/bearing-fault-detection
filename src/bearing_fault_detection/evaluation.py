"""Window-level and recording-level evaluation metrics plus error analysis."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from bearing_fault_detection.models import TrainedModel


@dataclass
class EvaluationResult:
    """Comprehensive evaluation results for one model on one split."""

    split_name: str
    protocol: str
    model_name: str
    leaky_diagnostic: bool
    held_out_fault_diameter_in: float | None
    classes: list[str]
    best_params: dict[str, Any]
    cv_score_f1_macro: float | None
    train_time_sec: float
    inference_time_sec: float
    window_metrics: dict[str, Any]
    recording_metrics: dict[str, Any]
    confusion_matrix_window: list[list[int]]
    confusion_matrix_recording: list[list[int]]
    train_accuracy: float
    train_macro_f1: float
    misclassified_recordings: list[dict[str, Any]]
    feature_importances: dict[str, float] | None = None
    recording_majority_vote_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to JSON-compatible dictionary."""
        return {
            "split_name": self.split_name,
            "protocol": self.protocol,
            "model_name": self.model_name,
            "leaky_diagnostic": self.leaky_diagnostic,
            "held_out_fault_diameter_in": self.held_out_fault_diameter_in,
            "classes": self.classes,
            "best_params": self.best_params,
            "cv_score_f1_macro": self.cv_score_f1_macro,
            "train_time_sec": round(self.train_time_sec, 6),
            "inference_time_sec": round(self.inference_time_sec, 6),
            "train_accuracy": round(self.train_accuracy, 6),
            "train_macro_f1": round(self.train_macro_f1, 6),
            "window_metrics": self.window_metrics,
            "recording_metrics": self.recording_metrics,
            "recording_majority_vote_metrics": self.recording_majority_vote_metrics,
            "confusion_matrix_window": self.confusion_matrix_window,
            "confusion_matrix_recording": self.confusion_matrix_recording,
            "misclassified_recordings": self.misclassified_recordings,
            "feature_importances": self.feature_importances,
        }


def wilson_95_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute approximate Wilson score binomial 95% CI (not an exact interval)."""
    if total <= 0:
        return [0.0, 0.0]
    p = float(successes) / float(total)
    denom = 1.0 + (z * z) / float(total)
    center = (p + (z * z) / (2.0 * float(total))) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(total))) / float(total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
) -> tuple[dict[str, Any], list[list[int]]]:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in classes
    }
    correct_n = int(np.sum(y_true == y_pred))
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "accuracy_wilson_95_ci": wilson_95_ci(correct_n, int(len(y_true))),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
            4,
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
            4,
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
            4,
        ),
        "support": int(len(y_true)),
        "per_class": per_class,
    }
    return metrics, [[int(v) for v in row] for row in cm.tolist()]


def _aggregate_recording_prediction(
    preds: list[str],
    probs: np.ndarray | None,
    estimator_classes: list[str],
    *,
    mode: str = "mean_proba",
) -> str:
    """Aggregate window predictions per recording via mean probability or discrete vote."""
    if mode == "mean_proba" and probs is not None and probs.size > 0:
        mean_prob = probs.mean(axis=0)
        return str(estimator_classes[int(np.argmax(mean_prob))])
    counts = Counter(preds)
    # Deterministic alphabetical tie-breaker
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def evaluate_trained_model(
    trained: TrainedModel,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    split_name: str,
    protocol: str,
    classes: tuple[str, ...] = ("Normal", "InnerRace", "Ball", "OuterRace"),
    leaky_diagnostic: bool = False,
    held_out_fault_diameter_in: float | None = None,
) -> EvaluationResult:
    """Evaluate a fitted model on training (overfit check) and held-out test partitions."""
    cls_list = list(classes)
    cols = list(trained.feature_columns)

    X_train = train_df.loc[:, cols].to_numpy(dtype=np.float64)
    y_train = train_df["fault_type"].astype(str).to_numpy()
    y_train_pred = trained.estimator.predict(X_train)
    train_acc = float(accuracy_score(y_train, y_train_pred))
    train_f1 = float(f1_score(y_train, y_train_pred, labels=cls_list, average="macro", zero_division=0))

    test_reset = test_df.reset_index(drop=True)
    X_test = test_reset.loc[:, cols].to_numpy(dtype=np.float64)
    y_test = test_reset["fault_type"].astype(str).to_numpy()

    t0 = time.perf_counter()
    y_pred = trained.estimator.predict(X_test)
    probs: np.ndarray | None = None
    if hasattr(trained.estimator, "predict_proba"):
        probs = np.asarray(trained.estimator.predict_proba(X_test), dtype=np.float64)
    infer_time = time.perf_counter() - t0

    est_classes = [str(c) for c in getattr(trained.estimator, "classes_", cls_list)]
    win_metrics, win_cm = _compute_classification_metrics(y_test, y_pred, cls_list)

    # Recording-level aggregation (track both mean_proba and discrete majority_vote)
    rec_true: list[str] = []
    rec_pred: list[str] = []
    rec_pred_vote: list[str] = []
    misclassified: list[dict[str, Any]] = []
    for rec_id, grp in test_reset.groupby("recording_id", sort=True):
        idxs = grp.index.to_numpy()
        true_labels = sorted(set(grp["fault_type"].astype(str)))
        true_label = true_labels[0]
        preds_rec = [str(y_pred[i]) for i in idxs]
        probs_rec = probs[idxs] if probs is not None else None
        agg_pred = _aggregate_recording_prediction(preds_rec, probs_rec, est_classes, mode="mean_proba")
        vote_pred = _aggregate_recording_prediction(preds_rec, None, est_classes, mode="majority_vote")
        rec_true.append(true_label)
        rec_pred.append(agg_pred)
        rec_pred_vote.append(vote_pred)
        if agg_pred != true_label:
            diam_val = grp["fault_diameter_in"].iloc[0]
            load_val = grp["motor_load_hp"].iloc[0]
            misclassified.append(
                {
                    "recording_id": str(rec_id),
                    "true_label": true_label,
                    "predicted_label": agg_pred,
                    "majority_vote_label": vote_pred,
                    "fault_diameter_in": None if pd.isna(diam_val) else float(diam_val),
                    "motor_load_hp": None if pd.isna(load_val) else int(load_val),
                    "window_vote_counts": dict(sorted(Counter(preds_rec).items())),
                    "window_count": int(len(idxs)),
                }
            )

    rec_metrics, rec_cm = _compute_classification_metrics(
        np.array(rec_true, dtype=object),
        np.array(rec_pred, dtype=object),
        cls_list,
    )
    rec_vote_metrics, _ = _compute_classification_metrics(
        np.array(rec_true, dtype=object),
        np.array(rec_pred_vote, dtype=object),
        cls_list,
    )

    importances: dict[str, float] | None = None
    if hasattr(trained.estimator, "feature_importances_"):
        raw_imp = np.asarray(trained.estimator.feature_importances_, dtype=np.float64)
        importances = {
            col: round(float(val), 6)
            for col, val in sorted(zip(cols, raw_imp, strict=True), key=lambda kv: -kv[1])
        }

    return EvaluationResult(
        split_name=split_name,
        protocol=protocol,
        model_name=trained.model_name,
        leaky_diagnostic=leaky_diagnostic,
        held_out_fault_diameter_in=held_out_fault_diameter_in,
        classes=cls_list,
        best_params=trained.best_params,
        cv_score_f1_macro=trained.cv_score_f1_macro,
        train_time_sec=trained.train_time_sec,
        inference_time_sec=infer_time,
        window_metrics=win_metrics,
        recording_metrics=rec_metrics,
        confusion_matrix_window=win_cm,
        confusion_matrix_recording=rec_cm,
        train_accuracy=train_acc,
        train_macro_f1=train_f1,
        misclassified_recordings=misclassified,
        feature_importances=importances,
        recording_majority_vote_metrics=rec_vote_metrics,
    )
