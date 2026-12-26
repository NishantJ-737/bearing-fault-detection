"""Controlled Phase 6 ablation, robustness, perturbation, calibration, and FE-transfer suite.

All outputs are written strictly to reports/phase6/ and artifacts/phase6/ so the preserved
v1 baseline (baselines/v1_baseline/ and original reports/) is never overwritten.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from bearing_fault_detection.config import ProjectConfig, load_config
from bearing_fault_detection.cwru_catalog import (
    BASE_URL,
    LOAD_TO_APPROX_RPM,
    CatalogEntry,
    build_cwru_catalog,
)
from bearing_fault_detection.envelope import (
    EnvelopeConfig,
    compute_analytic_envelope,
    compute_spectral_kurtosis_profile,
    select_resonance_band_from_training,
)
from bearing_fault_detection.evaluation import evaluate_trained_model
from bearing_fault_detection.features import FeatureConfig, compute_single_sided_spectrum
from bearing_fault_detection.models import TrainedModel, _compute_safe_group_cv_splits
from bearing_fault_detection.persistence import save_model_bundle
from bearing_fault_detection.phase6_features import (
    extract_phase6_features_table,
    feature_set_requirements,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import (
    compute_characteristic_frequencies,
    resolve_bearing_geometry,
)
from bearing_fault_detection.preprocessing import SignalWindow, resample_signal, segment_recording
from bearing_fault_detection.splitting import (
    DataSplit,
    make_protocol_a_split,
    make_protocol_b_splits,
    verify_split_leakage,
)
from bearing_fault_detection.validation import validate_dataset

logger = logging.getLogger(__name__)


def build_cwru_fe_catalog(
    *,
    normal_fs_hz: int = 48000,
    fault_fs_hz: int = 12000,
) -> tuple[list[CatalogEntry], list[CatalogEntry]]:
    """Return (normal_entries_in_raw, fault_entries_in_raw_fe) for CWRU 12k Fan-End SKF 6203-2RS."""
    normal_entries: list[CatalogEntry] = []
    for load_hp, file_num in [(0, 97), (1, 98), (2, 99), (3, 100)]:
        fn = f"{file_num}.mat"
        normal_entries.append(
            CatalogEntry(
                recording_id=f"FE_Normal_{load_hp}",
                filename=fn,
                url=f"{BASE_URL}/{fn}",
                condition="Normal",
                fault_type="Normal",
                fault_diameter_in=None,
                fault_depth_in=None,
                motor_load_hp=load_hp,
                approx_rpm=LOAD_TO_APPROX_RPM[load_hp],
                documented_sampling_rate_hz=normal_fs_hz,
                sensor_subset="Normal_Baseline_FE",
                outer_race_pos=None,
                bearing_make="SKF_6203_FE",
                primary_subset=True,
                notes="Fan-End channel from 48 kHz Normal baseline file.",
            )
        )

    fe_specs: list[tuple[float, str, str | None, list[tuple[int, int]]]] = [
        # Verified directly from https://engineering.case.edu/bearingdatacenter/12k-fan-end-bearing-fault-data
        (0.007, "InnerRace", None, [(0, 278), (1, 279), (2, 280), (3, 281)]),
        (0.007, "Ball", None, [(0, 282), (1, 283), (2, 284), (3, 285)]),
        (0.007, "OuterRace", "@6:00", [(0, 294), (1, 295), (2, 296), (3, 297)]),
        (0.014, "InnerRace", None, [(0, 274), (1, 275), (2, 276), (3, 277)]),
        (0.014, "Ball", None, [(0, 286), (1, 287), (2, 288), (3, 289)]),
        (0.014, "OuterRace", "@6:00", [(0, 313)]),
        (0.021, "InnerRace", None, [(0, 270), (1, 271), (2, 272), (3, 273)]),
        (0.021, "Ball", None, [(0, 290), (1, 291), (2, 292), (3, 293)]),
        (0.021, "OuterRace", "@6:00", [(0, 315)]),
    ]
    fault_entries: list[CatalogEntry] = []
    for diam, ftype, pos, pairs in fe_specs:
        mil = int(round(diam * 1000))
        short = {"InnerRace": "IR", "Ball": "B", "OuterRace": "OR"}[ftype]
        pos_tag = pos.replace(":00", "") if pos else ""
        for load_hp, fnum in pairs:
            fn = f"{fnum}.mat"
            fault_entries.append(
                CatalogEntry(
                    recording_id=f"FE_{short}{mil:03d}{pos_tag}_{load_hp}",
                    filename=fn,
                    url=f"{BASE_URL}/{fn}",
                    condition="Faulty",
                    fault_type=ftype,
                    fault_diameter_in=diam,
                    fault_depth_in=0.011,
                    motor_load_hp=load_hp,
                    approx_rpm=LOAD_TO_APPROX_RPM[load_hp],
                    documented_sampling_rate_hz=fault_fs_hz,
                    sensor_subset="12k_FE_Fault",
                    outer_race_pos=pos,
                    bearing_make="SKF_6203_FE",
                    primary_subset=True,
                    notes="Fan-End SKF 6203-2RS JEM bearing (same rig, different bearing model).",
                )
            )
    return normal_entries, fault_entries


def compute_recording_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Compute sample weights giving every class and every recording inside a class equal total mass."""
    y = df["fault_type"].astype(str).to_numpy()
    recs = df["recording_id"].astype(str).to_numpy()
    classes = sorted(set(y.tolist()))
    n_total = float(len(y))
    n_classes = float(len(classes))

    recs_per_class: dict[str, int] = {}
    for cls in classes:
        recs_per_class[cls] = int(len(set(recs[y == cls].tolist())))
    win_per_rec = Counter(recs.tolist())

    weights = np.empty(len(y), dtype=np.float64)
    for i, (cls, rid) in enumerate(zip(y, recs, strict=True)):
        weights[i] = n_total / (n_classes * float(recs_per_class[cls]) * float(win_per_rec[rid]))
    return weights


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute multiclass Brier score, log-loss, and top-label Expected Calibration Error (ECE)."""
    y_str = np.asarray(y_true, dtype=str)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_str], dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-15, 1.0)
    p = p / p.sum(axis=1, keepdims=True)

    # Multiclass Brier score: mean sum_k (p_ik - y_ik)^2
    y_onehot = np.zeros_like(p)
    y_onehot[np.arange(len(y_idx)), y_idx] = 1.0
    brier = float(np.mean(np.sum((p - y_onehot) ** 2, axis=1)))
    ll = float(log_loss(y_idx, p, labels=list(range(len(classes)))))

    # Multiclass ECE (confidence = max_k p_ik, correctness = argmax == y)
    conf = np.max(p, axis=1)
    pred_idx = np.argmax(p, axis=1)
    correct = (pred_idx == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_idx))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return {
        "brier_multiclass": round(brier, 5),
        "log_loss": round(ll, 5),
        "ece_10bin": round(ece, 5),
    }


def evaluate_abstention_curve(
    y_true: np.ndarray,
    probs_id: np.ndarray,
    classes: list[str],
    thresholds: list[float],
    *,
    ood_probs_map: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate max-probability abstention: ID coverage/selective-F1/false-rejection & OOD FAR."""
    y_str = np.asarray(y_true, dtype=str)
    conf_id = np.max(probs_id, axis=1)
    pred_idx = np.argmax(probs_id, axis=1)
    preds_id = np.array([classes[i] for i in pred_idx], dtype=str)
    correct_id = preds_id == y_str
    n_correct = int(np.sum(correct_id))
    n_wrong = int(np.sum(~correct_id))

    rows: list[dict[str, Any]] = []
    for tau in thresholds:
        accepted = conf_id >= tau
        cov = float(np.mean(accepted)) if len(accepted) else 0.0
        sel_f1 = (
            float(f1_score(y_str[accepted], preds_id[accepted], labels=classes, average="macro", zero_division=0))
            if np.any(accepted)
            else 0.0
        )
        frr = float(np.sum((~accepted) & correct_id) / n_correct) if n_correct > 0 else 0.0
        err_far = float(np.sum(accepted & (~correct_id)) / n_wrong) if n_wrong > 0 else 0.0
        row: dict[str, Any] = {
            "threshold": float(tau),
            "id_coverage": round(cov, 4),
            "id_selective_f1_macro": round(sel_f1, 4),
            "id_false_rejection_rate": round(frr, 4),
            "id_error_false_acceptance_rate": round(err_far, 4),
        }
        if ood_probs_map:
            for ood_name, oprobs in ood_probs_map.items():
                oconf = np.max(oprobs, axis=1)
                row[f"ood_far_{ood_name}"] = round(float(np.mean(oconf >= tau)), 4)
        rows.append(row)
    return rows


class _WeightedSVMPipeline(ClassifierMixin, BaseEstimator):
    """Thin wrapper forwarding sample_weight into Pipeline's final 'svc' step for calibration."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> _WeightedSVMPipeline:
        self.pipeline_ = clone(self.pipeline)
        fit_kwargs = {"svc__sample_weight": sample_weight} if sample_weight is not None else {}
        self.pipeline_.fit(X, y, **fit_kwargs)
        self.classes_ = self.pipeline_.classes_
        if hasattr(self.pipeline_, "n_features_in_"):
            self.n_features_in_ = self.pipeline_.n_features_in_
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline_.decision_function(X), dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline_.predict(X))


def train_variant_models(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    classes: tuple[str, ...],
    rf_param_grid: dict[str, list[Any]],
    svm_param_grid: dict[str, list[Any]],
    cv_folds: int = 3,
    random_seed: int = 42,
    scaler_kind: str = "standard",
    weighting_kind: str = "class_balanced",
    select_k_best: int | None = None,
) -> dict[str, TrainedModel]:
    """Train Dummy, RF, and calibrated SVM with configurable scaler, weighting, and CV feature selection."""
    X_train = train_df.loc[:, feature_columns].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X_train)):
        raise ValueError("Training feature matrix contains NaN or Inf values.")
    y_train = train_df["fault_type"].astype(str).to_numpy()
    groups = train_df["recording_id"].astype(str).to_numpy()
    unique_recs = int(len(np.unique(groups)))
    actual_folds = _compute_safe_group_cv_splits(groups, cv_folds)
    cv_obj = StratifiedGroupKFold(n_splits=actual_folds)
    cal_splits = list(StratifiedGroupKFold(n_splits=actual_folds).split(X_train, y_train, groups))

    use_rec_weights = weighting_kind == "recording_balanced"
    sample_weights = compute_recording_balanced_weights(train_df) if use_rec_weights else None

    if scaler_kind == "robust":
        scaler_obj: Any = RobustScaler()
    elif scaler_kind == "standard":
        scaler_obj = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_kind {scaler_kind!r}.")

    # 1. Dummy baseline
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    out: dict[str, TrainedModel] = {
        "dummy_most_frequent": TrainedModel(
            model_name="dummy_most_frequent",
            estimator=dummy,
            classes=tuple(c for c in classes if c in set(y_train.tolist())),
            feature_columns=tuple(feature_columns),
            best_params={"strategy": "most_frequent"},
            cv_score_f1_macro=None,
            cv_folds_used=0,
            train_time_sec=time.perf_counter() - t0,
            train_samples=int(len(train_df)),
            train_recordings=unique_recs,
        )
    }

    # 2. Random Forest (wrapped in Pipeline when SelectKBest is enabled)
    t0 = time.perf_counter()
    rf_cw: str | None = None if use_rec_weights else "balanced"
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        random_state=random_seed,
        class_weight=rf_cw,
        n_jobs=1,
    )
    if select_k_best is not None:
        k_val = min(int(select_k_best), X_train.shape[1])
        rf_est: Any = Pipeline(
            steps=[
                ("var", VarianceThreshold()),
                ("select", SelectKBest(f_classif, k=k_val)),
                ("rf", rf_clf),
            ]
        )
        rf_grid = {f"rf__{k}": v for k, v in rf_param_grid.items()}
        rf_fit_kwargs = {"rf__sample_weight": sample_weights} if sample_weights is not None else {}
    else:
        rf_est = rf_clf
        rf_grid = dict(rf_param_grid)
        rf_fit_kwargs = {"sample_weight": sample_weights} if sample_weights is not None else {}

    rf_search = GridSearchCV(
        estimator=rf_est,
        param_grid=rf_grid,
        scoring="f1_macro",
        cv=cv_obj,
        n_jobs=1,
        refit=True,
    )
    rf_search.fit(X_train, y_train, groups=groups, **rf_fit_kwargs)
    out["random_forest"] = TrainedModel(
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

    # 3. Calibrated RBF SVM Pipeline
    t0 = time.perf_counter()
    svc_cw: str | None = None if use_rec_weights else "balanced"
    steps: list[tuple[str, Any]] = [("scaler", scaler_obj)]
    if select_k_best is not None:
        k_val = min(int(select_k_best), X_train.shape[1])
        steps.append(("var", VarianceThreshold()))
        steps.append(("select", SelectKBest(f_classif, k=k_val)))
    steps.append(("svc", SVC(kernel="rbf", class_weight=svc_cw, random_state=random_seed)))
    svm_pipe = Pipeline(steps=steps)
    svm_grid = {f"svc__{k}": v for k, v in svm_param_grid.items()}
    svm_fit_kwargs = {"svc__sample_weight": sample_weights} if sample_weights is not None else {}

    svm_search = GridSearchCV(
        estimator=svm_pipe,
        param_grid=svm_grid,
        scoring="f1_macro",
        cv=cv_obj,
        n_jobs=1,
        refit=True,
    )
    svm_search.fit(X_train, y_train, groups=groups, **svm_fit_kwargs)
    cal_base: Any = (
        _WeightedSVMPipeline(svm_search.best_estimator_)
        if sample_weights is not None
        else svm_search.best_estimator_
    )
    cal_svm = CalibratedClassifierCV(
        estimator=cal_base,
        cv=cal_splits,
        ensemble=False,
    )
    cal_svm.fit(X_train, y_train, **({"sample_weight": sample_weights} if sample_weights is not None else {}))
    out["svm_rbf"] = TrainedModel(
        model_name="svm_rbf",
        estimator=cal_svm,
        classes=tuple(cal_svm.classes_),
        feature_columns=tuple(feature_columns),
        best_params=dict(svm_search.best_params_),
        cv_score_f1_macro=float(svm_search.best_score_),
        cv_folds_used=actual_folds,
        train_time_sec=time.perf_counter() - t0,
        train_samples=int(len(train_df)),
        train_recordings=unique_recs,
    )
    return out


def _segment_recordings_list(
    recordings: list[Any],
    base_cfg: ProjectConfig,
) -> tuple[list[SignalWindow], dict[str, float]]:
    windows: list[SignalWindow] = []
    rpm_map: dict[str, float] = {}
    for rec in recordings:
        if rec.rpm is not None:
            rpm_map[rec.recording_id] = float(rec.rpm)
        wins, _ = segment_recording(
            rec,
            window_length=base_cfg.preprocessing.window_length,
            overlap=base_cfg.preprocessing.overlap,
            target_sampling_rate_hz=base_cfg.dataset.target_sampling_rate_hz,
            allow_resampling=base_cfg.preprocessing.allow_resampling,
            nan_policy=base_cfg.preprocessing.nan_policy,
            drop_dc_offset=base_cfg.preprocessing.drop_dc_offset,
            lowpass_cutoff_hz=base_cfg.preprocessing.lowpass_cutoff_hz,
        )
        windows.extend(wins)
    return windows, rpm_map


def _evaluate_transfer_df(
    trained: TrainedModel,
    df: pd.DataFrame,
    classes: list[str],
    *,
    subset_col: str | None = None,
) -> dict[str, Any]:
    X = df.loc[:, list(trained.feature_columns)].to_numpy(dtype=np.float64)
    y = df["fault_type"].astype(str).to_numpy()
    preds = np.asarray(trained.estimator.predict(X), dtype=str)
    probs = (
        np.asarray(trained.estimator.predict_proba(X), dtype=np.float64)
        if hasattr(trained.estimator, "predict_proba")
        else None
    )
    out: dict[str, Any] = {
        "windows": int(len(df)),
        "recordings": int(df["recording_id"].nunique()),
        "window_accuracy": round(float(accuracy_score(y, preds)), 4),
        "window_f1_macro": round(float(f1_score(y, preds, labels=classes, average="macro", zero_division=0)), 4),
        "per_class": {},
    }
    for cls in sorted(set(y.tolist())):
        mask = y == cls
        dist = dict(sorted(Counter(preds[mask].tolist()).items()))
        out["per_class"][cls] = {
            "recall": round(float(np.mean(preds[mask] == cls)), 4),
            "windows": int(np.sum(mask)),
            "predicted_distribution": dist,
        }
    if subset_col is not None and subset_col in df.columns:
        sub_stats: dict[str, Any] = {}
        for val in sorted(set(df[subset_col].dropna().astype(str).tolist())):
            mask = df[subset_col].astype(str).to_numpy() == val
            sub_dist = dict(sorted(Counter(preds[mask].tolist()).items()))
            sub_stats[val] = {
                "windows": int(np.sum(mask)),
                "recall": round(float(np.mean(preds[mask] == y[mask])), 4),
                "predicted_distribution": sub_dist,
            }
        out["by_group"] = sub_stats
    if probs is not None:
        out["_max_probs"] = [round(float(v), 6) for v in np.max(probs, axis=1)]
    return out


def _build_base_feature_cfg(base_cfg: ProjectConfig) -> FeatureConfig:
    return FeatureConfig(
        fft_window=base_cfg.features.fft_window,
        kurtosis_fisher=base_cfg.features.kurtosis_fisher,
        kurtosis_bias=base_cfg.features.kurtosis_bias,
        include_mean=base_cfg.features.include_mean,
        frequency_bands_hz=base_cfg.features.frequency_bands_hz,
    )


def _run_single_feature_set(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Worker evaluating one feature set (A-F) across A, LOLO, 12-fold B, off-center, NTN, and FE."""
    feature_set: str = payload["feature_set"]
    mode: str = payload["mode"]  # "sk_train_only" or "fixed_1500_4500"
    base_cfg: ProjectConfig = payload["base_cfg"]
    p6_cfg: dict[str, Any] = payload["p6_cfg"]
    primary_windows: list[SignalWindow] = payload["primary_windows"]
    primary_rpm: dict[str, float] = payload["primary_rpm"]
    off_windows: list[SignalWindow] = payload["off_windows"]
    off_rpm: dict[str, float] = payload["off_rpm"]
    ntn_windows: list[SignalWindow] = payload["ntn_windows"]
    fe_windows: list[SignalWindow] = payload["fe_windows"]
    fe_rpm: dict[str, float] = payload["fe_rpm"]
    split_band_map: dict[str, tuple[float, float]] = payload["split_band_map"]
    save_artifacts: bool = payload["save_artifacts"]

    fcfg = _build_base_feature_cfg(base_cfg)
    reqs = feature_set_requirements(feature_set)
    geom_de = resolve_bearing_geometry(p6_cfg["physics"]["primary_bearing_model"])
    geom_fe = resolve_bearing_geometry(p6_cfg["physics"]["fan_end_bearing_model"])
    order_bands = tuple((float(lo), float(hi)) for lo, hi in p6_cfg["physics"]["order_bands"])
    slip_frac = float(p6_cfg["physics"]["slip_fraction"])
    min_bins = float(p6_cfg["physics"]["min_tol_bins"])
    filter_order = int(p6_cfg["envelope"]["filter_order"])
    use_sq = bool(p6_cfg["envelope"]["use_squared_envelope"])
    lb_raw = p6_cfg["envelope"]["low_band_hz"]
    low_band: tuple[float, float] = (float(lb_raw[0]), float(lb_raw[1]))
    fb_raw = p6_cfg["envelope"]["fixed_resonance_band_hz"]
    fixed_band: tuple[float, float] = (float(fb_raw[0]), float(fb_raw[1]))

    cols = get_phase6_feature_columns(feature_set, base_cfg=fcfg, order_bands=order_bands)
    classes = base_cfg.models.classes
    cls_list = list(classes)

    df_cache: dict[tuple[float, float], pd.DataFrame] = {}

    def _get_primary_df(band: tuple[float, float]) -> pd.DataFrame:
        key = (float(band[0]), float(band[1]))
        if key not in df_cache:
            ecfg = EnvelopeConfig(
                band_low_hz=key[0],
                band_high_hz=key[1],
                filter_order=filter_order,
                fft_window=fcfg.fft_window,
                low_band_hz=(low_band[0], low_band[1]),
                use_squared_envelope=use_sq,
            )
            df_cache[key] = extract_phase6_features_table(
                primary_windows,
                feature_set=feature_set,
                base_cfg=fcfg,
                envelope_cfg=ecfg,
                rpm_by_recording=primary_rpm if reqs["requires_rpm"] else None,
                default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                slip_fraction=slip_frac,
                min_tol_bins=min_bins,
                order_bands=order_bands,
            )
        return df_cache[key]

    def _band_for_split(split_name: str) -> tuple[float, float]:
        if not reqs["requires_envelope"] or mode == "fixed_1500_4500":
            return (fixed_band[0], fixed_band[1])
        return split_band_map[split_name]

    def _band_label(band: tuple[float, float]) -> str:
        return f"{int(band[0])}-{int(band[1])}" if reqs["requires_envelope"] else "none"

    run_label = feature_set if mode == "sk_train_only" else f"{feature_set}__fixed_1500_4500"
    logger.info("Phase 6 evaluating %s (%d features)...", run_label, len(cols))

    rows: list[dict[str, Any]] = []
    cal_records: list[dict[str, Any]] = []
    proto_a_models: dict[str, TrainedModel] | None = None
    proto_a_band = _band_for_split("protocol_a_test_load_3hp")
    proto_b_oof_probs: dict[str, list[np.ndarray]] = {"random_forest": [], "svm_rbf": []}
    proto_b_oof_classes: dict[str, list[str]] = {}
    proto_b_oof_y: list[np.ndarray] = []

    def _eval_split(split: DataSplit, protocol_tag: str, band_used: tuple[float, float]) -> dict[str, TrainedModel]:
        verify_split_leakage(split)
        tm_map = train_variant_models(
            split.train_df,
            cols,
            classes=classes,
            rf_param_grid=base_cfg.models.rf_param_grid,
            svm_param_grid=base_cfg.models.svm_param_grid,
            cv_folds=base_cfg.splitting.cv_folds,
            random_seed=base_cfg.project.random_seed,
        )
        X_test = split.test_df.loc[:, cols].to_numpy(dtype=np.float64)
        y_test = split.test_df["fault_type"].astype(str).to_numpy()
        for mname, tm in tm_map.items():
            ev = evaluate_trained_model(
                tm,
                split.train_df,
                split.test_df,
                split_name=split.name,
                protocol=protocol_tag,
                classes=classes,
                held_out_fault_diameter_in=split.held_out_fault_diameter_in,
            )
            cal_info: dict[str, float] = {}
            if mname in {"random_forest", "svm_rbf"} and hasattr(tm.estimator, "predict_proba"):
                probs = np.asarray(tm.estimator.predict_proba(X_test), dtype=np.float64)
                est_cls = [str(c) for c in tm.estimator.classes_]
                cal_info = compute_calibration_metrics(y_test, probs, est_cls)
                if protocol_tag == "B_unseen_fault_size_lofso":
                    proto_b_oof_probs[mname].append(probs)
                    proto_b_oof_classes[mname] = est_cls
                    if mname == "random_forest":
                        proto_b_oof_y.append(y_test)
                cal_records.append(
                    {
                        "run_label": run_label,
                        "feature_set": feature_set,
                        "mode": mode,
                        "protocol": protocol_tag,
                        "split_name": split.name,
                        "model_name": mname,
                        **cal_info,
                    }
                )
            rows.append(
                {
                    "run_label": run_label,
                    "feature_set": feature_set,
                    "mode": mode,
                    "n_features": len(cols),
                    "band_hz": _band_label(band_used),
                    "protocol": protocol_tag,
                    "split_name": split.name,
                    "held_out_fault_diameter_in": split.held_out_fault_diameter_in,
                    "model_name": mname,
                    "cv_f1_macro": round(ev.cv_score_f1_macro, 4) if ev.cv_score_f1_macro is not None else None,
                    "train_f1_macro": round(ev.train_macro_f1, 4),
                    "win_acc": ev.window_metrics["accuracy"],
                    "win_bal_acc": ev.window_metrics["balanced_accuracy"],
                    "win_f1_macro": ev.window_metrics["f1_macro"],
                    "rec_acc": ev.recording_metrics["accuracy"],
                    "rec_acc_approx_wilson_95_ci": str(ev.recording_metrics["accuracy_wilson_95_ci"]),
                    "rec_f1_macro": ev.recording_metrics["f1_macro"],
                    "normal_rec_recall": ev.recording_metrics["per_class"]["Normal"]["recall"],
                    "ir_win_recall": ev.window_metrics["per_class"]["InnerRace"]["recall"],
                    "ball_win_recall": ev.window_metrics["per_class"]["Ball"]["recall"],
                    "or_win_recall": ev.window_metrics["per_class"]["OuterRace"]["recall"],
                    "misclassified_rec_count": len(ev.misclassified_recordings),
                    "train_time_sec": round(ev.train_time_sec, 4),
                    "infer_time_sec": round(ev.inference_time_sec, 4),
                    **cal_info,
                }
            )
        return tm_map

    # 1. Protocol A (3 HP unseen load)
    df_a = _get_primary_df(proto_a_band)
    split_a = make_protocol_a_split(df_a, cols, test_loads_hp=(3,))
    proto_a_models = _eval_split(split_a, "A_recording_level", proto_a_band)

    if save_artifacts and mode == "sk_train_only":
        art_dir = base_cfg.resolve_path(p6_cfg["paths"]["artifacts_dir"]) / "models" / feature_set
        p6_meta = {
            "feature_set_name": feature_set,
            "requires_rpm": reqs["requires_rpm"],
            "requires_bearing_geometry": reqs["requires_bearing_geometry"],
            "envelope_band_hz": [float(proto_a_band[0]), float(proto_a_band[1])],
            "envelope_filter_order": filter_order,
            "use_squared_envelope": use_sq,
            "slip_fraction": slip_frac,
            "min_tol_bins": min_bins,
            "order_bands": [[float(lo), float(hi)] for lo, hi in order_bands],
            "band_selection_mode": mode if reqs["requires_envelope"] else "none",
            "training_bearing_model": geom_de.name if reqs["requires_bearing_geometry"] else None,
        }
        for mname in ("random_forest", "svm_rbf"):
            save_model_bundle(
                proto_a_models[mname],
                base_cfg,
                art_dir,
                artifact_stem=f"{mname}_protocol_a",
                protocol_name=f"{split_a.name}__{feature_set}",
                phase6_metadata=p6_meta,
            )

    # 2. LOLO (0, 1, 2 HP; 3 HP already computed above)
    lolo_rows: list[dict[str, Any]] = []
    for load_hp in (0, 1, 2):
        sname = f"protocol_a_test_load_{load_hp}hp"
        band_l = _band_for_split(sname)
        df_l = _get_primary_df(band_l)
        sp_l = make_protocol_a_split(df_l, cols, test_loads_hp=(load_hp,))
        _eval_split(sp_l, "A_lolo_sensitivity", band_l)
    for r in rows:
        if r["protocol"] in {"A_recording_level", "A_lolo_sensitivity"} and r["model_name"] in {"random_forest", "svm_rbf"}:
            lolo_rows.append(r)

    # 3. Full 12-fold Protocol B
    ref_df = _get_primary_df(fixed_band)
    proto_b_names = [
        sp.name
        for sp in make_protocol_b_splits(
            ref_df,
            cols,
            fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
            normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
            rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
        )
    ]
    for sname in proto_b_names:
        band_b = _band_for_split(sname)
        df_b = _get_primary_df(band_b)
        sp_map = {
            sp.name: sp
            for sp in make_protocol_b_splits(
                df_b,
                cols,
                fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
                normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
                rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
            )
        }
        _eval_split(sp_map[sname], "B_unseen_fault_size_lofso", band_b)

    # 4. Transfer evaluations from Protocol A models
    ecfg_a = EnvelopeConfig(
        band_low_hz=proto_a_band[0],
        band_high_hz=proto_a_band[1],
        filter_order=filter_order,
        fft_window=fcfg.fft_window,
        low_band_hz=(low_band[0], low_band[1]),
        use_squared_envelope=use_sq,
    )
    transfers: dict[str, Any] = {}
    ood_probs_by_model: dict[str, dict[str, np.ndarray]] = {"random_forest": {}, "svm_rbf": {}}

    # Off-center Outer Race (@3:00, @12:00)
    if off_windows:
        off_df = extract_phase6_features_table(
            off_windows,
            feature_set=feature_set,
            base_cfg=fcfg,
            envelope_cfg=ecfg_a,
            rpm_by_recording=off_rpm if reqs["requires_rpm"] else None,
            default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
            slip_fraction=slip_frac,
            min_tol_bins=min_bins,
            order_bands=order_bands,
        )
        transfers["off_center_outer_race"] = {}
        for mname in ("random_forest", "svm_rbf"):
            res = _evaluate_transfer_df(proto_a_models[mname], off_df, cls_list, subset_col="outer_race_pos")
            res.pop("_max_probs", None)
            transfers["off_center_outer_race"][mname] = res
            # Store @12:00 probabilities for abstention evaluation
            mask12 = off_df["outer_race_pos"].astype(str).to_numpy() == "@12:00"
            if np.any(mask12):
                X12 = off_df.loc[mask12, cols].to_numpy(dtype=np.float64)
                ood_probs_by_model[mname]["off_center_12"] = np.asarray(
                    proto_a_models[mname].estimator.predict_proba(X12), dtype=np.float64
                )

    # NTN 0.028" cross-hardware (ONLY for geometry-free configs; refuse inventing NTN constants!)
    if ntn_windows:
        if reqs["requires_bearing_geometry"]:
            transfers["ntn_028_cross_hardware"] = {
                "status": "N/A_geometry_unpublished",
                "reason": "CWRU does not publish NTN internal bearing geometry (Z, d, D); refusing to substitute SKF 6205 multipliers.",
            }
        elif reqs["requires_rpm"]:
            transfers["ntn_028_cross_hardware"] = {
                "status": "N/A_rpm_missing_in_mat",
                "reason": "NTN .mat files (3001-3008.mat) lack embedded RPM keys; refusing to assume catalog RPM without explicit input.",
            }
        else:
            ntn_df = extract_phase6_features_table(
                ntn_windows,
                feature_set=feature_set,
                base_cfg=fcfg,
                envelope_cfg=ecfg_a,
            )
            transfers["ntn_028_cross_hardware"] = {}
            X_ntn = ntn_df.loc[:, cols].to_numpy(dtype=np.float64)
            for mname in ("random_forest", "svm_rbf"):
                res = _evaluate_transfer_df(proto_a_models[mname], ntn_df, cls_list)
                res.pop("_max_probs", None)
                transfers["ntn_028_cross_hardware"][mname] = res
                ood_probs_by_model[mname]["ntn_028"] = np.asarray(
                    proto_a_models[mname].estimator.predict_proba(X_ntn), dtype=np.float64
                )

    # Untouched CWRU 12k Fan-End SKF 6203-2RS transfer (same rig, different bearing model!)
    if fe_windows and p6_cfg["ablation"].get("run_fan_end_transfer", True):
        fe_df = extract_phase6_features_table(
            fe_windows,
            feature_set=feature_set,
            base_cfg=fcfg,
            envelope_cfg=ecfg_a,
            rpm_by_recording=fe_rpm if reqs["requires_rpm"] else None,
            default_geometry=geom_fe if reqs["requires_bearing_geometry"] else None,
            slip_fraction=slip_frac,
            min_tol_bins=min_bins,
            order_bands=order_bands,
        )
        transfers["cwru_fe_skf_6203_same_rig"] = {
            "note": "Same CWRU test stand, different bearing model (SKF 6203-2RS JEM, Z=8, d=0.2656, D=1.122). Untouched during tuning/selection.",
            "models": {},
        }
        X_fe = fe_df.loc[:, cols].to_numpy(dtype=np.float64)
        for mname in ("random_forest", "svm_rbf"):
            res = _evaluate_transfer_df(proto_a_models[mname], fe_df, cls_list)
            res.pop("_max_probs", None)
            transfers["cwru_fe_skf_6203_same_rig"]["models"][mname] = res
            ood_probs_by_model[mname]["fe_6203"] = np.asarray(
                proto_a_models[mname].estimator.predict_proba(X_fe), dtype=np.float64
            )

    # 5. Abstention curve on pooled Protocol B out-of-fold predictions
    abstention: dict[str, list[dict[str, Any]]] = {}
    if proto_b_oof_y:
        y_oof = np.concatenate(proto_b_oof_y)
        thresholds = [float(t) for t in p6_cfg["ablation"]["abstention_thresholds"]]
        for mname in ("random_forest", "svm_rbf"):
            p_oof = np.concatenate(proto_b_oof_probs[mname], axis=0)
            est_cls_oof = proto_b_oof_classes.get(mname, sorted(cls_list))
            abstention[mname] = evaluate_abstention_curve(
                y_oof, p_oof, est_cls_oof, thresholds, ood_probs_map=ood_probs_by_model[mname]
            )

    return {
        "run_label": run_label,
        "feature_set": feature_set,
        "mode": mode,
        "n_features": len(cols),
        "feature_columns": cols,
        "protocol_a_band_hz": list(proto_a_band),
        "rows": rows,
        "calibration_records": cal_records,
        "transfers": transfers,
        "abstention_protocol_b": abstention,
    }


def _run_robustness_suite(
    base_cfg: ProjectConfig,
    p6_cfg: dict[str, Any],
    primary_windows: list[SignalWindow],
    primary_rpm: dict[str, float],
    split_band_map: dict[str, tuple[float, float]],
    target_sets: list[str],
) -> dict[str, Any]:
    """Run scaler, weighting, CV feature-selection, and amplitude/RPM perturbation checks."""
    fcfg = _build_base_feature_cfg(base_cfg)
    geom_de = resolve_bearing_geometry(p6_cfg["physics"]["primary_bearing_model"])
    order_bands = tuple((float(lo), float(hi)) for lo, hi in p6_cfg["physics"]["order_bands"])
    slip_frac = float(p6_cfg["physics"]["slip_fraction"])
    min_bins = float(p6_cfg["physics"]["min_tol_bins"])
    filter_order = int(p6_cfg["envelope"]["filter_order"])
    low_band = tuple(float(x) for x in p6_cfg["envelope"]["low_band_hz"])
    use_sq = bool(p6_cfg["envelope"]["use_squared_envelope"])
    classes = base_cfg.models.classes

    variant_specs = [
        ("standard__class_bal", "standard", "class_balanced", None),
        ("robust__class_bal", "robust", "class_balanced", None),
        ("standard__rec_bal", "standard", "recording_balanced", None),
        ("standard__select_k20", "standard", "class_balanced", 20),
    ]

    variant_rows: list[dict[str, Any]] = []
    amp_rows: list[dict[str, Any]] = []
    rpm_rows: list[dict[str, Any]] = []

    for fset in target_sets:
        reqs = feature_set_requirements(fset)
        cols = get_phase6_feature_columns(fset, base_cfg=fcfg, order_bands=order_bands)
        df_cache: dict[tuple[float, float], pd.DataFrame] = {}

        def _get_df(band: tuple[float, float], _fset: str = fset, _reqs: dict[str, bool] = reqs, _cache: dict[tuple[float, float], pd.DataFrame] = df_cache) -> pd.DataFrame:
            key = (float(band[0]), float(band[1]))
            if key not in _cache:
                ecfg = EnvelopeConfig(
                    band_low_hz=key[0],
                    band_high_hz=key[1],
                    filter_order=filter_order,
                    fft_window=fcfg.fft_window,
                    low_band_hz=(low_band[0], low_band[1]),
                    use_squared_envelope=use_sq,
                )
                _cache[key] = extract_phase6_features_table(
                    primary_windows,
                    feature_set=_fset,
                    base_cfg=fcfg,
                    envelope_cfg=ecfg,
                    rpm_by_recording=primary_rpm if _reqs["requires_rpm"] else None,
                    default_geometry=geom_de if _reqs["requires_bearing_geometry"] else None,
                    slip_fraction=slip_frac,
                    min_tol_bins=min_bins,
                    order_bands=order_bands,
                )
            return _cache[key]

        band_a = split_band_map["protocol_a_test_load_3hp"] if reqs["requires_envelope"] else (1500.0, 4500.0)
        df_a = _get_df(band_a)
        split_a = make_protocol_a_split(df_a, cols, test_loads_hp=(3,))

        # 1. Scaler / weighting / training-only SelectKBest on Protocol A + 12-fold Protocol B
        proto_b_names = [
            sp.name
            for sp in make_protocol_b_splits(
                df_a,
                cols,
                fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
                normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
                rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
            )
        ]

        for vname, skind, wkind, kbest in variant_specs:
            # Protocol A
            tm_a = train_variant_models(
                split_a.train_df,
                cols,
                classes=classes,
                rf_param_grid=base_cfg.models.rf_param_grid,
                svm_param_grid=base_cfg.models.svm_param_grid,
                cv_folds=base_cfg.splitting.cv_folds,
                random_seed=base_cfg.project.random_seed,
                scaler_kind=skind,
                weighting_kind=wkind,
                select_k_best=kbest,
            )
            for mname in ("random_forest", "svm_rbf"):
                ev_a = evaluate_trained_model(tm_a[mname], split_a.train_df, split_a.test_df, split_name=split_a.name, protocol="A_recording_level", classes=classes)
                variant_rows.append(
                    {
                        "feature_set": fset,
                        "variant": vname,
                        "protocol": "A_recording_level",
                        "split_name": split_a.name,
                        "model_name": mname,
                        "win_f1_macro": ev_a.window_metrics["f1_macro"],
                        "rec_f1_macro": ev_a.recording_metrics["f1_macro"],
                        "normal_rec_recall": ev_a.recording_metrics["per_class"]["Normal"]["recall"],
                    }
                )

            # Protocol B (12 folds)
            for sname in proto_b_names:
                band_b = split_band_map[sname] if reqs["requires_envelope"] else (1500.0, 4500.0)
                df_b = _get_df(band_b)
                sp_b = {
                    s.name: s
                    for s in make_protocol_b_splits(
                        df_b,
                        cols,
                        fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
                        normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
                        rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
                    )
                }[sname]
                tm_b = train_variant_models(
                    sp_b.train_df,
                    cols,
                    classes=classes,
                    rf_param_grid=base_cfg.models.rf_param_grid,
                    svm_param_grid=base_cfg.models.svm_param_grid,
                    cv_folds=base_cfg.splitting.cv_folds,
                    random_seed=base_cfg.project.random_seed,
                    scaler_kind=skind,
                    weighting_kind=wkind,
                    select_k_best=kbest,
                )
                for mname in ("random_forest", "svm_rbf"):
                    ev_b = evaluate_trained_model(
                        tm_b[mname],
                        sp_b.train_df,
                        sp_b.test_df,
                        split_name=sp_b.name,
                        protocol="B_unseen_fault_size_lofso",
                        classes=classes,
                        held_out_fault_diameter_in=sp_b.held_out_fault_diameter_in,
                    )
                    variant_rows.append(
                        {
                            "feature_set": fset,
                            "variant": vname,
                            "protocol": "B_unseen_fault_size_lofso",
                            "split_name": sp_b.name,
                            "model_name": mname,
                            "win_f1_macro": ev_b.window_metrics["f1_macro"],
                            "rec_f1_macro": ev_b.recording_metrics["f1_macro"],
                            "normal_rec_recall": ev_b.recording_metrics["per_class"]["Normal"]["recall"],
                        }
                    )

        # 2. Amplitude & RPM perturbation sensitivity (models trained on unperturbed Protocol A train_df)
        base_tm = train_variant_models(
            split_a.train_df,
            cols,
            classes=classes,
            rf_param_grid=base_cfg.models.rf_param_grid,
            svm_param_grid=base_cfg.models.svm_param_grid,
            cv_folds=base_cfg.splitting.cv_folds,
            random_seed=base_cfg.project.random_seed,
        )
        ecfg_a = EnvelopeConfig(
            band_low_hz=band_a[0],
            band_high_hz=band_a[1],
            filter_order=filter_order,
            fft_window=fcfg.fft_window,
            low_band_hz=(low_band[0], low_band[1]),
            use_squared_envelope=use_sq,
        )
        test_windows = [w for w in primary_windows if w.motor_load_hp == 3]
        for scale in [float(s) for s in p6_cfg["ablation"]["amplitude_scales"]]:
            scaled_wins = [
                SignalWindow(
                    recording_id=w.recording_id,
                    filename=w.filename,
                    source_hash=w.source_hash,
                    window_index=w.window_index,
                    start_sample=w.start_sample,
                    end_sample=w.end_sample,
                    sampling_rate_hz=w.sampling_rate_hz,
                    signal=w.signal * scale,
                    fault_type=w.fault_type,
                    condition=w.condition,
                    fault_diameter_in=w.fault_diameter_in,
                    motor_load_hp=w.motor_load_hp,
                    outer_race_pos=w.outer_race_pos,
                    bearing_make=w.bearing_make,
                    resampled_from_hz=w.resampled_from_hz,
                )
                for w in test_windows
            ]
            tdf = extract_phase6_features_table(
                scaled_wins,
                feature_set=fset,
                base_cfg=fcfg,
                envelope_cfg=ecfg_a,
                rpm_by_recording=primary_rpm if reqs["requires_rpm"] else None,
                default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                slip_fraction=slip_frac,
                min_tol_bins=min_bins,
                order_bands=order_bands,
            )
            X_s = tdf.loc[:, cols].to_numpy(dtype=np.float64)
            y_s = tdf["fault_type"].astype(str).to_numpy()
            for mname in ("random_forest", "svm_rbf"):
                preds = np.asarray(base_tm[mname].estimator.predict(X_s), dtype=str)
                amp_rows.append(
                    {
                        "feature_set": fset,
                        "amplitude_scale": scale,
                        "model_name": mname,
                        "win_f1_macro": round(float(f1_score(y_s, preds, labels=list(classes), average="macro", zero_division=0)), 4),
                    }
                )

        if reqs["requires_rpm"]:
            for pct in [float(p) for p in p6_cfg["ablation"]["rpm_perturbations_pct"]]:
                pert_rpm = {k: v * (1.0 + pct / 100.0) for k, v in primary_rpm.items()}
                tdf_r = extract_phase6_features_table(
                    test_windows,
                    feature_set=fset,
                    base_cfg=fcfg,
                    envelope_cfg=ecfg_a,
                    rpm_by_recording=pert_rpm,
                    default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                    slip_fraction=slip_frac,
                    min_tol_bins=min_bins,
                    order_bands=order_bands,
                )
                X_r = tdf_r.loc[:, cols].to_numpy(dtype=np.float64)
                y_r = tdf_r["fault_type"].astype(str).to_numpy()
                for mname in ("random_forest", "svm_rbf"):
                    preds = np.asarray(base_tm[mname].estimator.predict(X_r), dtype=str)
                    rpm_rows.append(
                        {
                            "feature_set": fset,
                            "rpm_perturbation_pct": pct,
                            "model_name": mname,
                            "win_f1_macro": round(float(f1_score(y_r, preds, labels=list(classes), average="macro", zero_division=0)), 4),
                        }
                    )

    return {
        "variant_rows": variant_rows,
        "amplitude_sensitivity": amp_rows,
        "rpm_sensitivity": rpm_rows,
    }


def _plot_phase6_figures(
    figs_dir: Path,
    comp_df: pd.DataFrame,
    summary_b_df: pd.DataFrame,
    transfers_map: dict[str, Any],
    rob_results: dict[str, Any] | None,
    abstention_map: dict[str, Any],
    sk_freqs: np.ndarray,
    sk_vals: np.ndarray,
    sk_band_a: tuple[float, float],
    primary_recs: list[Any],
    target_fs: int,
    window_len: int,
) -> list[str]:
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. SK training profile
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.plot(sk_freqs, sk_vals, color="#1565c0", linewidth=1.3, label="STFT Spectral Kurtosis (training windows)")
    ax.axvspan(sk_band_a[0], sk_band_a[1], color="#ef6c00", alpha=0.2, label=f"Selected band: {int(sk_band_a[0])}-{int(sk_band_a[1])} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spectral Kurtosis SK(f)")
    ax.set_title("Training-Only Spectral Kurtosis Profile (Protocol A Train Recordings)")
    ax.set_xlim(0, 5000)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p1 = figs_dir / "sk_profile_training.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Envelope spectrum comparison across classes (0.007", 0 HP)
    geom_de = resolve_bearing_geometry("SKF_6205_2RS_DE")
    fig, axes = plt.subplots(4, 1, figsize=(10.0, 8.2), sharex=True)
    cls_info = [
        ("Normal", "#2e7d32", None),
        ("InnerRace", "#c62828", "BPFI"),
        ("Ball", "#1565c0", "2xBSF"),
        ("OuterRace", "#ef6c00", "BPFO"),
    ]
    for ax, (cls, color, def_key) in zip(axes, cls_info, strict=True):
        matches = [
            r for r in primary_recs if r.fault_type == cls and r.motor_load_hp == 0 and (cls == "Normal" or (r.fault_diameter_in and abs(r.fault_diameter_in - 0.007) < 1e-6))
        ]
        rec = matches[0]
        sig = resample_signal(rec.signal, rec.sampling_rate_hz, target_fs) if rec.sampling_rate_hz != target_fs else rec.signal
        seg = sig[: min(window_len, sig.size)]
        env = compute_analytic_envelope(seg, target_fs, band_low_hz=sk_band_a[0], band_high_hz=sk_band_a[1], filter_order=4)
        ef, ea, _ = compute_single_sided_spectrum(env, target_fs, fft_window="hann", remove_mean=True)
        mask = (ef >= 5.0) & (ef <= 400.0)
        ax.plot(ef[mask], ea[mask], color=color, linewidth=0.9)
        ax.set_ylabel("Env Amp (g)")
        ax.set_title(f"{cls} — {rec.recording_id} (Bandpass {int(sk_band_a[0])}-{int(sk_band_a[1])} Hz Hilbert Envelope)", fontsize=9.5)
        if def_key and rec.rpm:
            cf = compute_characteristic_frequencies(geom_de, float(rec.rpm))
            f0 = cf[def_key]
            ax.axvline(f0, color="black", linestyle="--", linewidth=0.9, label=f"{def_key}={f0:.1f} Hz")
            ax.axvline(2 * f0, color="gray", linestyle=":", linewidth=0.8, label=f"2×={2*f0:.1f} Hz")
            if def_key == "BPFI":
                ax.axvline(f0 - cf["shaft_hz"], color="#6a1b9a", linestyle="-.", linewidth=0.7, label="BPFI±f_r")
                ax.axvline(f0 + cf["shaft_hz"], color="#6a1b9a", linestyle="-.", linewidth=0.7)
            ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Envelope Frequency (Hz)")
    fig.tight_layout()
    p2 = figs_dir / "envelope_spectrum_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Protocol B Ablation A-F Comparison (mean +- SD across 12 folds)
    sk_only = summary_b_df.loc[summary_b_df["mode"] == "sk_train_only"].copy()
    order_sets = sorted(sk_only["feature_set"].unique().tolist())
    x = np.arange(len(order_sets))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    for i, (mname, col) in enumerate([("random_forest", "#2e7d32"), ("svm_rbf", "#1565c0")]):
        sub = sk_only.loc[sk_only["model_name"] == mname].set_index("feature_set").reindex(order_sets)
        means = sub["win_f1_mean"].to_numpy(dtype=float)
        stds = sub["win_f1_std"].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 0.5) * width, means, width=width, yerr=stds, capsize=3, color=col, edgecolor="#222", linewidth=0.5, label=mname)
        for bar, val, sd in zip(bars, means, stds, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + sd + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    short_labels = [s.replace("_", "\n", 1).replace("_", " ") for s in order_sets]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.2)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("12-Fold Protocol B Window Macro F1 (mean ± SD)")
    ax.set_title("Phase 6 Ablation: Unseen Fault-Size Generalization (SK-Selected Band, Development Benchmark)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    fig.tight_layout()
    p3 = figs_dir / "ablation_protocol_b_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Transfer & Normal_0 summary (Protocol A 3 HP, 0 HP Normal_0, @12:00 OR, FE SKF 6203-2RS)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax, mname in zip(axes, ("random_forest", "svm_rbf"), strict=True):
        a3 = []
        n0 = []
        o12 = []
        fe_acc = []
        for fset in order_sets:
            r3 = comp_df[(comp_df["run_label"] == fset) & (comp_df["protocol"] == "A_recording_level") & (comp_df["model_name"] == mname)]
            r0 = comp_df[(comp_df["run_label"] == fset) & (comp_df["split_name"] == "protocol_a_test_load_0hp") & (comp_df["model_name"] == mname)]
            a3.append(float(r3["win_f1_macro"].iloc[0]) if not r3.empty else 0.0)
            n0.append(float(r0["normal_rec_recall"].iloc[0]) if not r0.empty else 0.0)
            tr = transfers_map.get(fset, {})
            o12_info = tr.get("off_center_outer_race", {}).get(mname, {}).get("by_group", {}).get("@12:00", {})
            o12.append(float(o12_info.get("recall", 0.0)))
            fe_info = tr.get("cwru_fe_skf_6203_same_rig", {}).get("models", {}).get(mname, {})
            fe_acc.append(float(fe_info.get("window_f1_macro", 0.0)))
        w4 = 0.19
        ax.bar(x - 1.5 * w4, a3, width=w4, label="Proto A (3 HP F1)", color="#2e7d32")
        ax.bar(x - 0.5 * w4, n0, width=w4, label="LOLO 0 HP Normal Recall", color="#ef6c00")
        ax.bar(x + 0.5 * w4, o12, width=w4, label="Off-Center @12:00 Recall", color="#c62828")
        ax.bar(x + 1.5 * w4, fe_acc, width=w4, label="FE SKF 6203-2RS F1", color="#1565c0")
        ax.set_xticks(x)
        ax.set_xticklabels([s.split("_")[0] for s in order_sets], fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_title(mname)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score (0 to 1)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=8.2, frameon=True)
    fig.suptitle("Phase 6 Shift Tests: Unseen 3 HP Load, Unloaded Normal_0, @12:00 OR, and Fan-End SKF 6203-2RS", y=1.05)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    p4 = figs_dir / "ablation_protocol_a_lolo_normal0.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # 5. Robustness variants & Perturbation plots
    if rob_results and rob_results.get("variant_rows"):
        vdf = pd.DataFrame(rob_results["variant_rows"])
        vb = vdf[vdf["protocol"] == "B_unseen_fault_size_lofso"]
        target_sets = sorted(vb["feature_set"].unique().tolist())
        variants = ["standard__class_bal", "robust__class_bal", "standard__rec_bal", "standard__select_k20"]
        fig, axes = plt.subplots(1, len(target_sets), figsize=(5.8 * len(target_sets), 4.4), sharey=True)
        axes_l = np.atleast_1d(axes).ravel()
        vx = np.arange(len(variants))
        for ax, fset in zip(axes_l, target_sets, strict=True):
            sub = vb[vb["feature_set"] == fset]
            for i, (mname, col) in enumerate([("random_forest", "#2e7d32"), ("svm_rbf", "#1565c0")]):
                vals = [float(sub[(sub["variant"] == v) & (sub["model_name"] == mname)]["win_f1_macro"].mean()) for v in variants]
                ax.bar(vx + (i - 0.5) * 0.36, vals, width=0.36, color=col, label=mname)
            ax.set_xticks(vx)
            ax.set_xticklabels(["Std+Cls", "Robust+Cls", "Std+RecW", "Std+K20"], fontsize=8.5)
            ax.set_title(fset, fontsize=9.5)
            ax.set_ylim(0, 0.85)
            ax.grid(axis="y", alpha=0.25)
        axes_l[0].set_ylabel("12-Fold Protocol B Mean Macro F1")
        handles_v, labels_v = axes_l[-1].get_legend_handles_labels()
        fig.legend(handles_v, labels_v, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=2, fontsize=8.5, frameon=True)
        fig.suptitle("Model Robustness Variants: Scaler, Recording-Balanced Weighting & Training-Only SelectKBest", y=1.04)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
        p5 = figs_dir / "robustness_scaler_weights_fs.png"
        fig.savefig(p5, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p5))

        # Perturbation sensitivity
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
        adf = pd.DataFrame(rob_results["amplitude_sensitivity"])
        if not adf.empty:
            for fset in sorted(adf["feature_set"].unique()):
                for mname, ls in [("random_forest", "-"), ("svm_rbf", "--")]:
                    s = adf[(adf["feature_set"] == fset) & (adf["model_name"] == mname)].sort_values("amplitude_scale")
                    axes[0].plot(s["amplitude_scale"], s["win_f1_macro"], marker="o", linestyle=ls, linewidth=1.3, label=f"{fset.split('_')[0]}-{ 'RF' if 'forest' in mname else 'SVM'}")
            axes[0].set_xlabel("Test Amplitude Scale Factor")
            axes[0].set_ylabel("Protocol A (3 HP) Window Macro F1")
            axes[0].set_title("Amplitude Gain Sensitivity")
            axes[0].grid(alpha=0.25)
            axes[0].legend(fontsize=7.2, ncol=2)
        rdf = pd.DataFrame(rob_results["rpm_sensitivity"])
        if not rdf.empty:
            for fset in sorted(rdf["feature_set"].unique()):
                for mname, ls in [("random_forest", "-"), ("svm_rbf", "--")]:
                    s = rdf[(rdf["feature_set"] == fset) & (rdf["model_name"] == mname)].sort_values("rpm_perturbation_pct")
                    axes[1].plot(s["rpm_perturbation_pct"], s["win_f1_macro"], marker="s", linestyle=ls, linewidth=1.3, label=f"{fset.split('_')[0]}-{ 'RF' if 'forest' in mname else 'SVM'}")
            axes[1].set_xlabel("Test Assumed RPM Error (%)")
            axes[1].set_title("RPM Error Sensitivity")
            axes[1].grid(alpha=0.25)
            axes[1].legend(fontsize=7.2, ncol=2)
        axes[0].set_ylim(0, 1.05)
        fig.tight_layout()
        p6 = figs_dir / "perturbation_sensitivity.png"
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved.append(str(p6))

    # 6. Calibration (Protocol B ECE/Brier) & Abstention curve for baseline A vs F
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    b_cal = comp_df[(comp_df["mode"] == "sk_train_only") & (comp_df["protocol"] == "B_unseen_fault_size_lofso") & (comp_df["model_name"].isin(["random_forest", "svm_rbf"]))]
    if not b_cal.empty and "brier_multiclass" in b_cal.columns:
        agg_c = b_cal.groupby(["feature_set", "model_name"])["brier_multiclass"].mean().unstack()
        agg_c = agg_c.reindex(order_sets)
        agg_c.plot(kind="bar", ax=axes[0], color=["#2e7d32", "#1565c0"], width=0.72)
        axes[0].set_xticklabels([s.split("_")[0] for s in order_sets], rotation=0)
        axes[0].set_ylabel("Mean Multiclass Brier Score (lower=better)")
        axes[0].set_title("Calibration Quality on 12-Fold Protocol B")
        axes[0].grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8)
    for fset in ("A_baseline_22", "F_combined_physics_robust"):
        ab = abstention_map.get(fset, {}).get("random_forest", [])
        if ab:
            cov = [r["id_coverage"] for r in ab]
            sf1 = [r["id_selective_f1_macro"] for r in ab]
            axes[1].plot(cov, sf1, marker="o", label=f"{fset.split('_')[0]} RF (ID selective F1)")
            if "ood_far_off_center_12" in ab[0]:
                far = [r["ood_far_off_center_12"] for r in ab]
                axes[1].plot(cov, far, marker="^", linestyle="--", label=f"{fset.split('_')[0]} RF (@12:00 FAR)")
    axes[1].set_xlabel("ID Coverage (Accepted Fraction)")
    axes[1].set_ylabel("Selective Macro F1 / OOD False Accept Rate")
    axes[1].set_title("Abstention Tradeoff (Max Calibrated Prob Threshold)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.3)
    fig.tight_layout()
    p7 = figs_dir / "calibration_and_abstention.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(str(p7))

    return saved


def run_phase6_ablation(
    phase6_config_path: str | Path = "configs/phase6_ablation.yaml",
    *,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Execute the full Phase 6 controlled ablation & robustness suite."""
    t_start = time.perf_counter()
    p6_cfg = yaml.safe_load(Path(phase6_config_path).read_text(encoding="utf-8"))
    base_cfg = load_config(p6_cfg["base_config"])
    reports_dir = base_cfg.resolve_path(p6_cfg["paths"]["reports_dir"])
    figs_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate primary DE, off-center OR, NTN, and untouched Fan-End SKF 6203-2RS
    raw_dir = base_cfg.resolve_path(p6_cfg["paths"]["raw_data_dir"])
    fe_dir = base_cfg.resolve_path(p6_cfg["paths"]["fe_data_dir"])

    prim_cat = build_cwru_catalog(
        normal_fs_hz=base_cfg.dataset.normal_source_sampling_rate_hz,
        fault_fs_hz=base_cfg.dataset.fault_source_sampling_rate_hz,
        include_off_center_outer_race=False,
        include_ntn_028=True,
    )
    val_prim = validate_dataset(
        prim_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=True, manifests_dir=None
    )
    primary_windows, primary_rpm = _segment_recordings_list(val_prim.valid_recordings, base_cfg)
    rpm_approx_files = [r.recording_id for r in val_prim.valid_recordings if r.rpm_source != "mat_file"]

    off_cat = [
        e for e in build_cwru_catalog(include_off_center_outer_race=True, include_ntn_028=False) if e.outer_race_pos in {"@3:00", "@12:00"}
    ]
    val_off = validate_dataset(
        off_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None
    )
    off_windows, off_rpm = _segment_recordings_list(val_off.valid_recordings, base_cfg)

    ntn_cat = [e for e in prim_cat if e.bearing_make == "NTN"]
    val_ntn = validate_dataset(
        ntn_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None
    )
    ntn_windows, _ = _segment_recordings_list(val_ntn.valid_recordings, base_cfg)

    fe_windows: list[SignalWindow] = []
    fe_rpm: dict[str, float] = {}
    if fe_dir.exists() and p6_cfg["ablation"].get("run_fan_end_transfer", True):
        fe_norm_cat, fe_fault_cat = build_cwru_fe_catalog(
            normal_fs_hz=base_cfg.dataset.normal_source_sampling_rate_hz,
            fault_fs_hz=base_cfg.dataset.fault_source_sampling_rate_hz,
        )
        val_fe_norm = validate_dataset(
            fe_norm_cat, raw_dir, sensor_channel="FE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None
        )
        val_fe_fault = validate_dataset(
            fe_fault_cat, fe_dir, sensor_channel="FE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None
        )
        fe_recs = [*val_fe_norm.valid_recordings, *val_fe_fault.valid_recordings]
        fe_windows, fe_rpm = _segment_recordings_list(fe_recs, base_cfg)
        logger.info("Loaded untouched CWRU FE SKF 6203-2RS set: %d recordings, %d windows.", len(fe_recs), len(fe_windows))

    # 2. Compute training-only Spectral Kurtosis band selections ONCE per split (zero test peeking!)
    fcfg = _build_base_feature_cfg(base_cfg)
    base_cols = get_phase6_feature_columns("A_baseline_22", base_cfg=fcfg)
    df_meta = extract_phase6_features_table(primary_windows, feature_set="A_baseline_22", base_cfg=fcfg)

    splits_all: list[DataSplit] = [
        make_protocol_a_split(df_meta, base_cols, test_loads_hp=(3,)),
        *[make_protocol_a_split(df_meta, base_cols, test_loads_hp=(ld,)) for ld in (0, 1, 2)],
        *make_protocol_b_splits(
            df_meta,
            base_cols,
            fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
            normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
            rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
        ),
    ]
    cands = tuple((float(lo), float(hi)) for lo, hi in p6_cfg["envelope"]["candidate_bands_hz"])
    max_f = float(p6_cfg["envelope"]["max_freq_hz"])
    nperseg_sk = int(p6_cfg["envelope"]["nperseg_sk"])

    wins_by_rec: dict[str, list[np.ndarray]] = {}
    for w in primary_windows:
        wins_by_rec.setdefault(w.recording_id, []).append(w.signal)

    split_band_map: dict[str, tuple[float, float]] = {}
    sk_audit: dict[str, Any] = {}
    sk_freqs_a = np.array([])
    sk_vals_a = np.array([])
    for sp in splits_all:
        train_rids = sorted(set(sp.train_df["recording_id"].astype(str).tolist()))
        train_sigs = [s for rid in train_rids for s in wins_by_rec[rid]]
        sel = select_resonance_band_from_training(
            train_sigs, 12000, candidate_bands_hz=cands, max_freq_hz=max_f, nperseg=nperseg_sk
        )
        split_band_map[sp.name] = sel.selected_band_hz
        sk_audit[sp.name] = {
            "selected_band_hz": list(sel.selected_band_hz),
            "band_scores": sel.band_scores,
            "n_training_windows": sel.n_training_windows,
            "n_training_recordings": len(train_rids),
        }
        if sp.name == "protocol_a_test_load_3hp":
            sk_freqs_a, sk_vals_a = compute_spectral_kurtosis_profile(train_sigs, 12000, nperseg=nperseg_sk)

    (reports_dir / "sk_band_selections.json").write_text(json.dumps(sk_audit, indent=2), encoding="utf-8")

    # 3. Build ablation jobs (A-F SK-selected + optional fixed 1500-4500 control for B-F)
    jobs: list[dict[str, Any]] = []
    for fset in p6_cfg["ablation"]["feature_sets"]:
        jobs.append(
            {
                "feature_set": fset,
                "mode": "sk_train_only",
                "base_cfg": base_cfg,
                "p6_cfg": p6_cfg,
                "primary_windows": primary_windows,
                "primary_rpm": primary_rpm,
                "off_windows": off_windows,
                "off_rpm": off_rpm,
                "ntn_windows": ntn_windows,
                "fe_windows": fe_windows,
                "fe_rpm": fe_rpm,
                "split_band_map": split_band_map,
                "save_artifacts": True,
            }
        )
    if p6_cfg["ablation"].get("run_fixed_band_control", True):
        for fset in p6_cfg["ablation"]["feature_sets"]:
            if fset == "A_baseline_22":
                continue
            jobs.append(
                {
                    "feature_set": fset,
                    "mode": "fixed_1500_4500",
                    "base_cfg": base_cfg,
                    "p6_cfg": p6_cfg,
                    "primary_windows": primary_windows,
                    "primary_rpm": primary_rpm,
                    "off_windows": off_windows,
                    "off_rpm": off_rpm,
                    "ntn_windows": ntn_windows,
                    "fe_windows": fe_windows,
                    "fe_rpm": fe_rpm,
                    "split_band_map": split_band_map,
                    "save_artifacts": False,
                }
            )

    job_outputs: list[dict[str, Any]] = []
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_single_feature_set, j): j["feature_set"] + ":" + j["mode"] for j in jobs}
            for fut in as_completed(futs):
                out = fut.result()
                job_outputs.append(out)
                logger.info("Finished %s", out["run_label"])
    else:
        for j in jobs:
            job_outputs.append(_run_single_feature_set(j))

    job_outputs.sort(key=lambda d: (d["mode"] != "sk_train_only", d["feature_set"]))

    all_rows = [r for jo in job_outputs for r in jo["rows"]]
    comp_df = pd.DataFrame(all_rows)
    comp_df.to_csv(reports_dir / "ablation_all_results.csv", index=False)

    b_df = comp_df[comp_df["protocol"] == "B_unseen_fault_size_lofso"]
    summary_b = (
        b_df[b_df["model_name"].isin(["random_forest", "svm_rbf", "dummy_most_frequent"])]
        .groupby(["run_label", "feature_set", "mode", "n_features", "model_name"], as_index=False)
        .agg(
            folds=("win_f1_macro", "count"),
            win_f1_mean=("win_f1_macro", "mean"),
            win_f1_std=("win_f1_macro", "std"),
            win_f1_min=("win_f1_macro", "min"),
            win_f1_max=("win_f1_macro", "max"),
            win_bal_mean=("win_bal_acc", "mean"),
            rec_f1_mean=("rec_f1_macro", "mean"),
            normal_rec_recall_sum=("normal_rec_recall", "sum"),
            brier_mean=("brier_multiclass", "mean"),
            log_loss_mean=("log_loss", "mean"),
            ece_mean=("ece_10bin", "mean"),
            train_time_total_sec=("train_time_sec", "sum"),
        )
        .round(4)
    )
    summary_b.to_csv(reports_dir / "ablation_protocol_b_summary.csv", index=False)

    transfers_map = {jo["run_label"]: jo["transfers"] for jo in job_outputs}
    abstention_map = {jo["run_label"]: jo["abstention_protocol_b"] for jo in job_outputs}

    # Determine best physics-informed set (B-F) on 12-fold Protocol B SK-selected RF/SVM mean
    cand_b = summary_b[
        (summary_b["mode"] == "sk_train_only")
        & (summary_b["feature_set"] != "A_baseline_22")
        & (summary_b["model_name"].isin(["random_forest", "svm_rbf"]))
    ]
    best_by_set = cand_b.groupby("feature_set")["win_f1_mean"].mean().sort_values(ascending=False)
    best_phys_set = str(best_by_set.index[0]) if not best_by_set.empty else "F_combined_physics_robust"

    # 4. Robustness suite on baseline A + best physics set (+ F if distinct)
    rob_results: dict[str, Any] | None = None
    if p6_cfg["ablation"].get("run_robustness_suite", True):
        target_sets = ["A_baseline_22", best_phys_set]
        if "F_combined_physics_robust" not in target_sets:
            target_sets.append("F_combined_physics_robust")
        logger.info("Running Phase 6 robustness suite on: %s", target_sets)
        rob_results = _run_robustness_suite(base_cfg, p6_cfg, primary_windows, primary_rpm, split_band_map, target_sets)
        pd.DataFrame(rob_results["variant_rows"]).to_csv(reports_dir / "robustness_variants.csv", index=False)
        pd.DataFrame(rob_results["amplitude_sensitivity"]).to_csv(reports_dir / "amplitude_sensitivity.csv", index=False)
        pd.DataFrame(rob_results["rpm_sensitivity"]).to_csv(reports_dir / "rpm_sensitivity.csv", index=False)

    # 5. Figures
    fig_paths = _plot_phase6_figures(
        figs_dir,
        comp_df,
        summary_b,
        transfers_map,
        rob_results,
        abstention_map,
        sk_freqs_a,
        sk_vals_a,
        split_band_map["protocol_a_test_load_3hp"],
        val_prim.valid_recordings,
        base_cfg.dataset.target_sampling_rate_hz,
        base_cfg.preprocessing.window_length,
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    payload_out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "benchmark_status": "Protocol A and B are development benchmarks (already observed in v1). CWRU 12k Fan-End SKF 6203-2RS is held out untouched during tuning/selection (same test rig, different bearing model). External rigs (NASA IMS, Paderborn) were unreachable in this environment.",
        "rpm_catalog_approx_recordings_de": rpm_approx_files,
        "sk_band_selections": sk_audit,
        "feature_set_columns": {jo["run_label"]: jo["feature_columns"] for jo in job_outputs},
        "best_physics_set_on_protocol_b_dev": best_phys_set,
        "protocol_b_summary": summary_b.to_dict(orient="records"),
        "transfers": transfers_map,
        "abstention_protocol_b": abstention_map,
        "robustness_summary": (
            {
                "variant_means": pd.DataFrame(rob_results["variant_rows"])
                .groupby(["feature_set", "protocol", "variant", "model_name"], as_index=False)["win_f1_macro"]
                .mean()
                .round(4)
                .to_dict(orient="records"),
                "amplitude_sensitivity": rob_results["amplitude_sensitivity"],
                "rpm_sensitivity": rob_results["rpm_sensitivity"],
            }
            if rob_results
            else None
        ),
        "figures": fig_paths,
    }
    (reports_dir / "phase6_summary.json").write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
    logger.info("Phase 6 ablation suite finished in %.2fs -> %s", elapsed, reports_dir)
    return payload_out
