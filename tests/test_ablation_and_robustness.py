"""Tests for Phase 6 schema parity, inference contracts, baseline integrity, calibration & weighting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bearing_fault_detection.ablation import (
    compute_calibration_metrics,
    compute_recording_balanced_weights,
    evaluate_abstention_curve,
    train_variant_models,
)
from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.features import (
    FeatureExtractionError,
    extract_features_table,
    get_feature_columns,
)
from bearing_fault_detection.persistence import load_model_bundle, save_model_bundle
from bearing_fault_detection.phase6_features import (
    FEATURE_SET_NAMES,
    extract_phase6_features_table,
    feature_set_requirements,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import SKF_6205_2RS_DE
from bearing_fault_detection.predict import predict_recording
from bearing_fault_detection.preprocessing import segment_recording
from bearing_fault_detection.splitting import assert_features_are_clean, make_protocol_a_split
from tests.conftest import make_recording, make_synthetic_mat


def test_phase6_feature_sets_clean_and_baseline_parity() -> None:
    """Config A must match v1 22 features exactly; all A-F must pass leakage column checks."""
    recs = [
        make_recording("N0", "Normal", fault_diameter_in=None, motor_load_hp=0, n_samples=4096, seed=1),
        make_recording("IR0", "InnerRace", fault_diameter_in=0.007, motor_load_hp=0, n_samples=4096, seed=2),
    ]
    wins = []
    rpm_map = {}
    for r in recs:
        rpm_map[r.recording_id] = 1797.0
        ws, _ = segment_recording(r, window_length=2048, overlap=0.5, lowpass_cutoff_hz=5000.0)
        wins.extend(ws)

    # Exact parity between v1 extract_features_table and Phase 6 A_baseline_22
    df_v1 = extract_features_table(wins)
    df_a = extract_phase6_features_table(wins, feature_set="A_baseline_22")
    cols_v1 = get_feature_columns()
    assert get_phase6_feature_columns("A_baseline_22") == cols_v1
    pd.testing.assert_frame_equal(df_v1[cols_v1], df_a[cols_v1])

    for fset in FEATURE_SET_NAMES:
        cols = get_phase6_feature_columns(fset)
        assert_features_are_clean(cols)
        reqs = feature_set_requirements(fset)
        df = extract_phase6_features_table(
            wins,
            feature_set=fset,
            rpm_by_recording=rpm_map if reqs["requires_rpm"] else None,
            default_geometry=SKF_6205_2RS_DE if reqs["requires_bearing_geometry"] else None,
        )
        assert df[cols].isna().sum().sum() == 0
        assert np.all(np.isfinite(df[cols].to_numpy(dtype=np.float64)))

    # Missing RPM / geometry must raise cleanly
    with pytest.raises(FeatureExtractionError, match="Missing RPM"):
        extract_phase6_features_table(wins, feature_set="C_baseline_plus_physics_freq", default_geometry=SKF_6205_2RS_DE)
    with pytest.raises(FeatureExtractionError, match="Missing BearingGeometry"):
        extract_phase6_features_table(wins, feature_set="C_baseline_plus_physics_freq", rpm_by_recording=rpm_map)
    with pytest.raises(FeatureExtractionError, match="Unknown feature_set"):
        get_phase6_feature_columns("Z_unknown")


def test_schema_v2_physics_inference_contract_refuses_silent_guesses(
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    """Physics model bundles (schema_version=2) must require explicit RPM & geometry when absent."""
    recs = []
    for cls, diam in [("Normal", None), ("InnerRace", 0.007), ("Ball", 0.007), ("OuterRace", 0.007)]:
        for ld in (0, 1, 2):
            recs.append(make_recording(f"{cls}_{ld}", cls, fault_diameter_in=diam, motor_load_hp=ld, n_samples=4096, seed=10 + ld + hash(cls) % 100))
    wins = []
    rpm_map = {}
    for r in recs:
        rpm_map[r.recording_id] = 1750.0
        ws, _ = segment_recording(r, window_length=2048, overlap=0.5, lowpass_cutoff_hz=5000.0)
        wins.extend(ws)

    fset = "C_baseline_plus_physics_freq"
    cols = get_phase6_feature_columns(fset)
    df = extract_phase6_features_table(
        wins,
        feature_set=fset,
        rpm_by_recording=rpm_map,
        default_geometry=SKF_6205_2RS_DE,
    )
    tm_map = train_variant_models(
        df,
        cols,
        classes=default_config.models.classes,
        rf_param_grid={"n_estimators": [15]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
        weighting_kind="recording_balanced",
        scaler_kind="robust",
    )
    mpath, _ = save_model_bundle(
        tm_map["svm_rbf"],
        default_config,
        tmp_path / "p6_models",
        artifact_stem="svm_c",
        phase6_metadata={
            "feature_set_name": fset,
            "requires_rpm": True,
            "requires_bearing_geometry": True,
            "envelope_band_hz": [1500.0, 4500.0],
            "envelope_filter_order": 4,
            "use_squared_envelope": False,
            "slip_fraction": 0.03,
            "min_tol_bins": 1.5,
        },
    )
    bundle = load_model_bundle(mpath)
    assert bundle.metadata["schema_version"] == 2

    # Create a .npy recording (no embedded RPM!)
    test_sig = make_recording("T", "InnerRace", fault_diameter_in=0.014, motor_load_hp=3, n_samples=4096, seed=77).signal
    npy_path = tmp_path / "test_sig.npy"
    np.save(str(npy_path), test_sig)

    # Refuses missing RPM
    with pytest.raises(ValueError, match="requires explicit shaft speed"):
        predict_recording(npy_path, mpath, sampling_rate_hz=12000, bearing_model="SKF_6205_2RS_DE")

    # Refuses missing geometry
    with pytest.raises(ValueError, match="requires explicit --bearing-model"):
        predict_recording(npy_path, mpath, sampling_rate_hz=12000, rpm=1730.0)

    # Succeeds when both explicit RPM and geometry preset are supplied
    pred = predict_recording(
        npy_path, mpath, sampling_rate_hz=12000, rpm=1730.0, bearing_model="SKF_6205_2RS_DE"
    )
    assert pred.predicted_label in set(default_config.models.classes)
    assert pred.window_count >= 1

    # Also succeeds with explicit --geometry-json (no silent SKF 6205 assumption)
    gpath = tmp_path / "geom.json"
    gpath.write_text(
        json.dumps({"name": "SKF_6203", "num_balls": 8, "ball_diameter_in": 0.2656, "pitch_diameter_in": 1.122, "contact_angle_deg": 0.0}),
        encoding="utf-8",
    )
    pred_g = predict_recording(npy_path, mpath, sampling_rate_hz=12000, rpm=1730.0, geometry_json=gpath)
    assert pred_g.predicted_label in set(default_config.models.classes)

    # Embedded RPM inside .mat works without --rpm flag
    mat_path = make_synthetic_mat(tmp_path / "with_rpm.mat", test_sig, prefix="X910", rpm=1730.0)
    pred_mat = predict_recording(mat_path, mpath, sampling_rate_hz=12000, bearing_model="SKF_6205_2RS_DE")
    assert pred_mat.window_count == pred.window_count


def test_recording_balanced_weights_calibration_and_abstention() -> None:
    """Verify equal total mass per recording & per class, exact Brier/ECE bounds, and abstention metrics."""
    df = pd.DataFrame(
        {
            "fault_type": ["Normal"] * 3 + ["Ball"] * 6,
            "recording_id": ["N0", "N1", "N1", "B0", "B0", "B0", "B1", "B1", "B1"],
        }
    )
    w = compute_recording_balanced_weights(df)
    # Every recording must receive identical total weight mass!
    totals = df.assign(w=w).groupby("recording_id")["w"].sum()
    for val in totals.values:
        assert val == pytest.approx(float(totals.iloc[0]), rel=1e-12)
    # Every class must receive identical total weight mass!
    cls_totals = df.assign(w=w).groupby("fault_type")["w"].sum()
    assert cls_totals["Normal"] == pytest.approx(cls_totals["Ball"], rel=1e-12)

    # Calibration sanity: perfect predictions yield Brier=0, ECE=0
    classes = ["Normal", "Ball"]
    y_true = np.array(["Normal", "Normal", "Ball", "Ball"])
    p_perf = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    c_perf = compute_calibration_metrics(y_true, p_perf, classes)
    assert c_perf["brier_multiclass"] == pytest.approx(0.0, abs=1e-12)
    assert c_perf["ece_10bin"] == pytest.approx(0.0, abs=1e-12)

    # Abstention sanity
    p_id = np.array([[0.95, 0.05], [0.55, 0.45], [0.1, 0.9], [0.6, 0.4]])  # 4th is wrong at conf=0.6
    p_ood = np.array([[0.52, 0.48], [0.92, 0.08]])
    ab = evaluate_abstention_curve(y_true, p_id, classes, [0.5, 0.8], ood_probs_map={"ood": p_ood})
    assert ab[0]["id_coverage"] == 1.0
    assert ab[0]["ood_far_ood"] == 1.0
    assert ab[1]["id_coverage"] == 0.5
    assert ab[1]["id_selective_f1_macro"] == 1.0
    assert ab[1]["ood_far_ood"] == 0.5


def test_baseline_v1_checkpoint_preserved_intact() -> None:
    """Regression guard confirming baselines/v1_baseline/ reports and default config were never overwritten."""
    ckpt_path = Path("baselines/v1_baseline/baseline_checkpoint.json")
    if not ckpt_path.exists():
        pytest.skip("Baseline checkpoint not present.")
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    cfg_bytes = Path("configs/default.yaml").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(cfg_bytes).hexdigest() == ckpt["config_sha256"]
    assert Path("baselines/v1_baseline/reports/experiment_summary.json").exists()
    assert Path("baselines/v1_baseline/reports/model_comparison.csv").exists()
    assert Path("baselines/v1_baseline/pip_freeze.txt").exists()


def test_train_variant_select_k_best_runs_inside_pipeline(synthetic_feature_df: pd.DataFrame) -> None:
    """Training-only SelectKBest + RobustScaler pipeline must fit without leaking test rows."""
    cols = get_feature_columns()
    split = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    tm_map = train_variant_models(
        split.train_df,
        cols,
        classes=("Normal", "InnerRace", "Ball", "OuterRace"),
        rf_param_grid={"n_estimators": [15]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        scaler_kind="robust",
        weighting_kind="class_balanced",
        select_k_best=10,
    )
    preds = tm_map["svm_rbf"].estimator.predict(split.test_df[cols].to_numpy())
    assert len(preds) == len(split.test_df)


def test_abstention_alphabetical_estimator_classes_regression() -> None:
    """Regression: passing alphabetical estimator.classes_ must not swap Normal/Ball labels."""
    est_classes = ["Ball", "InnerRace", "Normal", "OuterRace"]
    y_true = np.array(["Ball", "InnerRace", "Normal", "OuterRace"])
    probs = np.eye(4, dtype=np.float64) * 0.94 + 0.02
    rows = evaluate_abstention_curve(y_true, probs, est_classes, [0.8])
    assert rows[0]["id_coverage"] == 1.0
    assert rows[0]["id_selective_f1_macro"] == 1.0
    assert rows[0]["id_false_rejection_rate"] == 0.0
    assert rows[0]["id_error_false_acceptance_rate"] == 0.0


def test_cached_bandpass_sos_matches_uncached_output() -> None:
    """SOS caching in envelope.py must produce bit-identical filtered output."""
    from scipy.signal import butter, sosfiltfilt

    from bearing_fault_detection.envelope import bandpass_filter_signal

    rng = np.random.default_rng(123)
    sig = rng.standard_normal(2048)
    centered = (sig - sig.mean()) / np.max(np.abs(sig - sig.mean()))
    ref = sosfiltfilt(butter(4, [3500.0, 4500.0], btype="bandpass", fs=12000.0, output="sos"), centered) * np.max(np.abs(sig - sig.mean()))
    got1 = bandpass_filter_signal(sig, 12000, 3500.0, 4500.0, filter_order=4)
    got2 = bandpass_filter_signal(sig, 12000, 3500.0, 4500.0, filter_order=4)
    np.testing.assert_allclose(got1, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got1, got2)
