"""Automated tests for demo_service logic, prediction parity, error handling, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bearing_fault_detection.config import ProjectConfig
from bearing_fault_detection.data_loader import DataLoadError
from bearing_fault_detection.demo_service import (
    MAX_UPLOAD_BYTES,
    DemoValidationError,
    build_prediction_report_json,
    build_prediction_report_markdown,
    discover_example_recordings,
    discover_trusted_models,
    load_experiment_comparison_tables,
    run_demo_analysis,
    run_demo_analysis_from_bytes,
    validate_upload_bytes,
)
from bearing_fault_detection.features import get_feature_columns
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import ArtifactError, save_model_bundle
from bearing_fault_detection.phase6_features import (
    extract_phase6_features_table,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import SKF_6205_2RS_DE
from bearing_fault_detection.predict import predict_recording
from bearing_fault_detection.preprocessing import PreprocessingError, segment_recording
from tests.conftest import make_recording, make_synthetic_mat


@pytest.mark.parametrize(
    "filename,size,match",
    [
        ("evil.joblib", 1024, "prohibited"),
        ("evil.pkl", 1024, "prohibited"),
        ("evil.pickle", 1024, "prohibited"),
        ("model.onnx", 1024, "prohibited"),
        ("notes.txt", 1024, "Unsupported"),
        ("noext", 1024, "Unsupported"),
        ("empty.csv", 0, "empty"),
        ("huge.mat", MAX_UPLOAD_BYTES + 1, "exceeds"),
    ],
)
def test_validate_upload_bytes_blocks_model_uploads_and_bad_files(
    filename: str,
    size: int,
    match: str,
) -> None:
    with pytest.raises(DemoValidationError, match=match):
        validate_upload_bytes(filename, size)


def test_validate_upload_bytes_allows_valid_vibration_files() -> None:
    validate_upload_bytes("sample.mat", 4096)
    validate_upload_bytes("sample.CSV", 2048)
    validate_upload_bytes("sample.npy", 1024)


def test_demo_service_exact_parity_with_cli_predict_and_reports(
    synthetic_feature_df: pd.DataFrame,
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    """demo_service must match predict_recording() exactly on v1 and v2 bundles."""
    cols_v1 = get_feature_columns()
    tm_v1 = train_models_on_split(
        synthetic_feature_df,
        cols_v1,
        rf_param_grid={"n_estimators": [12]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )["random_forest"]
    repo_sim = tmp_path / "repo"
    m_v1, _ = save_model_bundle(
        tm_v1, default_config, repo_sim / "artifacts" / "models", artifact_stem="rf_v1"
    )

    # Discover only trusted local models
    opts = discover_trusted_models(repo_sim)
    assert len(opts) == 1
    assert opts[0].schema_version == 1
    assert opts[0].requires_rpm is False
    assert opts[0].requires_bearing_geometry is False

    rec = make_recording("IR_T", "InnerRace", fault_diameter_in=0.007, motor_load_hp=3, n_samples=6144, seed=55)
    mat_path = make_synthetic_mat(tmp_path / "test_ir.mat", rec.signal, prefix="X950")
    cli_res = predict_recording(mat_path, m_v1, sampling_rate_hz=12000)
    demo_res = run_demo_analysis(mat_path, opts[0], sampling_rate_hz=12000)

    assert demo_res.predicted_label == cli_res.predicted_label
    assert demo_res.mean_probabilities == cli_res.mean_probabilities
    assert demo_res.window_count == cli_res.window_count
    assert demo_res.window_vote_counts == cli_res.window_vote_counts
    assert demo_res.envelope_freqs_hz is None
    assert len(demo_res.feature_summary_df) == 22

    # Downloadable report JSON & Markdown contain real values + disclaimer
    rep_json = json.loads(build_prediction_report_json(demo_res))
    assert rep_json["prediction"]["recording_level_label"] == cli_res.predicted_label
    assert "NOT an industrial safety" in rep_json["disclaimer"]
    rep_md = build_prediction_report_markdown(demo_res)
    assert cli_res.predicted_label in rep_md
    assert "NOT an industrial safety" in rep_md

    # Path-traversal filename sanitized in bytes helper + CSV works
    csv_bytes = pd.DataFrame({"signal": rec.signal}).to_csv(index=False).encode("utf-8")
    csv_res = run_demo_analysis_from_bytes("../subdir/upload_sig.csv", csv_bytes, opts[0], sampling_rate_hz=12000)
    assert csv_res.input_name == "upload_sig.csv"
    assert csv_res.predicted_label == cli_res.predicted_label

    # Bad files / invalid inputs fail cleanly
    with pytest.raises(DemoValidationError, match="positive integer"):
        run_demo_analysis(mat_path, opts[0], sampling_rate_hz=0)
    with pytest.raises(DataLoadError):
        run_demo_analysis_from_bytes("corrupt.mat", b"not a valid mat file", opts[0], sampling_rate_hz=12000)
    with pytest.raises(DataLoadError, match="Column"):
        run_demo_analysis_from_bytes("sig.csv", csv_bytes, opts[0], sampling_rate_hz=12000, csv_column="missing_col")
    short_csv = pd.DataFrame({"signal": np.ones(100)}).to_csv(index=False).encode("utf-8")
    with pytest.raises(PreprocessingError, match="shorter than window_length"):
        run_demo_analysis_from_bytes("short.csv", short_csv, opts[0], sampling_rate_hz=12000)

    # Empty repo yields empty discovery lists & None tables (zero crash on clean clone)
    assert discover_example_recordings(repo_sim) == []
    assert load_experiment_comparison_tables(repo_sim) == {"v1_comparison": None, "phase6_ablation_b": None}


def test_demo_service_v2_physics_envelope_and_tampered_metadata(
    default_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    """v2 physics model requires RPM+geometry, computes real envelope spectrum, and blocks tampering."""
    from dataclasses import replace

    cfg_lp = replace(
        default_config,
        preprocessing=replace(default_config.preprocessing, lowpass_cutoff_hz=5000.0),
    )
    recs = [
        make_recording(f"{cls}_{ld}", cls, fault_diameter_in=diam, motor_load_hp=ld, n_samples=4096, seed=30 + ld + len(cls))
        for cls, diam in [("Normal", None), ("InnerRace", 0.007), ("Ball", 0.007), ("OuterRace", 0.007)]
        for ld in (0, 1, 2)
    ]
    wins, rpm_map = [], {}
    for r in recs:
        rpm_map[r.recording_id] = 1750.0
        ws, _ = segment_recording(r, window_length=2048, overlap=0.5, lowpass_cutoff_hz=5000.0)
        wins.extend(ws)
    fset = "E_scale_invariant_robust"
    cols = get_phase6_feature_columns(fset)
    df = extract_phase6_features_table(wins, feature_set=fset, rpm_by_recording=rpm_map, default_geometry=SKF_6205_2RS_DE)
    tm = train_models_on_split(
        df, cols, rf_param_grid={"n_estimators": [12]}, svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]}, cv_folds=2
    )["svm_rbf"]
    repo_sim = tmp_path / "repo2"
    mpath, meta_path = save_model_bundle(
        tm,
        cfg_lp,
        repo_sim / "artifacts" / "phase6" / "models" / fset,
        artifact_stem="svm_rbf_protocol_a",
        phase6_metadata={
            "feature_set_name": fset,
            "requires_rpm": True,
            "requires_bearing_geometry": True,
            "envelope_band_hz": [3500.0, 4500.0],
            "envelope_filter_order": 4,
            "use_squared_envelope": False,
        },
    )
    opts = discover_trusted_models(repo_sim)
    assert len(opts) == 1 and opts[0].requires_rpm and opts[0].requires_bearing_geometry

    npy_path = tmp_path / "sample.npy"
    np.save(str(npy_path), wins[0].signal)

    # Missing RPM & geometry rejected
    with pytest.raises(DemoValidationError, match="shaft speed"):
        run_demo_analysis(npy_path, opts[0], sampling_rate_hz=12000, geometry=SKF_6205_2RS_DE)
    with pytest.raises(DemoValidationError, match="bearing geometry"):
        run_demo_analysis(npy_path, opts[0], sampling_rate_hz=12000, rpm=1750.0)

    # Full physics run returns envelope spectrum, characteristic freqs, and SVM calibration warning
    res = run_demo_analysis(npy_path, opts[0], sampling_rate_hz=12000, rpm=1750.0, geometry=SKF_6205_2RS_DE)
    assert res.envelope_freqs_hz is not None and res.envelope_amp is not None
    assert res.characteristic_freqs_hz is not None and "BPFI" in res.characteristic_freqs_hz
    assert any("overconfidence" in w for w in res.warnings)
    assert res.predicted_label in set(default_config.models.classes)

    # Tampered metadata sidecar rejected
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["features"]["requires_rpm"] = False
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ArtifactError, match="requires_rpm"):
        run_demo_analysis(npy_path, opts[0], sampling_rate_hz=12000, rpm=1750.0, geometry=SKF_6205_2RS_DE)
    assert mpath.exists()


def test_streamlit_apptest_renders_and_exercises_workflows() -> None:
    """Exercise the real Streamlit app via AppTest when optional [demo] extra is installed."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    if not (app_path.parent / "deploy" / "model_manifest.json").exists():
        pytest.skip("Pinned deployment manifest not present.")

    at = st_testing.AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    # Disclaimer banner & title present
    assert any("Bearing Fault Detection" in t.value for t in at.title)
    # Default model is v1 Baseline (A_baseline_22) -> RPM/geometry inputs MUST be hidden!
    assert len([n for n in at.number_input if "RPM" in n.label]) == 0

    # Select offline Synthetic Demo when local CWRU .mat files are absent (CI-safe)
    src_r0 = [r for r in at.radio if r.label == "Input Source"][0]
    if "Local CWRU Example" not in src_r0.options:
        src_r0.set_value("Synthetic Demo").run()

    # Run analysis on selected example/synthetic recording
    run_btn = [b for b in at.button if b.label == "Run Analysis"][0]
    run_btn.click().run()
    assert not at.exception
    assert any("Predicted Condition" in m.label for m in at.metric)

    # Switch to a Phase 6 physics model requiring RPM + geometry -> inputs MUST appear!
    model_sb = [s for s in at.selectbox if s.label == "Select Model Bundle"][0]
    e_idx = next(i for i, opt in enumerate(model_sb.options) if "Phase 6E RF" in str(opt))
    model_sb.select_index(e_idx).run()
    assert not at.exception
    assert any("RPM" in n.label for n in at.number_input)
    assert any("Bearing Geometry" in s.label for s in at.selectbox)

    # Re-run analysis on Phase 6 physics model
    run_btn2 = [b for b in at.button if b.label == "Run Analysis"][0]
    run_btn2.click().run()
    assert not at.exception
    assert any("Predicted Condition" in m.label for m in at.metric)

    # Switch to Upload mode without uploading a file -> clean error message, no crash!
    src_radio = [r for r in at.radio if r.label == "Input Source"][0]
    src_radio.set_value("Upload Recording").run()
    run_btn3 = [b for b in at.button if b.label == "Run Analysis"][0]
    run_btn3.click().run()
    assert not at.exception
    assert any("upload" in e.value.lower() for e in at.error)
