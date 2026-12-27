"""Deployment hardening, pinned-manifest security, MAT-bomb, synthetic demo, and concurrency tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bearing_fault_detection.data_loader import DataLoadError
from bearing_fault_detection.demo_service import (
    MAX_MAT_EXPANDED_BYTES,
    MAX_SAMPLES,
    DemoValidationError,
    build_prediction_report_json,
    build_prediction_report_markdown,
    discover_synthetic_demo_signals,
    discover_trusted_models,
    load_deployment_models,
    run_demo_analysis_from_bytes,
    run_synthetic_demo_analysis,
    validate_mat_decompression_bounds,
)
from bearing_fault_detection.persistence import ArtifactError

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_mat_v5_compressed(payload: bytes, *, header_text: str = "MATLAB 5.0 test") -> bytes:
    """Wrap raw payload bytes in a valid MATLAB v5 header + single miCOMPRESSED tag."""
    hdr = header_text.encode("ascii").ljust(116, b" ") + bytes(8) + struct.pack("<H", 0x0100) + b"IM"
    comp = zlib.compress(payload, level=9)
    pad = (-len(comp)) % 8
    return hdr + struct.pack("<II", 15, len(comp)) + comp + (b"\x00" * pad)


def test_pinned_manifest_loads_all_five_deployment_models() -> None:
    options, errors = load_deployment_models(REPO_ROOT)
    assert errors == []
    assert len(options) == 5
    ids = [o.manifest_id for o in options]
    assert ids == [
        "v1_baseline_rf",
        "v1_baseline_svm",
        "phase6_d_rf",
        "phase6_e_rf",
        "phase6_e_svm",
    ]
    assert all(o.pinned_model_sha256 and len(o.pinned_model_sha256) == 64 for o in options)
    assert all(o.pinned_meta_sha256 and len(o.pinned_meta_sha256) == 64 for o in options)


def test_dual_file_tampering_blocked_by_pinned_manifest(tmp_path: Path) -> None:
    """Modifying BOTH .joblib AND its .meta.json sidecar checksum must still fail pinned verification."""
    repo_copy = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "deploy", repo_copy / "deploy")
    options, errors = load_deployment_models(repo_copy)
    assert errors == [] and len(options) == 5

    target_opt = options[0]
    # Attacker replaces BOTH model bytes AND sidecar SHA-256 consistently
    tampered_bytes = target_opt.model_path.read_bytes() + b"\x00"
    target_opt.model_path.write_bytes(tampered_bytes)
    meta = json.loads(target_opt.meta_path.read_text(encoding="utf-8"))
    meta["model_sha256"] = hashlib.sha256(tampered_bytes).hexdigest()
    target_opt.meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Discovery must refuse the tampered entry
    opts_after, errs_after = load_deployment_models(repo_copy)
    assert len(opts_after) == 4
    assert any("v1_baseline_rf" in e for e in errs_after)

    # Even holding a pre-tamper ModelOption handle must fail before joblib.load()
    with pytest.raises(ArtifactError, match="Pinned"):
        run_synthetic_demo_analysis("synthetic_healthy_1750rpm", target_opt)


def test_manifest_blocks_path_traversal_missing_and_unpinned_files(tmp_path: Path) -> None:
    repo_copy = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "deploy", repo_copy / "deploy")

    # Drop an unpinned rogue .joblib inside deploy/models/ — must NEVER be listed
    rogue = repo_copy / "deploy" / "models" / "rogue.joblib"
    rogue.write_bytes(b"not a real model")
    options = discover_trusted_models(repo_copy, require_manifest=True)
    assert all(o.model_path.name != "rogue.joblib" for o in options)

    # Delete one pinned artifact -> clean error, remaining 4 stay healthy
    target_file = repo_copy / "deploy" / "models" / "v1_baseline" / "svm_rbf_protocol_a.joblib"
    target_file.unlink()
    options2, errors2 = load_deployment_models(repo_copy)
    assert len(options2) == 4
    assert any("v1_baseline_svm" in e and "missing" in e.lower() for e in errors2)

    # Path traversal in manifest must be rejected
    manifest_p = repo_copy / "deploy" / "model_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["models"][0]["model_path"] = "../outside.joblib"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    _, errors3 = load_deployment_models(repo_copy)
    assert any("escapes" in e for e in errors3)


def test_mat_decompression_bomb_and_malformed_uploads_blocked(tmp_path: Path) -> None:
    # 150 MB of zeros compresses to ~150 KB — must abort BEFORE SciPy loads it
    bomb_bytes = _make_mat_v5_compressed(b"\x00" * (MAX_MAT_EXPANDED_BYTES + 2 * 1024 * 1024))
    assert len(bomb_bytes) < 512_000
    bomb_path = tmp_path / "bomb.mat"
    bomb_path.write_bytes(bomb_bytes)
    with pytest.raises(DemoValidationError, match="decompression safety limit"):
        validate_mat_decompression_bounds(bomb_path)

    # HDF5 / MAT v7.3 rejected cleanly
    hdf5_path = tmp_path / "v73.mat"
    hdf5_path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 200)
    with pytest.raises(DemoValidationError, match="v7.3"):
        validate_mat_decompression_bounds(hdf5_path)

    # Truncated & invalid endian & corrupted zlib
    trunc_path = tmp_path / "trunc.mat"
    trunc_path.write_bytes(b"short")
    with pytest.raises(DataLoadError, match="shorter"):
        validate_mat_decompression_bounds(trunc_path)

    bad_zlib = tmp_path / "badz.mat"
    hdr = b"MATLAB 5.0".ljust(124, b" ") + struct.pack("<H", 0x0100) + b"IM"
    bad_zlib.write_bytes(hdr + struct.pack("<II", 15, 16) + b"x\x9cINVALIDDATA123")
    with pytest.raises(DataLoadError, match="Corrupted compressed"):
        validate_mat_decompression_bounds(bad_zlib)


def test_upload_preflight_blocks_excessive_npy_and_csv_and_bad_values() -> None:
    options, errors = load_deployment_models(REPO_ROOT)
    assert errors == []
    rf_v1 = options[0]

    # Craft a tiny .npy v1.0 header declaring 2,000,000 float64 samples (no payload allocated!)
    header_str = f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({MAX_SAMPLES + 100},), }}"
    pad_len = (64 - ((10 + len(header_str) + 1) % 64)) % 64
    npy_header = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_str) + pad_len + 1) + header_str.encode("latin1") + (b" " * pad_len) + b"\n"
    with pytest.raises(DemoValidationError, match="safety limit"):
        run_demo_analysis_from_bytes("huge.npy", npy_header, rf_v1, sampling_rate_hz=12000)

    # CSV with > 50 columns rejected
    wide_csv = (",".join(f"c{i}" for i in range(55)) + "\n" + ",".join("1.0" for _ in range(55)) + "\n").encode("utf-8")
    with pytest.raises(DemoValidationError, match="columns"):
        run_demo_analysis_from_bytes("wide.csv", wide_csv, rf_v1, sampling_rate_hz=12000)

    # Constant signal produces finite prediction (no NaN/Inf crash)
    const_csv = pd.DataFrame({"signal": np.full(4096, 5.0)}).to_csv(index=False).encode("utf-8")
    const_res = run_demo_analysis_from_bytes("const.csv", const_csv, rf_v1, sampling_rate_hz=12000)
    assert const_res.predicted_label in {"Normal", "InnerRace", "Ball", "OuterRace"}

    # All-NaN signal rejected cleanly
    nan_csv = pd.DataFrame({"signal": np.full(4096, np.nan)}).to_csv(index=False).encode("utf-8")
    with pytest.raises(ValueError):
        run_demo_analysis_from_bytes("nan.csv", nan_csv, rf_v1, sampling_rate_hz=12000)

    # Sampling rate > 200 kHz & bool sampling rate rejected
    with pytest.raises(DemoValidationError, match="Sampling frequency"):
        run_demo_analysis_from_bytes("const.csv", const_csv, rf_v1, sampling_rate_hz=300_000)
    with pytest.raises(DemoValidationError, match="Sampling frequency"):
        run_demo_analysis_from_bytes("const.csv", const_csv, rf_v1, sampling_rate_hz=True)

    # RPM out of bounds rejected on physics model
    e_rf = next(o for o in options if o.manifest_id == "phase6_e_rf")
    with pytest.raises(DemoValidationError, match="RPM"):
        run_demo_analysis_from_bytes("const.csv", const_csv, e_rf, sampling_rate_hz=12000, rpm=999_999.0)


def test_synthetic_demos_labeled_and_run_across_all_pinned_models() -> None:
    options, errors = load_deployment_models(REPO_ROOT)
    assert errors == []
    demos = discover_synthetic_demo_signals()
    assert len(demos) == 4
    assert all("SYNTHETIC" in d.label and "NOT real CWRU" in d.label for d in demos)

    for opt in options:
        res = run_synthetic_demo_analysis("synthetic_inner_race_bpfi", opt)
        assert res.input_source == "synthetic_demo"
        assert any("SYNTHETIC DEMONSTRATION SIGNAL" in w for w in res.warnings)
        rep_j = json.loads(build_prediction_report_json(res))
        assert rep_j["is_synthetic_input"] is True
        rep_md = build_prediction_report_markdown(res)
        assert "SYNTHETIC DEMONSTRATION SIGNAL" in rep_md

    # Exercise remaining synthetic demo waveforms (outer-race BPFO & ball 2xBSF)
    for demo_id in ("synthetic_outer_race_bpfo", "synthetic_ball_2xbsf"):
        res_d = run_synthetic_demo_analysis(demo_id, options[0])
        assert res_d.input_source == "synthetic_demo" and res_d.window_count > 10


def test_concurrent_sessions_produce_identical_isolated_results() -> None:
    options, _ = load_deployment_models(REPO_ROOT)
    e_rf = next(o for o in options if o.manifest_id == "phase6_e_rf")
    t = np.arange(4096) / 12000.0
    sig = 0.08 * np.sin(2.0 * np.pi * 120.0 * t) + 0.04 * np.sin(2.0 * np.pi * 3600.0 * t)
    csv_bytes = pd.DataFrame({"signal": sig}).to_csv(index=False).encode("utf-8")

    from bearing_fault_detection.physics_features import SKF_6205_2RS_DE

    def _run_phys(i: int) -> tuple[str, dict[str, float] | None]:
        res = run_demo_analysis_from_bytes(
            f"session_{i}.csv",
            csv_bytes,
            e_rf,
            sampling_rate_hz=12000,
            rpm=1750.0,
            geometry=SKF_6205_2RS_DE,
        )
        return res.predicted_label, res.mean_probabilities

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_phys, range(4)))
    assert len({r[0] for r in results}) == 1
    assert all(r[1] == results[0][1] for r in results)


def test_streamlit_clears_stale_result_on_input_change() -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = REPO_ROOT / "app.py"
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    # Select offline Synthetic Demo when local CWRU .mat files are absent (CI-safe)
    src_r = [r for r in at.radio if r.label == "Input Source"][0]
    if "Local CWRU Example" not in src_r.options:
        src_r.set_value("Synthetic Demo").run()
    # Run once
    [b for b in at.button if b.label == "Run Analysis"][0].click().run()
    assert not at.exception
    assert any("Predicted Condition" in m.label for m in at.metric)

    # Change model -> stale prediction metric MUST disappear!
    model_sb = [s for s in at.selectbox if s.label == "Select Model Bundle"][0]
    model_sb.select_index(3).run()
    assert not at.exception
    assert not any("Predicted Condition" in m.label for m in at.metric)
    assert any("changed" in info.value.lower() for info in at.info)


def test_v021_confidence_rounding_and_no_deprecated_use_container_width() -> None:
    """0.699 confidence must never print as '0.70 < 0.70'; app.py uses width='stretch'."""
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "use_container_width" not in app_src
    assert "st.pyplot(" not in app_src  # deterministic PNG bytes via st.image prevent media 404 races

    options, errors = load_deployment_models(REPO_ROOT)
    assert errors == []
    assert all(len(o.label) <= 48 for o in options)
    e_rf = next(o for o in options if o.manifest_id == "phase6_e_rf")
    res = run_synthetic_demo_analysis("synthetic_inner_race_bpfi", e_rf)
    low_conf = [w for w in res.warnings if "Low mean window confidence" in w]
    assert low_conf, "Expected low-confidence warning for synthetic_inner_race_bpfi (~0.699)"
    assert "(0.70 < 0.70)" not in low_conf[0]
    assert "(0.69" in low_conf[0]


def test_v022_synthetic_parity_disagreement_explainer_and_rbf_collapse(tmp_path: Path) -> None:
    """Verify exact demo vs CLI parity and dynamic RBF distribution-shift explanation."""
    from bearing_fault_detection.predict import predict_recording
    from bearing_fault_detection.synthetic_demo import generate_synthetic_demo_signal

    options, errors = load_deployment_models(REPO_ROOT)
    assert errors == []
    e_svm = next(o for o in options if o.manifest_id == "phase6_e_svm")
    e_rf = next(o for o in options if o.manifest_id == "phase6_e_rf")

    spec, sig = generate_synthetic_demo_signal("synthetic_healthy_1750rpm")
    npy_p = tmp_path / "healthy.npy"
    np.save(str(npy_p), sig)

    r_demo = run_synthetic_demo_analysis("synthetic_healthy_1750rpm", e_svm)
    r_cli = predict_recording(npy_p, e_svm.model_path, sampling_rate_hz=spec.sampling_rate_hz, rpm=spec.rpm, bearing_model="SKF_6205_2RS_DE")
    assert r_demo.predicted_label == r_cli.predicted_label == "Ball"
    assert r_demo.mean_probabilities == r_cli.mean_probabilities
    assert r_demo.intended_label == "Normal"
    assert r_demo.max_scaler_abs_z is not None and r_demo.max_scaler_abs_z > 10.0
    assert r_demo.disagreement_explanation is not None and "RBF kernel collapse" in r_demo.disagreement_explanation
    assert len(r_demo.disagreement_details) >= 3

    # RF disagreement on healthy demo also produces transparent CWRU median comparison
    rf_demo = run_synthetic_demo_analysis("synthetic_healthy_1750rpm", e_rf)
    assert rf_demo.intended_label == "Normal" and rf_demo.predicted_label == "Ball"
    assert rf_demo.disagreement_explanation is not None
    assert any("fft_spectral_entropy" in d for d in rf_demo.disagreement_details)
    rep_j = json.loads(build_prediction_report_json(r_demo))
    assert rep_j["prediction"]["intended_synthetic_label"] == "Normal"
    assert "RBF kernel collapse" in rep_j["prediction"]["disagreement_explanation"]
    assert "Why the Model Disagreed" in build_prediction_report_markdown(r_demo)


def test_v022_official_cwru_fetch_allowlist_and_sha_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Official CWRU fetcher rejects unknown files, tampered payloads, and caches valid files."""
    from bearing_fault_detection import demo_service

    with pytest.raises(DemoValidationError, match="allowlisted"):
        demo_service.fetch_official_cwru_example("evil.mat", cache_dir=tmp_path)

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 65536):
            yield self._payload

    monkeypatch.setattr(demo_service.requests, "get", lambda *a, **kw: _FakeResp(b"corrupted bytes"))
    with pytest.raises(DemoValidationError, match="Integrity check failed"):
        demo_service.fetch_official_cwru_example("108.mat", cache_dir=tmp_path)
    assert not (tmp_path / "108.mat").exists()
