"""Real-data smoke test verifying the official downloaded CWRU dataset pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from bearing_fault_detection.config import load_config
from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.features import (
    FeatureConfig,
    extract_features_table,
    get_feature_columns,
)
from bearing_fault_detection.preprocessing import segment_recording
from bearing_fault_detection.splitting import (
    make_protocol_a_split,
    make_protocol_b_splits,
    verify_split_leakage,
)
from bearing_fault_detection.validation import validate_dataset


@pytest.mark.real_data
def test_real_cwru_pipeline_smoke() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    raw_dir = cfg.resolve_path(cfg.paths.raw_data_dir)
    if not raw_dir.exists() or not any(raw_dir.glob("*.mat")):
        pytest.skip("Official CWRU .mat files are not downloaded in data/raw/.")

    catalog = build_cwru_catalog(
        normal_fs_hz=cfg.dataset.normal_source_sampling_rate_hz,
        fault_fs_hz=cfg.dataset.fault_source_sampling_rate_hz,
        include_off_center_outer_race=cfg.dataset.include_off_center_outer_race,
        include_ntn_028=cfg.dataset.include_ntn_028_transfer,
    )
    val = validate_dataset(catalog, raw_dir, require_primary_only=True)
    assert val.summary["included_count"] == 40
    assert val.summary["class_recording_counts"] == {
        "Ball": 12,
        "InnerRace": 12,
        "Normal": 4,
        "OuterRace": 12,
    }
    rec_by_id = {r.recording_id: r for r in val.valid_recordings}
    # Verify 99.mat resolved X099_DE_time (not stale X098_DE_time)
    assert rec_by_id["Normal_2"].mat_variable == "X099_DE_time"
    assert rec_by_id["Normal_2"].signal.size == 485063

    windows = []
    for rec in val.valid_recordings:
        wins, rej = segment_recording(
            rec,
            window_length=cfg.preprocessing.window_length,
            overlap=cfg.preprocessing.overlap,
            target_sampling_rate_hz=cfg.dataset.target_sampling_rate_hz,
            allow_resampling=True,
            lowpass_cutoff_hz=cfg.preprocessing.lowpass_cutoff_hz,
        )
        assert rej == 0
        if rec.recording_id == "Normal_0":
            # 243,938 / 4 = 60,985 samples at 12 kHz -> 58 windows (2048 len, 1024 hop)
            assert len(wins) == 58
        windows.extend(wins)

    fcfg = FeatureConfig(
        fft_window=cfg.features.fft_window,
        kurtosis_fisher=cfg.features.kurtosis_fisher,
        kurtosis_bias=cfg.features.kurtosis_bias,
        include_mean=cfg.features.include_mean,
        frequency_bands_hz=cfg.features.frequency_bands_hz,
    )
    feat_df = extract_features_table(windows, cfg=fcfg)
    cols = get_feature_columns(fcfg)
    assert feat_df[cols].isna().sum().sum() == 0
    # AUD-02 regression: no near-constant rounding-noise columns allowed in ML features
    assert "mean" not in cols
    assert all(float(feat_df[c].std()) > 1e-8 for c in cols)
    # Physical sanity: Normal vibration RMS must be substantially below centered 0.007" OR fault RMS
    norm_rms = float(feat_df.loc[feat_df["fault_type"] == "Normal", "rms"].mean())
    or007_rms = float(feat_df.loc[feat_df["recording_id"] == "OR007@6_0", "rms"].mean())
    assert norm_rms < or007_rms * 0.25

    split_a = make_protocol_a_split(feat_df, cols, test_loads_hp=cfg.splitting.protocol_a_test_loads)
    assert verify_split_leakage(split_a)["overlapping_recording_ids"] == []
    splits_b = make_protocol_b_splits(
        feat_df,
        cols,
        fault_sizes_in=cfg.splitting.protocol_b_fault_sizes,
        normal_test_loads_hp=cfg.splitting.protocol_b_normal_test_loads,
        rotate_normal_loads=cfg.splitting.protocol_b_rotate_normal_loads,
    )
    assert len(splits_b) == 12
    for sb in splits_b:
        audit = verify_split_leakage(sb)
        assert audit["overlapping_recording_ids"] == []
        assert audit["held_out_diameter_present_in_train"] is False
