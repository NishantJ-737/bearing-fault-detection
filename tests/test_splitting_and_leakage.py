"""Tests for Protocols A/B/C and automated data-leakage verification."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bearing_fault_detection.features import get_feature_columns
from bearing_fault_detection.splitting import (
    DataSplit,
    LeakageError,
    SplitConfigError,
    assert_features_are_clean,
    make_protocol_a_split,
    make_protocol_b_splits,
    make_protocol_c_leaky_split,
    verify_split_leakage,
    write_split_audit_manifest,
)


def test_protocol_a_disjoint_recordings_and_loads(synthetic_feature_df: pd.DataFrame) -> None:
    cols = get_feature_columns()
    split_a = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    audit = verify_split_leakage(split_a)
    assert audit["overlapping_recording_ids"] == []
    assert audit["overlapping_source_hashes"] == []
    assert set(split_a.test_df["motor_load_hp"]) == {3}
    assert 3 not in set(split_a.train_df["motor_load_hp"])


def test_protocol_b_lofso_excludes_held_out_diameter_and_splits_normal(
    synthetic_feature_df: pd.DataFrame,
) -> None:
    cols = get_feature_columns()
    splits = make_protocol_b_splits(
        synthetic_feature_df, cols, fault_sizes_in=(0.007, 0.014, 0.021), normal_test_loads_hp=(3,)
    )
    assert len(splits) == 3
    for s in splits:
        audit = verify_split_leakage(s)
        assert audit["overlapping_recording_ids"] == []
        assert audit["overlapping_source_hashes"] == []
        assert audit["held_out_diameter_present_in_train"] is False
        train_norm_loads = set(s.train_df.loc[s.train_df["fault_type"] == "Normal", "motor_load_hp"])
        test_norm_loads = set(s.test_df.loc[s.test_df["fault_type"] == "Normal", "motor_load_hp"])
        assert train_norm_loads.isdisjoint(test_norm_loads)


def test_protocol_c_is_flagged_as_leaky_diagnostic(synthetic_feature_df: pd.DataFrame) -> None:
    cols = get_feature_columns()
    split_c = make_protocol_c_leaky_split(synthetic_feature_df, cols, random_seed=42)
    assert split_c.leaky_diagnostic is True
    audit = verify_split_leakage(split_c, allow_leaky_diagnostic=True)
    assert len(audit["overlapping_recording_ids"]) > 0
    with pytest.raises(LeakageError):
        verify_split_leakage(split_c, allow_leaky_diagnostic=False)


def test_leakage_checker_catches_injected_faults(synthetic_feature_df: pd.DataFrame) -> None:
    cols = get_feature_columns()
    with pytest.raises(LeakageError, match="Metadata/target-revealing"):
        assert_features_are_clean([*cols, "fault_diameter_in"])
    with pytest.raises(LeakageError, match="Metadata/target-revealing"):
        assert_features_are_clean([*cols, "recording_id"])
    with pytest.raises(LeakageError, match="Duplicate"):
        assert_features_are_clean([cols[0], cols[0]])

    # Inject overlapping recording_id
    bad_rec = DataSplit(
        name="bad_rec",
        protocol="A",
        train_df=synthetic_feature_df.iloc[:40].copy(),
        test_df=synthetic_feature_df.iloc[20:60].copy(),
        feature_columns=tuple(cols),
    )
    with pytest.raises(LeakageError, match="Recording-ID leakage"):
        verify_split_leakage(bad_rec)

    # Inject duplicate source_hash with different recording_id
    train_part = synthetic_feature_df.iloc[:20].copy()
    test_part = synthetic_feature_df.iloc[20:40].copy()
    test_part["recording_id"] = "RENAMED_DUP"
    test_part["source_hash"] = train_part["source_hash"].iloc[0]
    bad_hash = DataSplit(
        name="bad_hash",
        protocol="A",
        train_df=train_part,
        test_df=test_part,
        feature_columns=tuple(cols),
    )
    with pytest.raises(LeakageError, match="hash leakage"):
        verify_split_leakage(bad_hash)

    # Inject held-out diameter into train
    train_d = synthetic_feature_df.loc[synthetic_feature_df["motor_load_hp"] != 3].copy()
    test_d = synthetic_feature_df.loc[synthetic_feature_df["motor_load_hp"] == 3].copy()
    bad_diam = DataSplit(
        name="bad_diam",
        protocol="B",
        train_df=train_d,
        test_df=test_d,
        feature_columns=tuple(cols),
        held_out_fault_diameter_in=0.014,
    )
    with pytest.raises(LeakageError, match="Held-out fault diameter"):
        verify_split_leakage(bad_diam)


def test_split_manifest_written_and_bad_configs_rejected(
    synthetic_feature_df: pd.DataFrame, tmp_path: Path
) -> None:
    cols = get_feature_columns()
    split_a = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    split_c = make_protocol_c_leaky_split(synthetic_feature_df, cols)
    out = write_split_audit_manifest([split_a, split_c], tmp_path / "split_audit.json")
    assert out["all_non_diagnostic_splits_clean"] is True
    assert (tmp_path / "split_audit.json").exists()

    splits_rot = make_protocol_b_splits(
        synthetic_feature_df,
        cols,
        fault_sizes_in=(0.007, 0.014, 0.021),
        normal_test_loads_hp=(0, 1, 2, 3),
        rotate_normal_loads=True,
    )
    assert len(splits_rot) == 12
    for s in splits_rot:
        audit = verify_split_leakage(s)
        assert audit["overlapping_recording_ids"] == []
        assert audit["held_out_diameter_present_in_train"] is False
    assert {s.held_out_loads_hp for s in splits_rot} == {(0,), (1,), (2,), (3,)}

    with pytest.raises(SplitConfigError):
        make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(9,))
    with pytest.raises(SplitConfigError):
        make_protocol_b_splits(synthetic_feature_df, cols, fault_sizes_in=(0.099,))
    with pytest.raises(SplitConfigError):
        make_protocol_b_splits(synthetic_feature_df, cols, normal_test_loads_hp=(0, 1, 2, 3))
