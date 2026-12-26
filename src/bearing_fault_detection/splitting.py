"""Leakage-safe splitting protocols (A, B, and diagnostic C) plus automated leakage checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bearing_fault_detection.features import METADATA_COLUMNS

TARGET_LEAKING_PATTERNS = set(METADATA_COLUMNS) | {
    "target",
    "label",
    "y",
    "filepath",
    "path",
    "url",
    "rpm",
    "fault_depth_in",
}


class LeakageError(AssertionError):
    """Raised when automated data-leakage verification fails."""


class SplitConfigError(ValueError):
    """Raised when a requested split configuration cannot be formed validly."""


@dataclass(frozen=True)
class DataSplit:
    """Train/test partition preserving provenance indices and audit metadata."""

    name: str
    protocol: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_columns: tuple[str, ...]
    held_out_fault_diameter_in: float | None = None
    held_out_loads_hp: tuple[int, ...] = ()
    leaky_diagnostic: bool = False


def assert_features_are_clean(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Ensure no target-revealing metadata column appears inside model features."""
    normalized_banned = {c.strip().lower() for c in TARGET_LEAKING_PATTERNS}
    normalized_cols = [c.strip().lower() for c in feature_columns]
    bad = sorted(
        col for col, norm in zip(feature_columns, normalized_cols, strict=True) if norm in normalized_banned
    )
    if bad:
        raise LeakageError(f"Metadata/target-revealing columns found in feature matrix: {bad}")
    if len(set(normalized_cols)) != len(normalized_cols):
        raise LeakageError("Duplicate feature column names detected.")
    if not feature_columns:
        raise SplitConfigError("feature_columns cannot be empty.")


def verify_split_leakage(split: DataSplit, *, allow_leaky_diagnostic: bool = False) -> dict[str, Any]:
    """Run automated leakage checks on a DataSplit and return an audit summary dict."""
    assert_features_are_clean(split.feature_columns)

    if split.train_df.empty or split.test_df.empty:
        raise SplitConfigError(f"Split '{split.name}' has an empty train or test partition.")

    train_recs = {s.strip() for s in split.train_df["recording_id"].astype(str)}
    test_recs = {s.strip() for s in split.test_df["recording_id"].astype(str)}
    overlap_recs = sorted(train_recs & test_recs)

    train_hashes_raw = [s.strip() for s in split.train_df["source_hash"].astype(str)]
    test_hashes_raw = [s.strip() for s in split.test_df["source_hash"].astype(str)]
    empty_hash_present = ("" in train_hashes_raw) or ("" in test_hashes_raw)
    if empty_hash_present and not (split.leaky_diagnostic and allow_leaky_diagnostic):
        raise LeakageError(
            f"Missing/empty source_hash detected in '{split.name}'; cannot verify duplicate-signal isolation."
        )
    overlap_hashes = sorted(h for h in (set(train_hashes_raw) & set(test_hashes_raw)) if h)

    held_out_in_train = False
    if split.held_out_fault_diameter_in is not None:
        train_diams = pd.to_numeric(split.train_df["fault_diameter_in"], errors="coerce").dropna()
        held_out_in_train = bool(
            np.any(np.isclose(train_diams.to_numpy(dtype=np.float64), split.held_out_fault_diameter_in))
        )

    audit = {
        "split_name": split.name,
        "protocol": split.protocol,
        "leaky_diagnostic": split.leaky_diagnostic,
        "train_windows": int(len(split.train_df)),
        "test_windows": int(len(split.test_df)),
        "train_recordings": sorted(train_recs),
        "test_recordings": sorted(test_recs),
        "overlapping_recording_ids": overlap_recs,
        "overlapping_source_hashes": overlap_hashes,
        "held_out_fault_diameter_in": split.held_out_fault_diameter_in,
        "held_out_diameter_present_in_train": held_out_in_train,
        "train_class_counts": {
            str(k): int(v) for k, v in split.train_df["fault_type"].value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(k): int(v) for k, v in split.test_df["fault_type"].value_counts().sort_index().items()
        },
    }

    if not (split.leaky_diagnostic and allow_leaky_diagnostic):
        if overlap_recs:
            raise LeakageError(
                f"Recording-ID leakage detected in '{split.name}': {overlap_recs}"
            )
        if overlap_hashes:
            raise LeakageError(
                f"Duplicate source-signal hash leakage detected in '{split.name}': {overlap_hashes}"
            )
        if held_out_in_train:
            raise LeakageError(
                f"Held-out fault diameter {split.held_out_fault_diameter_in}\" leaked into training "
                f"in '{split.name}'."
            )

    return audit


def make_protocol_a_split(
    df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    *,
    test_loads_hp: tuple[int, ...] = (3,),
) -> DataSplit:
    """Protocol A: Recording-level split holding out complete motor load(s) for test."""
    assert_features_are_clean(feature_columns)
    if df.empty:
        raise SplitConfigError("Feature DataFrame is empty.")
    available_loads = set(pd.to_numeric(df["motor_load_hp"], errors="coerce").dropna().astype(int))
    missing_loads = set(test_loads_hp) - available_loads
    if missing_loads:
        raise SplitConfigError(
            f"Requested test load(s) {sorted(missing_loads)} not present in data {sorted(available_loads)}."
        )

    is_test = df["motor_load_hp"].isin(test_loads_hp)
    train_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise SplitConfigError("Protocol A produced an empty train or test set.")

    train_classes = set(train_df["fault_type"])
    test_classes = set(test_df["fault_type"])
    if train_classes != test_classes:
        raise SplitConfigError(
            f"Protocol A class mismatch between train ({sorted(train_classes)}) and test ({sorted(test_classes)})."
        )

    split = DataSplit(
        name=f"protocol_a_test_load_{'_'.join(str(x) for x in test_loads_hp)}hp",
        protocol="A_recording_level",
        train_df=train_df,
        test_df=test_df,
        feature_columns=tuple(feature_columns),
        held_out_loads_hp=tuple(test_loads_hp),
    )
    verify_split_leakage(split)
    return split


def make_protocol_b_splits(
    df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    *,
    fault_sizes_in: tuple[float, ...] = (0.007, 0.014, 0.021),
    normal_test_loads_hp: tuple[int, ...] = (3,),
    rotate_normal_loads: bool = False,
) -> list[DataSplit]:
    """Protocol B: Leave-One-Fault-Size-Out (LOFSO) with Normal split by motor load.

    When rotate_normal_loads=True, each load in normal_test_loads_hp is held out in its
    own fold per fault diameter (e.g., 3 sizes x 4 Normal loads = 12 folds), preventing
    Normal generalization from depending on a single load recording.
    """
    assert_features_are_clean(feature_columns)
    if df.empty:
        raise SplitConfigError("Feature DataFrame is empty.")

    diams = pd.to_numeric(df["fault_diameter_in"], errors="coerce")
    is_normal = df["fault_type"] == "Normal"
    if not is_normal.any():
        raise SplitConfigError("Protocol B requires Normal recordings.")
    normal_loads = set(
        pd.to_numeric(df.loc[is_normal, "motor_load_hp"], errors="coerce").dropna().astype(int)
    )
    if not set(normal_test_loads_hp).issubset(normal_loads):
        raise SplitConfigError(
            f"normal_test_loads_hp {list(normal_test_loads_hp)} not fully present in Normal loads {sorted(normal_loads)}."
        )

    load_groups: list[tuple[int, ...]] = (
        [(int(ld),) for ld in normal_test_loads_hp]
        if rotate_normal_loads
        else [tuple(int(ld) for ld in normal_test_loads_hp)]
    )
    for lg in load_groups:
        if len(normal_loads - set(lg)) == 0:
            raise SplitConfigError(
                "Holding out all Normal loads would leave zero Normal training recordings."
            )

    splits: list[DataSplit] = []
    for held_out in fault_sizes_in:
        fault_test_mask = (~is_normal) & np.isclose(diams.fillna(-1.0).to_numpy(dtype=np.float64), float(held_out))
        if not fault_test_mask.any():
            raise SplitConfigError(
                f"No faulty recordings found for held-out fault diameter {held_out}\"."
            )
        fault_train_mask = (~is_normal) & (~fault_test_mask)
        mil = int(round(held_out * 1000))

        for lg in load_groups:
            normal_test_mask = is_normal & df["motor_load_hp"].isin(lg)
            normal_train_mask = is_normal & (~normal_test_mask)

            train_df = df.loc[fault_train_mask | normal_train_mask].reset_index(drop=True)
            test_df = df.loc[fault_test_mask | normal_test_mask].reset_index(drop=True)

            if train_df.empty or test_df.empty:
                raise SplitConfigError(f"Protocol B fold for {held_out}\" has empty train or test set.")

            train_classes = set(train_df["fault_type"])
            test_classes = set(test_df["fault_type"])
            if train_classes != test_classes:
                raise SplitConfigError(
                    f"Protocol B fold {held_out}\" has class mismatch: "
                    f"train={sorted(train_classes)} vs test={sorted(test_classes)}."
                )

            suffix = f"_n{'_'.join(str(x) for x in lg)}" if rotate_normal_loads else ""
            split = DataSplit(
                name=f"protocol_b_holdout_{mil:03d}mil{suffix}",
                protocol="B_unseen_fault_size_lofso",
                train_df=train_df,
                test_df=test_df,
                feature_columns=tuple(feature_columns),
                held_out_fault_diameter_in=float(held_out),
                held_out_loads_hp=lg,
            )
            verify_split_leakage(split)
            splits.append(split)

    return splits


def make_protocol_c_leaky_split(
    df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    *,
    test_size: float = 0.25,
    random_seed: int = 42,
) -> DataSplit:
    """Protocol C: Deliberately naive random window split to demonstrate leakage inflation.

    WARNING: Do NOT use Protocol C results to claim real-world or unseen-bearing generalization.
    """
    assert_features_are_clean(feature_columns)
    if not (0.0 < test_size < 1.0):
        raise SplitConfigError(f"test_size must be in (0, 1), got {test_size}.")
    if df.empty or len(df) < 10:
        raise SplitConfigError("Protocol C requires at least 10 windows.")

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=test_size,
        random_state=random_seed,
        stratify=df["fault_type"],
    )
    split = DataSplit(
        name="protocol_c_naive_random_leaky",
        protocol="C_naive_random_leaky_contrast",
        train_df=df.iloc[train_idx].reset_index(drop=True),
        test_df=df.iloc[test_idx].reset_index(drop=True),
        feature_columns=tuple(feature_columns),
        leaky_diagnostic=True,
    )
    verify_split_leakage(split, allow_leaky_diagnostic=True)
    return split


def write_split_audit_manifest(
    splits: list[DataSplit],
    output_path: Path,
) -> dict[str, Any]:
    """Serialize auditable leakage-check results for all splits to JSON."""
    audits = [
        verify_split_leakage(s, allow_leaky_diagnostic=s.leaky_diagnostic)
        for s in splits
    ]
    payload = {
        "split_count": len(audits),
        "all_non_diagnostic_splits_clean": all(
            (not a["overlapping_recording_ids"])
            and (not a["overlapping_source_hashes"])
            and (not a["held_out_diameter_present_in_train"])
            for a in audits
            if not a["leaky_diagnostic"]
        ),
        "splits": audits,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
