"""Dataset validation, duplicate detection, manifest generation, and exclusion auditing."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bearing_fault_detection.cwru_catalog import CatalogEntry
from bearing_fault_detection.data_loader import DataLoadError, RawRecording, load_cwru_mat

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExclusionRecord:
    """Audit record explaining why a catalog file was excluded from primary training."""

    recording_id: str
    filename: str
    reason: str
    category: str


@dataclass
class ValidationResult:
    """Outcome of validating a directory of CWRU recordings against a catalog."""

    valid_recordings: list[RawRecording] = field(default_factory=list)
    manifest_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    exclusions: list[ExclusionRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def validate_dataset(
    catalog: list[CatalogEntry],
    raw_dir: Path,
    *,
    sensor_channel: str = "DE",
    allowed_sampling_rates_hz: set[int] | None = None,
    valid_labels: set[str] | None = None,
    require_primary_only: bool = True,
    manifests_dir: Path | None = None,
    target_sampling_rate_hz: int | None = None,
    allow_resampling: bool = True,
) -> ValidationResult:
    """Validate raw CWRU files and build an auditable manifest and exclusion log."""
    allowed_rates = allowed_sampling_rates_hz or {12000, 48000}
    labels_set = valid_labels or {"Normal", "InnerRace", "Ball", "OuterRace"}
    result = ValidationResult()
    seen_hashes: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []

    for entry in catalog:
        filepath = raw_dir / entry.filename
        if not filepath.exists():
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, "File missing from raw directory.", "missing_file")
            )
            manifest_rows.append(
                {
                    "recording_id": entry.recording_id,
                    "filename": entry.filename,
                    "condition": entry.condition,
                    "fault_type": entry.fault_type,
                    "fault_diameter_in": entry.fault_diameter_in,
                    "fault_depth_in": entry.fault_depth_in,
                    "motor_load_hp": entry.motor_load_hp,
                    "rpm": entry.approx_rpm,
                    "rpm_source": "catalog_approx",
                    "sampling_rate_hz": entry.documented_sampling_rate_hz,
                    "sensor_location": sensor_channel,
                    "bearing_make": entry.bearing_make,
                    "outer_race_pos": entry.outer_race_pos,
                    "primary_subset": entry.primary_subset,
                    "signal_length": 0,
                    "estimated_duration_sec": 0.0,
                    "nan_count": 0,
                    "inf_count": 0,
                    "signal_sha256": "",
                    "mat_variable": "",
                    "included": False,
                    "exclusion_reason": "missing_file",
                }
            )
            continue

        try:
            rec = load_cwru_mat(
                filepath,
                sensor_channel=sensor_channel,
                sampling_rate_hz=entry.documented_sampling_rate_hz,
                catalog_entry=entry,
            )
        except DataLoadError as exc:
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, str(exc), "corrupt_or_invalid_mat")
            )
            manifest_rows.append(
                {
                    "recording_id": entry.recording_id,
                    "filename": entry.filename,
                    "condition": entry.condition,
                    "fault_type": entry.fault_type,
                    "fault_diameter_in": entry.fault_diameter_in,
                    "fault_depth_in": entry.fault_depth_in,
                    "motor_load_hp": entry.motor_load_hp,
                    "rpm": entry.approx_rpm,
                    "rpm_source": "catalog_approx",
                    "sampling_rate_hz": entry.documented_sampling_rate_hz,
                    "sensor_location": sensor_channel,
                    "bearing_make": entry.bearing_make,
                    "outer_race_pos": entry.outer_race_pos,
                    "primary_subset": entry.primary_subset,
                    "signal_length": 0,
                    "estimated_duration_sec": 0.0,
                    "nan_count": 0,
                    "inf_count": 0,
                    "signal_sha256": "",
                    "mat_variable": "",
                    "included": False,
                    "exclusion_reason": f"corrupt_or_invalid_mat: {exc}",
                }
            )
            continue

        nan_count = int(np.isnan(rec.signal).sum())
        inf_count = int(np.isinf(rec.signal).sum())
        duration_sec = round(rec.signal.size / float(rec.sampling_rate_hz), 4)
        included = True
        exclusion_reason = ""

        # Check label consistency
        if rec.fault_type not in labels_set:
            included = False
            exclusion_reason = f"invalid_label: {rec.fault_type!r}"
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, exclusion_reason, "invalid_label")
            )
        elif rec.fault_type == "Normal" and rec.condition != "Normal":
            included = False
            exclusion_reason = f"inconsistent_condition_label: {rec.condition} vs {rec.fault_type}"
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, exclusion_reason, "inconsistent_label")
            )
        elif rec.sampling_rate_hz not in allowed_rates:
            included = False
            exclusion_reason = f"unsupported_sampling_rate: {rec.sampling_rate_hz}"
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, exclusion_reason, "unsupported_sampling_rate")
            )
        elif (
            target_sampling_rate_hz is not None
            and rec.sampling_rate_hz != target_sampling_rate_hz
            and not allow_resampling
        ):
            included = False
            exclusion_reason = (
                f"sampling_rate_mismatch: {rec.sampling_rate_hz} != {target_sampling_rate_hz}"
            )
            result.exclusions.append(
                ExclusionRecord(entry.recording_id, entry.filename, exclusion_reason, "sampling_rate_mismatch")
            )
        elif rec.signal_sha256 in seen_hashes:
            dup_of = seen_hashes[rec.signal_sha256]
            included = False
            exclusion_reason = f"duplicate_signal_of:{dup_of}"
            result.exclusions.append(
                ExclusionRecord(
                    entry.recording_id,
                    entry.filename,
                    f"Exact duplicate signal bytes of {dup_of}.",
                    "duplicate_recording",
                )
            )
        elif require_primary_only and not entry.primary_subset:
            included = False
            exclusion_reason = f"non_primary_subset:{entry.sensor_subset}"
            result.exclusions.append(
                ExclusionRecord(
                    entry.recording_id,
                    entry.filename,
                    entry.notes or "Excluded from primary balanced SKF subset.",
                    "non_primary_subset",
                )
            )

        if included and (nan_count > 0 or inf_count > 0):
            result.warnings.append(
                f"{entry.recording_id} ({entry.filename}) contains nan_count={nan_count}, inf_count={inf_count}."
            )

        if rec.rpm_source != "mat_file":
            result.warnings.append(
                f"{entry.recording_id} ({entry.filename}) lacks RPM key in .mat; using catalog approx {entry.approx_rpm} RPM."
            )

        if rec.signal.size < 1024:
            result.warnings.append(
                f"{entry.recording_id} ({entry.filename}) is unusually short ({rec.signal.size} samples)."
            )

        seen_hashes.setdefault(rec.signal_sha256, entry.recording_id)
        if included:
            result.valid_recordings.append(rec)

        manifest_rows.append(
            {
                "recording_id": rec.recording_id,
                "filename": rec.filename,
                "condition": rec.condition,
                "fault_type": rec.fault_type,
                "fault_diameter_in": rec.fault_diameter_in,
                "fault_depth_in": rec.fault_depth_in,
                "motor_load_hp": rec.motor_load_hp,
                "rpm": rec.rpm,
                "rpm_source": rec.rpm_source,
                "sampling_rate_hz": rec.sampling_rate_hz,
                "sensor_location": rec.sensor_channel,
                "bearing_make": rec.bearing_make,
                "outer_race_pos": rec.outer_race_pos,
                "primary_subset": rec.primary_subset,
                "signal_length": int(rec.signal.size),
                "estimated_duration_sec": duration_sec,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "signal_sha256": rec.signal_sha256,
                "mat_variable": rec.mat_variable,
                "included": included,
                "exclusion_reason": exclusion_reason,
            }
        )

    result.manifest_df = pd.DataFrame(manifest_rows)

    # Check class imbalance among included recordings
    class_counts = Counter(r.fault_type for r in result.valid_recordings)
    if class_counts:
        max_c = max(class_counts.values())
        min_c = min(class_counts.values())
        imbalance_ratio = round(max_c / min_c, 2) if min_c > 0 else None
        if imbalance_ratio is not None and imbalance_ratio >= 2.0:
            result.warnings.append(
                f"Recording-level class imbalance detected ({dict(class_counts)}, ratio {imbalance_ratio}:1)."
            )
    else:
        imbalance_ratio = None

    missing_classes = sorted(labels_set - set(class_counts.keys()))
    if missing_classes:
        result.warnings.append(f"Missing target class(es) in valid subset: {missing_classes}")

    result.summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_count": len(catalog),
        "included_count": len(result.valid_recordings),
        "excluded_count": len(result.exclusions),
        "class_recording_counts": dict(sorted(class_counts.items())),
        "missing_classes": missing_classes,
        "recording_imbalance_ratio": imbalance_ratio,
        "exclusion_categories": dict(sorted(Counter(e.category for e in result.exclusions).items())),
        "warning_count": len(result.warnings),
        "warnings": result.warnings,
        "exclusions": [asdict(e) for e in result.exclusions],
    }

    if manifests_dir is not None:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        result.manifest_df.to_csv(manifests_dir / "dataset_manifest.csv", index=False)
        (manifests_dir / "validation_report.json").write_text(
            json.dumps(result.summary, indent=2), encoding="utf-8"
        )
        logger.info(
            "Saved dataset_manifest.csv (%d rows) and validation_report.json to %s",
            len(result.manifest_df),
            manifests_dir,
        )

    return result
