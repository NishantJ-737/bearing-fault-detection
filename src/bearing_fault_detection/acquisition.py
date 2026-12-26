"""Reproducible downloader for official CWRU .mat files with SHA-256 recording."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from scipy.io import loadmat

from bearing_fault_detection.cwru_catalog import CatalogEntry

logger = logging.getLogger(__name__)


class AcquisitionError(RuntimeError):
    """Raised when downloading or verifying a dataset file fails."""


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_mat_readable(path: Path) -> None:
    """Ensure downloaded bytes form a readable MATLAB .mat archive."""
    if not path.exists() or path.stat().st_size == 0:
        raise AcquisitionError(f"Downloaded file is empty: {path}")
    try:
        mat = loadmat(str(path), variable_names=None)
    except Exception as exc:
        raise AcquisitionError(f"Downloaded file is not a valid .mat file ({path}): {exc}") from exc
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not data_keys:
        raise AcquisitionError(f"Downloaded .mat file contains no data variables: {path}")


def download_file(
    entry: CatalogEntry,
    dest_dir: Path,
    *,
    timeout_sec: int = 45,
    retries: int = 3,
    force: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download one catalog entry atomically with retry and .mat validation."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / entry.filename

    if dest_path.exists() and not force:
        _verify_mat_readable(dest_path)
        return {
            "recording_id": entry.recording_id,
            "filename": entry.filename,
            "url": entry.url,
            "status": "cached",
            "bytes": dest_path.stat().st_size,
            "sha256": compute_file_sha256(dest_path),
        }

    client = session or requests.Session()
    own_session = session is None
    tmp_path = dest_path.with_suffix(".mat.tmp")
    last_error: Exception | None = None

    try:
        for attempt in range(1, retries + 1):
            try:
                response = client.get(
                    entry.url,
                    timeout=timeout_sec,
                    headers={"User-Agent": "bearing-fault-detection-research/0.1"},
                    stream=True,
                )
                response.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                _verify_mat_readable(tmp_path)
                tmp_path.replace(dest_path)
                sha = compute_file_sha256(dest_path)
                logger.info("Downloaded %s (%s) — %d bytes", entry.filename, entry.recording_id, dest_path.stat().st_size)
                return {
                    "recording_id": entry.recording_id,
                    "filename": entry.filename,
                    "url": entry.url,
                    "status": "downloaded",
                    "bytes": dest_path.stat().st_size,
                    "sha256": sha,
                }
            except (requests.RequestException, AcquisitionError, OSError) as exc:
                last_error = exc
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                logger.warning(
                    "Attempt %d/%d failed for %s (%s): %s",
                    attempt,
                    retries,
                    entry.filename,
                    entry.url,
                    exc,
                )
                if attempt < retries:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))
    finally:
        if own_session:
            client.close()

    raise AcquisitionError(f"Failed to download {entry.filename} after {retries} attempts: {last_error}")


def download_catalog(
    entries: list[CatalogEntry],
    raw_dir: Path,
    manifests_dir: Path,
    *,
    timeout_sec: int = 45,
    retries: int = 3,
    force: bool = False,
    include_non_primary: bool = True,
) -> dict[str, Any]:
    """Download all selected catalog entries and persist download_manifest.json."""
    selected = entries if include_non_primary else [e for e in entries if e.primary_subset]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    with requests.Session() as session:
        for entry in selected:
            try:
                record = download_file(
                    entry,
                    raw_dir,
                    timeout_sec=timeout_sec,
                    retries=retries,
                    force=force,
                    session=session,
                )
                results.append(record)
            except AcquisitionError as exc:
                logger.error("Could not acquire %s: %s", entry.filename, exc)
                failures.append({"recording_id": entry.recording_id, "filename": entry.filename, "error": str(exc)})

    summary: dict[str, Any] = {
        "source": "Case Western Reserve University Bearing Data Center (https://engineering.case.edu/bearingdatacenter)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_count": len(selected),
        "succeeded_count": len(results),
        "failed_count": len(failures),
        "files": results,
        "failures": failures,
    }
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
