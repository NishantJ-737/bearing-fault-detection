"""Tests for CWRU downloader with mocked HTTP sessions (no internet needed)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from scipy.io import savemat

from bearing_fault_detection.acquisition import AcquisitionError, download_catalog, download_file
from bearing_fault_detection.cwru_catalog import build_cwru_catalog


def _valid_mat_bytes() -> bytes:
    buf = BytesIO()
    savemat(buf, {"X097_DE_time": np.ones((64, 1))})
    return buf.getvalue()


def _mock_response(payload: bytes, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    resp.iter_content.return_value = [payload]
    return resp


def test_download_file_success_cache_and_retry(tmp_path: Path) -> None:
    entry = build_cwru_catalog(include_ntn_028=False)[0]
    raw_dir = tmp_path / "raw"

    # First attempt fails, second succeeds
    session = MagicMock()
    session.get.side_effect = [
        requests.ConnectionError("transient"),
        _mock_response(_valid_mat_bytes()),
    ]
    rec = download_file(entry, raw_dir, retries=2, session=session)
    assert rec["status"] == "downloaded"
    assert (raw_dir / entry.filename).exists()

    # Subsequent call uses cache without calling session.get
    cached = download_file(entry, raw_dir, retries=2, session=session)
    assert cached["status"] == "cached"
    assert session.get.call_count == 2


def test_download_rejects_corrupt_payload(tmp_path: Path) -> None:
    entry = build_cwru_catalog(include_ntn_028=False)[0]
    session = MagicMock()
    session.get.return_value = _mock_response(b"<html>not a mat file</html>")
    with pytest.raises(AcquisitionError, match="Failed to download"):
        download_file(entry, tmp_path / "raw", retries=1, session=session)
    assert not (tmp_path / "raw" / entry.filename).exists()


def test_download_catalog_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = build_cwru_catalog(include_ntn_028=False)[:2]

    def fake_get(self: object, url: str, **kwargs: object) -> MagicMock:
        return _mock_response(_valid_mat_bytes())

    monkeypatch.setattr(requests.Session, "get", fake_get)
    summary = download_catalog(entries, tmp_path / "raw", tmp_path / "manifests", retries=1)
    assert summary["succeeded_count"] == 2
    assert summary["failed_count"] == 0
    assert (tmp_path / "manifests" / "download_manifest.json").exists()
