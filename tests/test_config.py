"""Tests for YAML config loading and validation invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from bearing_fault_detection.config import ConfigError, ProjectConfig, load_config, validate_config


def test_load_repo_default_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.project.random_seed == 42
    assert cfg.dataset.target_sampling_rate_hz == 12000
    assert cfg.preprocessing.window_length == 2048
    assert cfg.preprocessing.overlap == 0.5
    as_dict = cfg.to_dict()
    assert as_dict["features"]["fft_window"] == "hann"
    assert isinstance(as_dict["splitting"]["protocol_b_fault_sizes"], list)


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "- a\n- b\n",
        "project: [invalid",
        "unknown_section: {x: 1}\n",
        "preprocessing:\n  window_length: 1\n",
        "preprocessing:\n  overlap: 1.0\n",
        "preprocessing:\n  overlap: -0.1\n",
        "preprocessing:\n  nan_policy: drop_all\n",
        "features:\n  fft_window: kaiser\n",
        "features:\n  include_mean: true\npreprocessing:\n  drop_dc_offset: true\n",
        "preprocessing:\n  lowpass_cutoff_hz: 5000\nfeatures:\n  frequency_bands_hz: [[0, 6000]]\n",
        "preprocessing:\n  lowpass_cutoff_hz: 6000\n",
        "features:\n  frequency_bands_hz: [[0, 7000]]\n",
        "features:\n  frequency_bands_hz: [[500, 100]]\n",
        "dataset:\n  sensor_channel: XYZ\n",
        "dataset:\n  target_sampling_rate_hz: -100\n",
        "splitting:\n  cv_folds: 1\n",
        "splitting:\n  protocol_c_test_size: 1.5\n",
        "models:\n  classes: [Normal, Normal]\n",
    ],
)
def test_invalid_configs_rejected(tmp_path: Path, content: str) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_resolve_path_handles_spaces(tmp_path: Path) -> None:
    cfg = ProjectConfig()
    spaced = tmp_path / "dir with spaces"
    resolved = cfg.resolve_path("data/raw", base_dir=spaced)
    assert resolved == spaced / "data/raw"
    assert cfg.resolve_path(str(spaced / "abs")).is_absolute()
    assert validate_config(cfg) is cfg
