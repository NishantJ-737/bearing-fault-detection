"""Configuration dataclasses and YAML loader with strict validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_NAN_POLICIES = {"reject_window", "reject_recording", "linear_interpolate"}
VALID_FFT_WINDOWS = {"hann", "hamming", "blackman", "rect"}
VALID_SENSORS = {"DE", "FE", "BA"}


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


@dataclass(frozen=True)
class ProjectSection:
    name: str = "bearing-fault-detection"
    random_seed: int = 42


@dataclass(frozen=True)
class PathsSection:
    raw_data_dir: str = "data/raw"
    manifests_dir: str = "data/manifests"
    processed_dir: str = "data/processed"
    artifacts_dir: str = "artifacts"
    reports_dir: str = "reports"


@dataclass(frozen=True)
class DatasetSection:
    subset: str = "cwru_12k_de_skf"
    sensor_channel: str = "DE"
    target_sampling_rate_hz: int = 12000
    include_off_center_outer_race: bool = False
    include_ntn_028_transfer: bool = True
    normal_source_sampling_rate_hz: int = 48000
    fault_source_sampling_rate_hz: int = 12000
    download_timeout_sec: int = 45
    download_retries: int = 3


@dataclass(frozen=True)
class PreprocessingSection:
    window_length: int = 2048
    overlap: float = 0.5
    nan_policy: str = "reject_window"
    drop_dc_offset: bool = True
    allow_resampling: bool = True
    lowpass_cutoff_hz: float | None = None


@dataclass(frozen=True)
class FeaturesSection:
    fft_window: str = "hann"
    kurtosis_fisher: bool = True
    kurtosis_bias: bool = True
    include_mean: bool = False
    frequency_bands_hz: tuple[tuple[float, float], ...] = (
        (0.0, 500.0),
        (500.0, 1500.0),
        (1500.0, 3000.0),
        (3000.0, 6000.0),
    )


@dataclass(frozen=True)
class SplittingSection:
    protocol_a_test_loads: tuple[int, ...] = (3,)
    cv_folds: int = 3
    protocol_b_fault_sizes: tuple[float, ...] = (0.007, 0.014, 0.021)
    protocol_b_normal_test_loads: tuple[int, ...] = (3,)
    protocol_b_rotate_normal_loads: bool = False
    protocol_c_test_size: float = 0.25


@dataclass(frozen=True)
class ModelsSection:
    classes: tuple[str, ...] = ("Normal", "InnerRace", "Ball", "OuterRace")
    rf_param_grid: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2],
        }
    )
    svm_param_grid: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "C": [0.5, 1.0, 10.0, 50.0],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf"],
        }
    )


@dataclass(frozen=True)
class ProjectConfig:
    project: ProjectSection = field(default_factory=ProjectSection)
    paths: PathsSection = field(default_factory=PathsSection)
    dataset: DatasetSection = field(default_factory=DatasetSection)
    preprocessing: PreprocessingSection = field(default_factory=PreprocessingSection)
    features: FeaturesSection = field(default_factory=FeaturesSection)
    splitting: SplittingSection = field(default_factory=SplittingSection)
    models: ModelsSection = field(default_factory=ModelsSection)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dict."""
        data = asdict(self)
        data["features"]["frequency_bands_hz"] = [
            [float(low), float(high)] for low, high in self.features.frequency_bands_hz
        ]
        data["splitting"]["protocol_a_test_loads"] = list(self.splitting.protocol_a_test_loads)
        data["splitting"]["protocol_b_fault_sizes"] = list(self.splitting.protocol_b_fault_sizes)
        data["splitting"]["protocol_b_normal_test_loads"] = list(
            self.splitting.protocol_b_normal_test_loads
        )
        data["models"]["classes"] = list(self.models.classes)
        return data

    def resolve_path(self, relative_or_abs: str, base_dir: Path | None = None) -> Path:
        """Resolve a configured path relative to base_dir (or cwd if omitted)."""
        path = Path(relative_or_abs)
        if path.is_absolute():
            return path
        return (base_dir or Path.cwd()) / path


def _validate_dict_section(raw: Any, section_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config section '{section_name}' must be a mapping.")
    return raw


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_config(cfg: ProjectConfig) -> ProjectConfig:
    """Validate logical invariants across all configuration sections."""
    if not _is_real_int(cfg.project.random_seed) or cfg.project.random_seed < 0:
        raise ConfigError("project.random_seed must be a non-negative integer (not bool).")

    if cfg.dataset.sensor_channel not in VALID_SENSORS:
        raise ConfigError(
            f"dataset.sensor_channel must be one of {sorted(VALID_SENSORS)}, "
            f"got {cfg.dataset.sensor_channel!r}."
        )
    for field_name, val in [
        ("dataset.target_sampling_rate_hz", cfg.dataset.target_sampling_rate_hz),
        ("dataset.normal_source_sampling_rate_hz", cfg.dataset.normal_source_sampling_rate_hz),
        ("dataset.fault_source_sampling_rate_hz", cfg.dataset.fault_source_sampling_rate_hz),
        ("dataset.download_timeout_sec", cfg.dataset.download_timeout_sec),
    ]:
        if not _is_real_int(val) or val <= 0:
            raise ConfigError(f"{field_name} must be a positive integer (not bool).")
    if not _is_real_int(cfg.dataset.download_retries) or cfg.dataset.download_retries < 1:
        raise ConfigError("dataset.download_retries must be an integer >= 1 (not bool).")

    if not _is_real_int(cfg.preprocessing.window_length) or cfg.preprocessing.window_length < 2:
        raise ConfigError("preprocessing.window_length must be an integer >= 2 (not bool).")
    if isinstance(cfg.preprocessing.overlap, bool) or not (
        0.0 <= float(cfg.preprocessing.overlap) < 1.0
    ):
        raise ConfigError("preprocessing.overlap must satisfy 0.0 <= overlap < 1.0.")
    if cfg.preprocessing.nan_policy not in VALID_NAN_POLICIES:
        raise ConfigError(
            f"preprocessing.nan_policy must be one of {sorted(VALID_NAN_POLICIES)}, "
            f"got {cfg.preprocessing.nan_policy!r}."
        )
    nyquist = cfg.dataset.target_sampling_rate_hz / 2.0
    if cfg.preprocessing.lowpass_cutoff_hz is not None:
        lp = cfg.preprocessing.lowpass_cutoff_hz
        if isinstance(lp, bool) or not isinstance(lp, (int, float)) or not (0.0 < float(lp) < nyquist):
            raise ConfigError(
                f"preprocessing.lowpass_cutoff_hz must satisfy 0 < cutoff < Nyquist ({nyquist} Hz), got {lp!r}."
            )

    if cfg.features.fft_window not in VALID_FFT_WINDOWS:
        raise ConfigError(
            f"features.fft_window must be one of {sorted(VALID_FFT_WINDOWS)}, "
            f"got {cfg.features.fft_window!r}."
        )
    if cfg.preprocessing.drop_dc_offset and cfg.features.include_mean:
        raise ConfigError(
            "features.include_mean=True cannot be combined with preprocessing.drop_dc_offset=True "
            "because the resulting mean is floating-point rounding noise (~1e-17)."
        )
    if not cfg.features.frequency_bands_hz:
        raise ConfigError("features.frequency_bands_hz cannot be empty.")
    effective_upper = (
        float(cfg.preprocessing.lowpass_cutoff_hz)
        if cfg.preprocessing.lowpass_cutoff_hz is not None
        else nyquist
    )
    for low, high in cfg.features.frequency_bands_hz:
        if low < 0 or high <= low:
            raise ConfigError(f"Invalid frequency band ({low}, {high}): require 0 <= low < high.")
        if high > effective_upper + 1e-9:
            raise ConfigError(
                f"Frequency band ({low}, {high}) exceeds effective upper limit {effective_upper} Hz."
            )
    sorted_bands = sorted(cfg.features.frequency_bands_hz, key=lambda b: (b[0], b[1]))
    for idx in range(1, len(sorted_bands)):
        if sorted_bands[idx][0] < sorted_bands[idx - 1][1]:
            raise ConfigError(
                f"Overlapping frequency bands detected: {sorted_bands[idx - 1]} and {sorted_bands[idx]}."
            )

    if not _is_real_int(cfg.splitting.cv_folds) or cfg.splitting.cv_folds < 2:
        raise ConfigError("splitting.cv_folds must be an integer >= 2 (not bool).")
    if isinstance(cfg.splitting.protocol_c_test_size, bool) or not (
        0.0 < float(cfg.splitting.protocol_c_test_size) < 1.0
    ):
        raise ConfigError("splitting.protocol_c_test_size must be in (0, 1).")
    if not cfg.splitting.protocol_b_fault_sizes:
        raise ConfigError("splitting.protocol_b_fault_sizes cannot be empty.")
    if not cfg.splitting.protocol_a_test_loads:
        raise ConfigError("splitting.protocol_a_test_loads cannot be empty.")
    if not cfg.splitting.protocol_b_normal_test_loads:
        raise ConfigError("splitting.protocol_b_normal_test_loads cannot be empty.")

    if len(cfg.models.classes) < 2:
        raise ConfigError("models.classes must contain at least 2 classes.")
    if len(set(cfg.models.classes)) != len(cfg.models.classes):
        raise ConfigError("models.classes cannot contain duplicates.")
    if not cfg.models.rf_param_grid:
        raise ConfigError("models.rf_param_grid cannot be empty.")
    if not cfg.models.svm_param_grid:
        raise ConfigError("models.svm_param_grid cannot be empty.")
    if "C" in cfg.models.svm_param_grid:
        for c_val in cfg.models.svm_param_grid["C"]:
            if isinstance(c_val, bool) or not isinstance(c_val, (int, float)) or float(c_val) <= 0.0:
                raise ConfigError(f"svm_param_grid.C values must be positive numbers, got {c_val!r}.")
    if "n_estimators" in cfg.models.rf_param_grid:
        for n_val in cfg.models.rf_param_grid["n_estimators"]:
            if not _is_real_int(n_val) or n_val < 1:
                raise ConfigError(
                    f"rf_param_grid.n_estimators values must be integers >= 1, got {n_val!r}."
                )

    return cfg


def load_config(path: str | Path) -> ProjectConfig:
    """Load a YAML config file into a validated ProjectConfig."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if raw is None:
        raise ConfigError(f"Configuration file is empty: {config_path}")
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a YAML mapping: {config_path}")

    project_raw = _validate_dict_section(raw.get("project"), "project")
    paths_raw = _validate_dict_section(raw.get("paths"), "paths")
    dataset_raw = _validate_dict_section(raw.get("dataset"), "dataset")
    prep_raw = _validate_dict_section(raw.get("preprocessing"), "preprocessing")
    feat_raw = _validate_dict_section(raw.get("features"), "features")
    split_raw = _validate_dict_section(raw.get("splitting"), "splitting")
    models_raw = _validate_dict_section(raw.get("models"), "models")

    allowed_sections = {
        "project",
        "paths",
        "dataset",
        "preprocessing",
        "features",
        "splitting",
        "models",
    }
    unknown = set(raw.keys()) - allowed_sections
    if unknown:
        raise ConfigError(f"Unknown configuration section(s): {sorted(unknown)}")

    try:
        bands_raw = feat_raw.get("frequency_bands_hz")
        bands = (
            tuple((float(b[0]), float(b[1])) for b in bands_raw)
            if bands_raw is not None
            else FeaturesSection.frequency_bands_hz
        )
        cfg = ProjectConfig(
            project=ProjectSection(**project_raw),
            paths=PathsSection(**paths_raw),
            dataset=DatasetSection(**dataset_raw),
            preprocessing=PreprocessingSection(**prep_raw),
            features=FeaturesSection(
                fft_window=feat_raw.get("fft_window", FeaturesSection.fft_window),
                kurtosis_fisher=bool(
                    feat_raw.get("kurtosis_fisher", FeaturesSection.kurtosis_fisher)
                ),
                kurtosis_bias=bool(feat_raw.get("kurtosis_bias", FeaturesSection.kurtosis_bias)),
                include_mean=bool(feat_raw.get("include_mean", FeaturesSection.include_mean)),
                frequency_bands_hz=bands,
            ),
            splitting=SplittingSection(
                protocol_a_test_loads=tuple(
                    int(x)
                    for x in split_raw.get(
                        "protocol_a_test_loads", SplittingSection.protocol_a_test_loads
                    )
                ),
                cv_folds=split_raw.get("cv_folds", SplittingSection.cv_folds),
                protocol_b_fault_sizes=tuple(
                    float(x)
                    for x in split_raw.get(
                        "protocol_b_fault_sizes", SplittingSection.protocol_b_fault_sizes
                    )
                ),
                protocol_b_normal_test_loads=tuple(
                    int(x)
                    for x in split_raw.get(
                        "protocol_b_normal_test_loads",
                        SplittingSection.protocol_b_normal_test_loads,
                    )
                ),
                protocol_b_rotate_normal_loads=bool(
                    split_raw.get(
                        "protocol_b_rotate_normal_loads",
                        SplittingSection.protocol_b_rotate_normal_loads,
                    )
                ),
                protocol_c_test_size=split_raw.get(
                    "protocol_c_test_size", SplittingSection.protocol_c_test_size
                ),
            ),
            models=ModelsSection(
                classes=tuple(str(c) for c in models_raw.get("classes", ModelsSection().classes)),
                rf_param_grid=dict(
                    models_raw.get("rf_param_grid", ModelsSection().rf_param_grid)
                ),
                svm_param_grid=dict(
                    models_raw.get("svm_param_grid", ModelsSection().svm_param_grid)
                ),
            ),
        )
    except (TypeError, ValueError, IndexError) as exc:
        raise ConfigError(f"Malformed configuration values in {config_path}: {exc}") from exc

    return validate_config(cfg)
