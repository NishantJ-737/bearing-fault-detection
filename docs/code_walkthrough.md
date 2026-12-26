# Code Walkthrough

This walkthrough explains each module in `src/bearing_fault_detection/` in plain, beginner-friendly language: what it does, its key functions, inputs, outputs, and why key design choices were made.

## 1. Execution Flow Overview

When you run `bearing-fd run-all` (or `python scripts/run_pipeline.py`), execution flows straight down the pipeline:

1. `config.py` loads and validates `configs/default.yaml`.
2. `cwru_catalog.py` supplies the verified list of official CWRU `.mat` URLs and metadata.
3. `acquisition.py` downloads each `.mat` file atomically with retries and SHA-256 hashing.
4. `data_loader.py` reads MATLAB files and extracts the `DE` vibration array and optional `RPM`.
5. `validation.py` checks file/signal integrity, catches duplicates, logs exclusions, and saves `dataset_manifest.csv` and `validation_report.json`.
6. `preprocessing.py` handles NaN/Inf policy, anti-aliased resampling (`48 kHz → 12 kHz` for Normal baseline files), DC-offset removal, and fixed-length window segmentation with full provenance.
7. `features.py` computes 9 active time-domain features (`mean` excluded by default when `drop_dc_offset=true` to avoid scaling `~1e-17` residuals) and 13 Hann-windowed FFT frequency-domain features (22 total) while keeping metadata columns strictly separated.
8. `splitting.py` creates Protocol A (recording-level), Protocol B (Leave-One-Fault-Size-Out), and Protocol C (deliberately leaky diagnostic baseline), runs automated leakage assertions, and writes `split_audit.json`.
9. `models.py` trains `DummyClassifier`, `RandomForestClassifier`, and `Pipeline(StandardScaler, SVC)` strictly on training data using `StratifiedGroupKFold` CV, then wraps the selected SVM pipeline in group-aware `CalibratedClassifierCV`.
10. `evaluation.py` computes window-level and recording-level metrics, confusion matrices, timings, and misclassified-recording error analysis.
11. `persistence.py` saves model bundles (`.joblib` + `.meta.json` sidecar containing schema, versions, and SHA-256 checksum).
12. `visualization.py` and `reporting.py` generate PNG figures, CSV tables, JSON results, and Markdown reports.
13. `predict.py` reloads a verified bundle and predicts bearing condition on a new `.mat`, `.csv`, or `.npy` recording using identical preprocessing and feature extraction.

## 2. Module-by-Module Guide

### `config.py`
- **Key types/functions:** `ProjectConfig`, `load_config(path)`, `validate_config(cfg)`.
- **Inputs/outputs:** YAML file path → immutable dataclass tree with `to_dict()` and `resolve_path()`.
- **Why this design:** Frozen dataclasses catch typos early and fail fast if invalid values (like `overlap >= 1.0`, band frequencies exceeding Nyquist, or unknown `nan_policy`) appear in a config file.

### `cwru_catalog.py`
- **Key types/functions:** `CatalogEntry`, `SKF_6205_DEFECT_MULTIPLIERS`, `build_cwru_catalog(...)`.
- **What it defines:** Verified official CWRU file IDs (`97–100`, `105–261`, `3001–3008`) separating:
  - 40 primary balanced SKF recordings (`Normal`, `IR`, `Ball`, `OR@6:00` across `0.007"`, `0.014"`, `0.021"`, loads `0–3 HP`),
  - 16 off-center outer-race recordings (`@3:00`, `@12:00` — unavailable for `0.014"`),
  - 8 NTN `0.028"` recordings (different bearing make and depth `0.050"`, no outer race).

### `acquisition.py`
- **Key functions:** `compute_file_sha256(path)`, `download_file(entry, dest_dir, ...)`, `download_catalog(...)`.
- **Reliability design:** Streams downloads to a `.mat.tmp` file, validates with `scipy.io.loadmat` before renaming into place, skips verified cached files, and writes `data/manifests/download_manifest.json`.

### `data_loader.py`
- **Key types/functions:** `RawRecording`, `resolve_cwru_signal_key(keys, sensor_channel, file_stem)`, `load_cwru_mat(...)`, `load_generic_signal_file(...)`.
- **Important real-data details:**
  - `99.mat` contains **both** `X098_DE_time` (stale variable left in MATLAB workspace) and `X099_DE_time`. When `file_stem` is numeric (`"99"`), `resolve_cwru_signal_key` picks `X099_DE_time`. If multiple keys exist and none match the filename, it still raises `DataLoadError`.
  - `3001.mat`–`3008.mat` use variable prefixes like `X056_DE_time` and `X051_DE_time` instead of `X3001_DE_time`, so suffix matching (`*_DE_time`) resolves them safely.
  - `compute_signal_sha256` hashes contiguous `float64` signal bytes so renamed duplicates are still detected.

### `validation.py`
- **Key types/functions:** `ExclusionRecord`, `ValidationResult`, `validate_dataset(...)`.
- **What it checks:** Missing files, corrupt/invalid `.mat`, unsupported sampling rates, sampling-rate mismatches (when resampling disabled), invalid/inconsistent labels, exact duplicate signal hashes, NaN/Inf counts, missing RPM keys, non-primary subset exclusions, and class imbalance ratio. Outputs `dataset_manifest.csv` and `validation_report.json`.

### `preprocessing.py`
- **Key types/functions:** `SignalWindow`, `validate_window_params`, `resample_signal`, `segment_recording`.
- **Important DSP details:**
  - `resample_signal` uses `scipy.signal.resample_poly`, which applies an anti-aliasing FIR low-pass filter before downsampling (critical for `48 kHz → 12 kHz` so energy above 6 kHz does not fold back as false aliasing peaks!).
  - `segment_recording` is **stateless across windows and recordings** — it never computes dataset-wide mean or std. Per-window DC removal (`chunk - mean(chunk)`) removes sensor bias before RMS and FFT.
  - `nan_policy` supports `"reject_window"` (default), `"reject_recording"`, or `"linear_interpolate"`.

### `features.py`
- **Key constants/functions:** `METADATA_COLUMNS`, `TIME_FEATURE_DEFINITIONS`, `FeatureConfig`, `compute_rms`, `compute_kurtosis`, `compute_single_sided_spectrum`, `extract_time_domain_features`, `extract_frequency_domain_features`, `extract_features_table`.
- **Numerical safety:**
  - `compute_rms` and `compute_single_sided_spectrum` normalize by `max(|x|)` before squaring/FFT to prevent overflow on extreme amplitudes (e.g., `1e200`) and avoid underflow on tiny amplitudes (`1e-200`).
  - Constant/zero signals safely return `kurtosis=0.0` (Fisher) or `3.0` (Pearson), `skewness=0.0`, `crest_factor=0.0`, `fft_spectral_entropy=0.0`.
  - Frequency bins exclude DC (index 0) for vibration dynamics; upper Nyquist band edge is inclusive so every AC bin is counted exactly once and band ratios sum to `1.0`.

### `splitting.py`
- **Key types/functions:** `DataSplit`, `LeakageError`, `assert_features_are_clean`, `verify_split_leakage`, `make_protocol_a_split`, `make_protocol_b_splits`, `make_protocol_c_leaky_split`, `write_split_audit_manifest`.
- **How leakage checks work:**
  - Blocks any metadata/target column name (`recording_id`, `fault_diameter_in`, `motor_load_hp`, `rpm`, etc.) from entering `feature_columns`.
  - Asserts `train_recordings ∩ test_recordings == ∅` and `train_source_hashes ∩ test_source_hashes == ∅`.
  - In Protocol B, asserts the held-out fault diameter never appears in `train_df` and Normal recordings are split strictly by `motor_load_hp`.
  - Protocol C sets `leaky_diagnostic=True`; calling `verify_split_leakage(split_c)` without `allow_leaky_diagnostic=True` intentionally raises `LeakageError`.

### `models.py`
- **Key types/functions:** `TrainedModel`, `build_base_estimators`, `train_models_on_split`.
- **Key choices:**
  - `DummyClassifier(strategy="most_frequent")` sets the class-imbalance chance floor.
  - `RandomForestClassifier(class_weight="balanced", random_state=42)` handles nonlinear interactions and exposes feature importances.
  - `Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))])` guarantees scaling parameters are learned strictly inside each CV training fold and final training fit.
  - `GridSearchCV(..., scoring="f1_macro", cv=StratifiedGroupKFold(...))` tunes hyperparameters strictly on training recordings while preserving all classes in every fold. *(Note: grouping by `recording_id` does not isolate the same physical bearing across motor loads inside Protocol B CV — see `docs/final_verification_report.md`.)*

### `evaluation.py`
- **Key types/functions:** `EvaluationResult`, `evaluate_trained_model`.
- **Details:** Resets `test_df` index defensively so sliced DataFrames with non-contiguous indices never mis-align with NumPy `y_pred` arrays. Computes both window-level and recording-level metrics (mean probability aggregation across all windows of each `.mat` recording) plus per-recording error analysis (`window_vote_counts`, true vs predicted label, diameter, load).

### `persistence.py` & `predict.py`
- **Key types/functions:** `save_model_bundle`, `load_model_bundle`, `validate_feature_schema`, `predict_recording`.
- **Safety & parity:** Every saved `.joblib` model has a companion `.meta.json` recording `model_sha256`, exact `feature_columns` ordering, `preprocessing` dict, `features` dict, `target_sampling_rate_hz`, and library versions. `load_model_bundle` verifies SHA-256 before calling `joblib.load`. `predict_recording` reads those exact settings so inference preprocessing always matches training.

### `visualization.py`, `reporting.py`, `cli.py`
- `visualization.py` forces Matplotlib's non-interactive `Agg` backend so plots render cleanly on headless servers and CI without a display.
- `reporting.py` writes `model_comparison.csv`, `unseen_fault_size_results.csv`, `experiment_summary.json`, and `experiment_report.md` using pure Python Markdown formatting (no extra `tabulate` dependency).
- `cli.py` exposes `download`, `validate`, `extract-features`, `train`, `evaluate`, `report`, `predict`, and `run-all` via `argparse`.
