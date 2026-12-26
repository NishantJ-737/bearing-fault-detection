# System Architecture

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A["Official CWRU<br/>.mat Downloads"] --> B["acquisition.py<br/>Download + SHA-256"]
    B --> C["data_loader.py<br/>Parse .mat + DE Signal"]
    C --> D["validation.py<br/>Integrity + Manifest + Exclusions"]
    D --> E["preprocessing.py<br/>Resample + Clean + Windowing"]
    E --> F["features.py<br/>Time-Domain + FFT Features"]
    F --> G["splitting.py<br/>Protocol A / B / C + Leakage Checks"]
    G --> H["models.py<br/>Dummy / RF / SVM + StratifiedGroupKFold CV"]
    H --> I["evaluation.py<br/>Window + Recording Metrics"]
    H --> J["persistence.py<br/>Model Bundle + Schema + Checksum"]
    I --> K["visualization.py & reporting.py<br/>Plots + JSON/CSV/MD Reports"]
    J --> L["predict.py & cli.py<br/>Inference on New Recordings"]
```

## 2. Module Responsibilities

| Module | Single Responsibility | Key Inputs → Outputs |
|--------|----------------------|---------------------|
| `config.py` | Load and validate YAML configuration into typed dataclasses | `configs/default.yaml` → `ProjectConfig` |
| `logging_utils.py` | Configure consistent console/file logging without swallowing errors | log level, optional path → `logging.Logger` |
| `cwru_catalog.py` | Verified catalog of official CWRU file IDs, URLs, bearing types, loads, RPMs, fault sizes, and positions | constants → `list[CatalogEntry]` |
| `acquisition.py` | Download `.mat` files with retries, timeouts, atomic temp writes, and SHA-256 recording | catalog, raw dir → download summary JSON |
| `data_loader.py` | Load MATLAB `.mat` files safely, resolve `DE` vibration key and optional `RPM` key, compute raw signal hash | `.mat` path → `RawRecording` |
| `validation.py` | Validate recordings (missing, corrupt, empty, non-1D, NaN/Inf, duplicates, sampling rate, labels, imbalance); write `dataset_manifest.csv` and `validation_report.json` | catalog + raw dir → `ValidationResult` |
| `preprocessing.py` | Enforce NaN/Inf policy, optional anti-aliased `resample_poly`, DC-offset removal, and fixed-length window segmentation while preserving provenance | `RawRecording` → `list[SignalWindow]` |
| `features.py` | Extract documented time-domain and Hann-windowed FFT features with explicit metadata/feature column separation | `SignalWindow` → `dict[str, float]` / `DataFrame` |
| `splitting.py` | Build Protocol A (recording-level), Protocol B (LOFSO unseen fault size), and Protocol C (naive random contrast) splits; execute automated leakage assertions; export audit JSON | feature `DataFrame` → `SplitBundle` |
| `models.py` | Build `DummyClassifier`, `RandomForestClassifier`, and `Pipeline(StandardScaler, SVC)`; run training-only `StratifiedGroupKFold` grid search with deterministic seeds | training `(X, y, groups)` → `TrainedModel` |
| `evaluation.py` | Compute window-level and recording-level (majority vote / mean probability) metrics, confusion matrices, error analysis, and runtime timing | `TrainedModel`, test splits → `EvaluationResult` |
| `persistence.py` | Save/load model bundles containing estimator, config snapshot, feature schema, classes, package versions, and SHA-256 sidecar integrity check | `TrainedModel` ↔ `.joblib` + `.meta.json` |
| `predict.py` | Load verified model bundle, preprocess compatible `.mat` / `.csv` / `.npy` input identically to training, validate schema, return window- and recording-level prediction | file path + bundle → `PredictionResult` |
| `visualization.py` | Render Matplotlib figures (non-interactive `Agg` backend): class distribution, waveforms, FFT spectra, confusion matrices, RF feature importances, known vs unseen comparison | data/results → PNG figures |
| `reporting.py` | Write structured JSON, CSV comparison tables, and readable Markdown experiment report | experiment results → `reports/*` |
| `cli.py` | Expose unified `argparse` CLI (`download`, `validate`, `extract-features`, `train`, `evaluate`, `predict`, `report`, `run-all`) | CLI args → exit code & outputs |

## 3. Key Architectural Principles

1. **Leakage Prevention by Construction:**
   - Every row in the feature table carries provenance columns (`recording_id`, `source_hash`, `fault_diameter_in`, `motor_load_hp`, `outer_race_pos`, `bearing_make`, `window_index`) kept strictly separate from `FEATURE_COLUMNS`.
   - `splitting.py` assigns **whole `.mat` recordings** (or exact-duplicate hash groups) to partitions and runs automated assertions (`assert_no_leakage`) before returning any split.
   - `preprocessing.py` and `features.py` are strictly stateless per window (except documented anti-aliased resampling using known physical `fs`). No statistic is ever computed across windows or across dataset partitions.
   - Feature scaling (`StandardScaler`) lives **inside** the `scikit-learn` `Pipeline` so CV folds and final fitting learn scaling parameters strictly from training rows.
2. **Single Source of Truth for Preprocessing & Schema:**
   - Trained model bundles store `window_length`, `overlap`, `target_sampling_rate_hz`, `drop_dc_offset`, `nan_policy`, `fft_window`, `kurtosis_fisher`, `kurtosis_bias`, `frequency_bands_hz`, and the exact ordered `feature_columns`.
   - `predict.py` reads that saved metadata and refuses mismatched inputs or schemas with explicit error messages.
3. **Resilience & Simplicity:**
   - Atomic file writes on download (`.tmp` → rename) prevent half-written `.mat` files.
   - Integrity check (`SHA-256` sidecar) before `joblib.load` guards against accidental corruption/tampering (while explicitly documenting that `joblib`/pickle files should only ever be loaded from trusted sources).
   - Pure standard scientific Python stack (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `PyYAML`, `requests`, `joblib`).
