# 04 — Actual Codebase Walkthrough & Bug History

Every file path, function name, and line number below was verified directly against the final repository (`src/bearing_fault_detection/`, `23` Python modules, plus `app.py`, `scripts/`, `configs/`, `tests/`).

---

## 1. Repository Map

```text
bearing-fault-detection/
├── app.py                        # Lightweight optional Streamlit demo UI (3 Tabs + Sidebar)
├── configs/
│   ├── baseline_v1.yaml          # Exact preserved v1 baseline config (5 kHz LP, 12-fold B)
│   ├── default.yaml              # Primary config (identical to baseline_v1.yaml)
│   └── phase6_ablation.yaml      # Phase 6 A-F ablation, SK, geometry, perturbation config
├── src/bearing_fault_detection/  # 23 modular Python files
├── scripts/
│   ├── run_pipeline.py           # Convenience wrapper for bearing-fd run-all
│   ├── run_phase6_ablation.py    # Multi-worker runner for Phase 6 A-F suite
│   └── complete_phase6_outputs.py# Parallel finisher reusing saved ablation CSV + models
├── tests/                        # 18 test modules (111 tests total)
├── data/
│   ├── raw/                      # 64 official CWRU DE .mat files (gitignored)
│   ├── raw_fe/                   # 30 official CWRU FE SKF 6203-2RS .mat files (gitignored)
│   ├── manifests/                # Committed SHA-256, validation, and split-audit manifests
│   └── processed/features.csv    # 4,643 x 36 feature table (gitignored)
├── baselines/v1_baseline/        # Immutable v1 snapshot (reports, figures, hashes, config)
├── artifacts/                    # Saved .joblib + .meta.json bundles (gitignored)
├── reports/                      # v1 reports/PNGs + reports/phase6/ ablation CSV/JSON/PNGs
└── docs/                         # Research, audits, reproducibility, release & learning docs
```

---

## 2. Core Modules Reference (Exact Line Numbers)

| Module | Key Classes / Functions | Inputs → Outputs |
|---|---|---|
| `config.py` (352L) | `load_config` (L251), `validate_config` (L145), `_is_real_int` (L141) | YAML path → validated `ProjectConfig` (blocks `bool` ints, overlapping bands, empty grids) |
| `cwru_catalog.py` (230L) | `CatalogEntry` (L35), `build_cwru_catalog` (L90) | flags → `64` official CWRU DE descriptors (4 Normal + 52 SKF + 8 NTN) |
| `acquisition.py` (166L) | `download_file` (L47), `download_catalog` (L123) | catalog → atomic `.tmp`→rename `.mat` downloads + `download_manifest.json` |
| `data_loader.py` (282L) | `resolve_cwru_signal_key` (L88), `load_cwru_mat` (L122), `load_generic_signal_file` (L196), `compute_signal_sha256` (L48) | `.mat`/`.csv`/`.npy` → `RawRecording` (1-D `float64`, SHA-256, RPM) |
| `validation.py` (287L) | `validate_dataset` (L43), `ExclusionRecord` (L23) | catalog + raw dir → `ValidationResult`, `dataset_manifest.csv`, `validation_report.json` |
| `preprocessing.py` (226L) | `validate_window_params` (L41), `resample_signal` (L58), `apply_matched_lowpass` (L99), `segment_recording` (L118) | `RawRecording` → `list[SignalWindow]` + `rejected_count` |
| `features.py` (423L) | `compute_rms` (L119), `compute_kurtosis` (L131), `compute_single_sided_spectrum` (L149), `extract_time_domain_features` (L197), `extract_frequency_domain_features` (L267), `extract_features_table` (L413) | `list[SignalWindow]` → `DataFrame` (14 metadata + 22 active features) |
| `envelope.py` (485L) | `validate_bandpass_params` (L63), `_cached_bandpass_sos` (L92), `bandpass_filter_signal` (L108), `compute_analytic_envelope` (L146), `compute_spectral_kurtosis_profile` (L202), `select_resonance_band_from_training` (L309), `extract_envelope_features` (L377) | signal + band → envelope, spectrum, 9 features, training-only SK band |
| `physics_features.py` (404L) | `BearingGeometry` (L39), `resolve_bearing_geometry` (L104), `compute_characteristic_frequencies` (L142), `frequency_tolerance_hz` (L152), `extract_physics_frequency_features` (L215), `extract_order_normalized_features` (L347) | spectra + geometry + RPM → 19 dimensionless `phys_*` + 10 `order_env_*` features |
| `robust_features.py` (89L) | `extract_robust_time_features` (L25) | 1-D window → 8 overflow-safe robust & dimensionless time features |
| `phase6_features.py` (295L) | `feature_set_requirements` (L48), `get_phase6_feature_columns` (L82), `extract_phase6_features_table` (L243) | windows + set `A–F` → exact shared train/inference `DataFrame` |
| `splitting.py` (314L) | `assert_features_are_clean` (L50), `verify_split_leakage` (L65), `make_protocol_a_split` (L130), `make_protocol_b_splits` (L172), `make_protocol_c_leaky_split` (L257), `write_split_audit_manifest` (L292) | `DataFrame` → leakage-audited `DataSplit`s + `split_audit.json` |
| `models.py` (225L) | `build_base_estimators` (L39), `train_models_on_split` (L88) | `train_df` → Dummy, RF, `StratifiedGroupKFold`-tuned & calibrated RBF SVM |
| `ablation.py` (1577L) | `compute_recording_balanced_weights` (L144), `compute_calibration_metrics` (L163), `evaluate_abstention_curve` (L203), `_WeightedSVMPipeline` (L246), `train_variant_models` (L268), `run_phase6_ablation` (L1320) | full Phase 6 A–F, robustness, calibration, abstention, FE transfer |
| `evaluation.py` (257L) | `wilson_95_ci` (L75), `evaluate_trained_model` (L151) | `TrainedModel` + splits → window & recording metrics, CMs, errors |
| `persistence.py` (227L) | `save_model_bundle` (L51), `load_model_bundle` (L128) | `TrainedModel` ↔ `.joblib` + `schema v1/v2` `.meta.json` + SHA-256 check |
| `predict.py` (299L) | `validate_feature_schema` (L54), `_load_geometry_input` (L67), `predict_recording` (L104) | input file + bundle → `PredictionResult` (refuses silent guesses!) |
| `cli.py` (612L) | `run_experiments` (L206), `build_parser` (L444), `main` (L517) | `bearing-fd` CLI subcommands |
| `demo_service.py` (717L) | `discover_trusted_models` (L179), `validate_upload_bytes` (L280), `run_demo_analysis` (L341), `build_prediction_report_json` (L630) | backend service strictly reusing core pipeline for `app.py` |
| `visualization.py` (339L) & `reporting.py` (226L) | plot helpers + `write_experiment_reports` (L62) | `EvaluationResult`s → 8 PNGs, CSVs, JSON, Markdown |

---

## 3. Complete Journey of `108.mat` (`IR007_3`) — File to Final Prediction

Trace running:
```powershell
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/E_scale_invariant_robust/random_forest_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE
```

1. **CLI parse (`cli.py:517`):** Parses `--input`, `--model`, `--sampling-rate 12000`, `--bearing-model SKF_6205_2RS_DE`, then calls `predict_recording()` (`predict.py:104`).
2. **Verify & load model (`persistence.py:128`):** Checks `.meta.json` exists, `schema_version` is integer `2` (not `bool`), validates unique non-empty `feature_columns`, computes SHA-256 of `.joblib` and compares to `model_sha256`, deserializes with `joblib.load`, and cross-checks `estimator.classes_` and `n_features_in_`.
3. **Validate requirements (`predict.py:145–210`):** Cross-checks `requires_rpm` and `requires_bearing_geometry` against `feature_set_requirements("E_scale_invariant_robust")`, checks `envelope_band_hz = [3500, 4500]` lies below `lowpass_cutoff_hz = 5000.0`, resolves `SKF_6205_2RS_DE` (`Z=9, d=0.3126, D=1.537`).
4. **Load `.mat` (`data_loader.py:122`):** Calls `scipy.io.loadmat("108.mat")`, finds `X108_DE_time` (`122,917` samples) and **`X108RPM = 1721.0`** (`rpm_source = "mat_file"`), flattens to 1-D `float64`, hashes bytes with SHA-256.
5. **Preprocess & segment (`preprocessing.py:118`):** `fs == target_fs (12000)` → no resampling. Applies 8th-order zero-phase `5,000 Hz` Butterworth low-pass (`sosfiltfilt`). Slices into **`119` windows** (`len=2048`, `hop=1024`, `0` rejected) and subtracts per-window mean.
6. **Extract 53 features (`phase6_features.py:243`):** For each window, computes time/FFT baseline ratios, `robust_features`, bandpass `[3500, 4500] Hz` Hilbert envelope (`envelope.py:146`), fixed-RPM order features (`f / (1721/60)`), and SKF `6205` characteristic defect ratios (`BPFO=102.8`, `2×BSF=135.2`, `BPFI=155.3 Hz`). Verifies exact feature order via `validate_feature_schema`.
7. **Predict & aggregate (`predict.py:255–290`):** Runs `bundle.estimator.predict(X)` and `predict_proba(X)` across all `119` windows, averages probabilities, picks `argmax` → **`InnerRace` (`119/119` votes, `mean_prob ≈ 0.918` on `E` RF)**. Returns `PredictionResult` JSON.

---

## 4. Major Bugs Discovered, Diagnosed, Fixed & Tested

| # | Bug Discovered | How Found | Root Cause | Fix & Regression Test |
|---|---|---|---|---|
| **1** | `99.mat` rejected as ambiguous | Real-data validation | Official file stores stale `X098_DE_time` alongside `X099_DE_time` (corr `-0.086`) | `resolve_cwru_signal_key` picks `X{int(stem):03d}_{sensor}_time`; tested in `test_real_data_smoke.py` |
| **2** | SVM `CalibratedClassifierCV(cv=3)` misclassified `346` train OR windows | Technical audit | Default `cv=3` ran unshuffled contiguous `StratifiedKFold`, leaking overlapping sorted windows across calibration folds | Switched both tuning & calibration to `StratifiedGroupKFold` (`models.py:155, 198`); tested in `test_models_and_persistence.py` |
| **3** | `GroupKFold(3)` dropped entire `Normal` class from 1 CV fold | Technical audit | `GroupKFold` ignores labels when balancing window counts | Switched to `StratifiedGroupKFold` (`models.py:155`); asserted every class in every CV fold |
| **4** | `mean` residual (`~1e-17`) inflated to unit variance by `StandardScaler` | Technical audit | Per-window DC removal left IEEE-754 dust | `include_mean: bool = False` default (`features.py:63`); Config rejects `drop_dc_offset + include_mean` |
| **5** | Float64 overflow on `1e200` / `1e308` signals | Adversarial QA & principal audit | Squaring raw values & `np.ptp(1e308)` overflowed `float64` | Scale by `max(|centered|)` first + `np.all(arr == arr[0])` (`envelope.py:124`); `test_features_math.py`, `test_principal_audit_regressions.py` |
| **6** | `Normal` vs fault `[5.5–6.0 kHz]` `30×` filter asymmetry | Scientific validity review | `resample_poly` transition width differed from DAT hardware rolloff | Matched `5,000 Hz` zero-phase Butterworth LP on ALL recordings (`preprocessing.py:99`) |
| **7** | `CalibratedClassifierCV(Pipeline)` ignored `sample_weight` | Phase 6 pre-run probe | `sklearn` warned Pipeline doesn't accept `sample_weight` directly | Added `_WeightedSVMPipeline` (`ablation.py:246`) forwarding `svc__sample_weight` |
| **8** | Abstention `selF1 ≈ 0.50` bug | Inspecting Phase 6 output | Caller passed YAML class order `['Normal','InnerRace','Ball','OuterRace']` instead of alphabetical `estimator.classes_` | Fixed to `est.classes_` + added `test_abstention_alphabetical_estimator_classes_regression` |
| **9** | STFT Spectral Kurtosis mixture bias (`max SK = 3.57` on stationary Gaussian mix) | Principal-engineer audit | Pooling `|X|^2` and `|X|^4` across heterogeneous classes inflated kurtosis | Defaulted `pooling="per_window_mean"` (`envelope.py:206`); `test_spectral_kurtosis_per_window_eliminates_stationary_mixture_bias` |
| **10** | `schema_version: true` (`bool == 1`) & tampered `v2` sidecar flags | Principal-engineer audit | Python `bool` subclasses `int`; `predict.py` trusted sidecar flags | Rejected `bool`, cross-checked `feature_set_requirements` & `envelope_band_hz` vs LP cutoff; `test_principal_audit_regressions.py` |
| **11** | Windows CRLF broke SHA-256 baseline test in `git archive` checkout | Release clean-checkout test | `core.autocrlf=true` converted LF→CRLF | Added `.gitattributes` enforcing LF + normalized test hash (`5ee8168`) |
| **12** | Streamlit dark-mode white-on-white metric cards & spurious `1730` RPM warning | Live browser visual audit | Hardcoded `#f6f8fa` card bg; `approx_rpm=1730` overrode embedded `1721` | Theme-aware CSS, `2×2` grid, `approx_rpm=None` for files with embedded RPM |

*(Next: [05_experimental_results.md](05_experimental_results.md))*
