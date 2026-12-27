# Changelog

All notable changes to `bearing-fault-detection` are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.2.2] - 2026-12-27

Scientific review follow-up investigating the 20 synthetic-demo predictions (`8/20` matches, `0/20` parity mismatches vs CLI), fixing intermittent Streamlit PNG rerun races, adding on-demand official CWRU fetching (zero Git redistribution), readable sidebar labels, dynamic disagreement explanations, and responsive mobile CSS.

### Added
- **On-demand Official CWRU recording fetcher (`demo_service.py`, `app.py`):** New `Real CWRU (Official Fetch)` input mode fetches any of the 8 allowlisted official `https://engineering.case.edu/sites/default/files/*.mat` files directly into an isolated temp cache (`bearing_fd_cwru_cache`) only on explicit user click, enforcing `12 MB` max size and pinned SHA-256 verification against committed manifests (no CWRU redistribution in Git).
- **Dynamic synthetic-disagreement explainer (`demo_service.py`, `app.py`):** Compares `intended_class` vs model prediction transparently without hardcoding or tuning synthetic waveforms. Inspects the fitted `StandardScaler` inside calibrated pipelines to report exact `max |z|` shifts (explaining RBF kernel collapse `exp(-γ‖x − x_sv‖²) → 0` → bias intercept `Ball ~97.5%` on Phase 6E SVM) and real CWRU class median comparisons (`rms`, `kurtosis`, `fft_spectral_entropy`, `fft_dominant_freq_hz`). Also included in JSON/Markdown reports.
- **Regression tests (`tests/test_deployment_hardening.py`):** Verified `demo_service` vs CLI parity, RBF collapse explanation, short readable labels, zero `st.pyplot` calls, and official fetcher allowlist + SHA-256 tamper rejection.

### Changed & Fixed
- **Eliminated intermittent PNG 404 races (`app.py`):** Rendered OO Matplotlib figures to immutable PNG bytes (`io.BytesIO`, `dpi=130`, explicit `fig.clear()`) passed to `st.image(..., width="stretch")` instead of `st.pyplot(fig)`, and cached static benchmark PNG bytes via `@st.cache_data`.
- **Readable dropdown labels (`demo_service.py`):** Replaced long truncated sidebar strings with crisp labels (`Baseline RF — Time+FFT (22 feat)`, `Phase 6E RF — Scale-Inv (53 feat, Rec.)`, etc.) while keeping full IDs and SHA-256 digests in the caption and Run Provenance JSON.
- **Mobile/narrow layout & widget hygiene (`app.py`):** Added `@media (max-width: 768px)` CSS rules, clearly separated Synthetic Demo pipeline illustration from Tab 3 real CWRU benchmarks, and initialized `sampling_rate_hz`/`sensor_channel`/`rpm_input`/`bearing_geometry_choice` in Session State before rendering widgets to eliminate the Streamlit default-value warning.
- **Version bump:** `pyproject.toml` and `src/bearing_fault_detection/__init__.py` updated to `0.2.2`. Preserves `v0.1.0`, `v0.2.0`, and `v0.2.1` tags untouched.

## [0.2.1] - 2026-12-27

Patch release addressing minor UI warnings and updating authoritative dependency-advisory verification prior to public GitHub publication. Preserves `v0.1.0` and `v0.2.0` tags untouched.

### Fixed
- **Confidence-threshold rounding (`demo_service.py`):** Format low mean window confidence with 3 decimals (4 decimals when `>= 0.6995`) so values like `0.699` display as `(0.699 < 0.70)` rather than `(0.70 < 0.70)`.
- **Deprecated Streamlit layout arg (`app.py`):** Replaced all 7 `use_container_width=True` calls with `width="stretch"` and raised minimum Streamlit version to `streamlit>=1.50,<2.0` in both `pyproject.toml` (`[demo]`) and `requirements.txt`.
- **Tests:** Added `test_v021_confidence_rounding_and_no_deprecated_use_container_width` in `tests/test_deployment_hardening.py`.

### Verified
- Rechecked `Pillow 13.0.0` `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) against OSV (`modified 2026-12-22`, `last_affected: 13.0.0`), NVD (`CVSS 4.0 = 5.7 MEDIUM`, local vector `AV:L`, `Awaiting Analysis`), and live PyPI JSON (`13.0.0` latest; `13.1.0` not yet published). Confirmed non-exploitable via the `.mat/.csv/.npy` upload path (`PIL.ImageMath` unused).

## [0.2.0] - 2026-12-27

Prepared `bearing-fault-detection` for public deployment on **Streamlit Community Cloud** (`NishantJ-737/bearing-fault-detection`, Python `3.12`) with pinned maintainer-controlled model artifacts, clearly labeled synthetic demonstration signals, hardened upload preflights, and clean-checkout verification. Preserves `v0.1.0` tag and all historical experimental results untouched.

### Added
- **Pinned deployment model collection (`deploy/models/` + `deploy/model_manifest.json`, `1.19 MB` total):** 5 existing verified trained bundles (`v1_baseline_rf`, `v1_baseline_svm`, `phase6_d_rf`, `phase6_e_rf`, `phase6_e_svm`) with pinned `.joblib` + LF-normalized `.meta.json` SHA-256 digests and exact byte lengths. No retraining performed.
- **Clearly labeled synthetic demonstration signals (`src/bearing_fault_detection/synthetic_demo.py`):** 4 pure-NumPy physics-simulated waveforms (`Healthy`, `BPFO`, `BPFI`, `2xBSF`) for keyless cloud demonstration when raw CWRU `.mat` files are absent (excluded due to lack of formal CWRU redistribution license). Every label, UI banner, and exported report explicitly marks synthetic inputs as `NOT real CWRU`.
- **Streamlit Community Cloud config:** `.python-version` (`3.12`), `.streamlit/config.toml` (`maxUploadSize = 25`, `headless = true`, `enableXsrfProtection = true`, `gatherUsageStats = false`), and cloud-ready `requirements.txt` pinning `scikit-learn==1.10.0`, `joblib==1.6.0`, `streamlit>=1.40,<2.0`, and `-e .` for `src/`-layout installation.
- **Deployment documentation & tests:** `docs/deployment.md`, `docs/deployment_verification_report.md`, `tests/test_deployment_hardening.py` (pinned manifest dual-file tamper test, path traversal, MAT zlib bomb, HDF5, `.npy` header cap, CSV column cap, synthetic demos, concurrency isolation, stale-result clearing).
- **Optional Streamlit demo & beginner learning package (included on `main` since `v0.1.0`):** `app.py`, `src/bearing_fault_detection/demo_service.py`, `tests/test_demo_app.py`, and `docs/learning/` (9 study guides, 105 Q&As, 11 exercises with separate solutions).

### Changed & Hardened
- **`demo_service.py`:** Enforced `deploy/model_manifest.json` pinned verification in `load_deployment_models()` and immediately before `joblib.load()` (blocking dual `.joblib` + `.meta.json` replacement); added bounded MAT v5 `miCOMPRESSED` zlib decompression preflight (`128 MB` cap), HDF5/v7.3 rejection, header-only `.npy` size/object-dtype check (no Windows mmap handle leak), `1,000,000`-sample & `50`-CSV-column caps, RPM/sampling-rate upper bounds, runtime `scikit-learn` version mismatch warning, and control-character filename sanitization.
- **`app.py`:** Switched to `load_deployment_models()` (strict pinned manifest enforcement), replaced global `pyplot` state with thread-safe Matplotlib OO `Figure(...)`, cleared stale results immediately whenever model/source/parameters change, added `Synthetic Demo` mode (default when raw CWRU data is absent), cached read-only benchmark CSV loading, and enforced visible integrity/synthetic warnings.
- **`.github/workflows/ci.yml`:** Upgraded CI check job to install `.[dev,demo]`, lint `app.py`, type-check `app.py` with `mypy`, and execute `AppTest` + deployment hardening tests on `ubuntu-latest` and `windows-latest` Python `3.12`.
- **Version bump:** `pyproject.toml` and `src/bearing_fault_detection/__init__.py` updated to `0.2.0`.

## [0.1.0] - 2026-12-26

Initial public-release preparation of the verified baseline and physics-informed bearing fault detection pipeline on the official CWRU dataset.

### Added
- **End-to-end CWRU pipeline (`src/bearing_fault_detection/`):** atomic downloader with retries and SHA-256 manifests (`acquisition.py`), verified catalog of 64 official CWRU Drive-End `.mat` recordings (`cwru_catalog.py`), MATLAB loader with numeric-stem disambiguation for `99.mat` (`data_loader.py`), dataset validator and exclusion auditing (`validation.py`), stateless preprocessing with anti-aliased `48 → 12 kHz` polyphase resampling and matched `5,000 Hz` zero-phase Butterworth low-pass (`preprocessing.py`), and 22-feature time/FFT extraction (`features.py`).
- **Leakage-audited evaluation protocols (`splitting.py`, `models.py`, `evaluation.py`, `reporting.py`, `visualization.py`):**
  - Protocol A: recording-level holdout (`3 HP` unseen motor load; plus 4-load Leave-One-Load-Out sensitivity diagnostic).
  - Protocol B: 12-fold Leave-One-Fault-Size-Out (`0.007"`, `0.014"`, `0.021"` × 4 rotated Normal loads).
  - Protocol C: intentionally leaky random window split retained strictly as a diagnostic contrast.
  - Approximate Wilson score binomial 95% CIs at the recording level, `StratifiedGroupKFold` tuning, and group-aware Platt calibration.
- **Physics-informed improvements (Phase 6):**
  - Bandpass Hilbert envelope demodulation with SOS filter caching and training-only STFT Spectral Kurtosis band selection (`envelope.py`).
  - Verified bearing geometry presets (`SKF_6205_2RS_DE`, `SKF_6203_2RS_FE`; NTN geometry intentionally omitted because unpublished by CWRU), defect-frequency features (`BPFO`, `BPFI ± f_r`, `2×BSF`, `FTF`), and fixed-RPM shaft-order normalization (`physics_features.py`).
  - Overflow-safe robust and dimensionless shape/impulse features (`robust_features.py`).
  - Shared `A–F` ablation extractor (`phase6_features.py`), controlled ablation/robustness runner (`ablation.py`, `scripts/run_phase6_ablation.py`), and untouched `CWRU 12k Fan-End (SKF 6203-2RS)` transfer diagnostic.
  - Backward-compatible `schema_version: 2` model persistence (`persistence.py`) and strict `--rpm`, `--bearing-model`, and `--geometry-json` CLI inference contract (`predict.py`, `cli.py`).
- **Verification & release documentation:**
  - `baselines/v1_baseline/` preserved baseline snapshot, `requirements-lock.txt` (Windows / Python 3.14.4), `MIT` `LICENSE` (with explicit CWRU dataset exclusion notice), GitHub Actions CI workflow (`.github/workflows/ci.yml`), and comprehensive docs under `docs/`.
  - `99` automated `pytest` tests (`94.0%` core module coverage excluding `ablation.py`, `79%` total).

### Fixed (Through Independent Technical, Adversarial, Scientific & Principal Audits)
- Disambiguated stale `X098_DE_time` inside `99.mat`; replaced unshuffled `CalibratedClassifierCV(cv=3)` leakage with `StratifiedGroupKFold`; switched from `GroupKFold` (which dropped `Normal` from one fold) to `StratifiedGroupKFold`; excluded floating-point-noise `mean` after per-window DC removal.
- Neutralized `[5.4–6.0 kHz]` `resample_poly` vs DAT filter asymmetry with matched `5,000 Hz` Butterworth low-pass; rotated all 4 Normal loads in Protocol B (12 folds).
- Fixed `_WeightedSVMPipeline` sample-weight forwarding in `CalibratedClassifierCV`; fixed alphabetical `estimator.classes_` mapping in abstention evaluation.
- Eliminated STFT Spectral Kurtosis mixture bias by switching default `pooling` to `"per_window_mean"` (retaining `"pooled"` opt-in for reproducing archived `reports/phase6/` runs).
- Hardened `persistence.py` and `predict.py` against `bool` `schema_version`, duplicate/empty `feature_columns`, tampered `schema_version: 2` flags, invalid `envelope_band_hz` above `lowpass_cutoff_hz`, malformed `geometry_json`, and non-finite `predict_proba` outputs.
- Fixed `1e±200`/`1e308` float64 overflow/warning issues and corrected `"exact Wilson"` wording to `"approximate Wilson score binomial 95% CI"`.
