# Changelog

All notable changes to `bearing-fault-detection` are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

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
