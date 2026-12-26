# Requirements Specification

**Project:** Bearing Fault Detection Using Machine Learning and Vibration Signal Analysis  
**Target Use:** Research internship portfolio project (undergraduate Computer Science)

## 1. Project Scope

### In Scope
- Acquire and validate official Case Western Reserve University (CWRU) Bearing Data Center `.mat` vibration recordings.
- Maintain a traceable dataset manifest documenting metadata, source URLs, SHA-256 checksums, and any excluded recordings with reasons.
- Preprocess 1-D accelerometer signals into fixed-length windows while preserving recording provenance.
- Handle documented sampling-rate differences (e.g., 48 kHz baseline vs 12 kHz drive-end fault files) explicitly via anti-aliased polyphase resampling when verified.
- Extract documented time-domain features (including RMS and kurtosis) and FFT-derived frequency-domain features.
- Execute three evaluation protocols:
  - **Protocol A (Recording-Level Evaluation):** Strict `.mat` file-level separation across train/test with unseen motor load held out for test, and group-aware cross-validation inside training data.
  - **Protocol B (Unseen Fault-Size Evaluation):** Leave-One-Fault-Size-Out (LOFSO) evaluation across SKF fault diameters (`0.007"`, `0.014"`, `0.021"`) while splitting Normal recordings strictly by recording identity/load.
  - **Protocol C (Leaky Baseline Comparison — diagnostic only):** Naive random window splitting strictly to quantify leakage inflation vs Protocols A and B.
- Train and compare a `DummyClassifier` baseline, `RandomForestClassifier`, and `SVC` (inside a leak-free `StandardScaler` pipeline).
- Persist trained model artifacts together with preprocessing config, feature schema, class labels, version metadata, and integrity checksum.
- Provide a CLI covering `download`, `validate`, `extract-features`, `train`, `evaluate`, `predict`, `report`, and `run-all`.
- Provide automated pytest tests (unit, mathematical, integration, edge/adversarial, leakage, and real-data smoke tests), visualizations, experimental reports, and beginner-friendly documentation (`docs/interview_guide.md`, `docs/code_walkthrough.md`).

### Out of Scope
- Deep learning architectures (intentionally excluded to keep the project interpretable, scientifically grounded, and aligned with classical ML commitments).
- Real-time industrial PLC/SCADA deployment or hardware sensor acquisition.
- Claims of industrial production reliability from laboratory CWRU rig data.
- Synthetic data substitution for CWRU experimental results (synthetic signals are restricted strictly to unit and mathematical verification tests).

## 2. Functional Requirements

| ID | Requirement | Module(s) | Verification |
|----|-------------|-----------|--------------|
| FR-01 | Reproduce download of official CWRU `.mat` files with retry, timeout, and SHA-256 checksums | `cwru_catalog.py`, `acquisition.py` | Unit tests (mocked HTTP) + real-data download execution |
| FR-02 | Parse MATLAB `.mat` files and extract DE vibration signal, RPM (if present), and file metadata | `data_loader.py` | Unit tests (temp `.mat`) + real-data smoke test |
| FR-03 | Validate dataset for missing/corrupt files, empty/non-1D signals, NaN/Inf, duplicates, unsupported rates, label mismatches, class imbalance; log exclusions | `validation.py` | Unit + adversarial tests + generated `validation_report.json` |
| FR-04 | Generate auditable `dataset_manifest.csv` tracking recording ID, filename, condition, fault type, fault diameter, load, RPM, sampling rate, sensor, length, SHA-256 | `validation.py` | Real-data manifest inspection + unit test |
| FR-05 | Preprocess signals with configurable window length, overlap, DC-offset removal, NaN/Inf policy, and explicit anti-aliased resampling while tracking provenance | `preprocessing.py` | Unit + math + edge-case tests |
| FR-06 | Extract required time-domain features (`rms`, `kurtosis`) plus justified additional statistics with explicit conventions and zero-division guards | `features.py` | Unit + mathematical tests |
| FR-07 | Extract FFT-derived frequency-domain features (dominant frequency, spectral centroid, bandwidth, entropy, band energies) respecting `fs`, windowing, and amplitude conventions | `features.py` | Unit + mathematical tests (known sinusoids, multi-rate) |
| FR-08 | Construct feature table strictly separating metadata/provenance columns from numeric ML feature columns | `features.py`, `splitting.py` | Leakage tests |
| FR-09 | Perform Protocol A (recording-level split), Protocol B (LOFSO unseen fault-size split with Normal partitioned by recording/load), and Protocol C (naive random contrast) | `splitting.py` | Splitting + leakage tests + audit manifest |
| FR-10 | Enforce automated leakage checks (disjoint recording IDs, disjoint signal hashes, no held-out diameter in train/val, no target metadata in features) | `splitting.py` | `test_splitting_and_leakage.py` |
| FR-11 | Train `DummyClassifier`, `RandomForestClassifier`, and `SVC` (inside `StandardScaler` `Pipeline`) using deterministic seeds and group-aware CV on training data only | `models.py` | Unit + integration + real-data run |
| FR-12 | Evaluate window-level and recording-level metrics (accuracy, balanced accuracy, precision, recall, F1, macro-F1, per-class metrics, confusion matrix, fit/inference timing) | `evaluation.py` | Unit + integration + real-data reports |
| FR-13 | Save and safely reload model bundle with preprocessing config, feature schema, classes, package versions, and SHA-256 checksum validation | `persistence.py` | Round-trip + tampered/missing/corrupt artifact tests |
| FR-14 | Predict bearing condition from a compatible new `.mat`, `.csv`, or `.npy` recording using the exact training preprocessing and feature schema | `predict.py`, `cli.py` | Integration + adversarial tests + E2E CLI test |
| FR-15 | Generate visualisations (waveforms, FFT spectra, class distribution, confusion matrices, RF feature importances, known vs unseen fault-size comparison) and Markdown/JSON reports | `visualization.py`, `reporting.py` | Integration + inspection of generated outputs |
| FR-16 | Provide a documented CLI (`bearing-fd` / `python -m bearing_fault_detection.cli`) for all workflow steps | `cli.py` | CLI & E2E tests |

## 3. Non-Functional Requirements

| ID | Requirement | Verification |
|----|-------------|--------------|
| NFR-01 | Deterministic reproducibility via fixed `random_seed` and YAML config | Repeated-execution test |
| NFR-02 | Cross-platform path handling (`pathlib.Path`, Windows/Linux, paths with spaces) | Path-with-spaces test |
| NFR-03 | Clear, specific error handling (no silent failures or broad masking exceptions) | Edge/adversarial tests + code review |
| NFR-04 | Safe artifact handling (trusted-model notice, SHA-256 verification before `joblib.load`, no hardcoded secrets/paths) | Security review + persistence tests |
| NFR-05 | Maintainable, readable, type-annotated Python matching beginner-friendly engineering style | `ruff` + `mypy` + review |
| NFR-06 | Core deterministic module test coverage ≥ 90% where practical | `pytest --cov` measured output |
| NFR-07 | CI workflow runs automated unit/integration/leakage tests without needing the full CWRU dataset | `.github/workflows/ci.yml` |

## 4. Assumptions, Constraints, and Risks

- **Assumptions:**
  - Official CWRU `.mat` files hosted at `https://engineering.case.edu/sites/default/files/<id>.mat` remain accessible during acquisition.
  - Drive-end (`DE`) accelerometer channel is used as the primary vibration channel across all recordings.
  - Normal baseline files (`97.mat`–`100.mat`) contain 48 kHz recordings that must be inspected upon download and resampled (anti-aliased) if matched against 12 kHz fault files.
- **Constraints:**
  - Only 4 Normal baseline `.mat` recordings exist in CWRU (one per motor load: 0–3 HP), creating inherent class scarcity for the Normal class and limiting how Normal recordings can be partitioned.
  - Fault size `0.028"` uses NTN equivalent bearings (not SKF) and lacks Outer Race data, so it is excluded from primary SKF LOFSO training/testing and reserved as an optional cross-hardware evaluation note.
  - Outer race faults at `@3:00` and `@12:00` are unavailable for `0.014"`, so primary balanced SKF cross-diameter evaluation uses centered `@6:00` outer-race recordings (while documenting off-center files explicitly).
- **Risks:**
  - High overfitting risk when comparing dozens of windows drawn from only 40 `.mat` recordings (mitigated by recording-level splits, group-aware CV, and reporting both window-level and recording-level metrics).
  - Amplitude shift across unseen fault sizes can degrade RMS-dependent classifiers (investigated explicitly in Protocol B error analysis).
  - Sampling-rate mismatch between Normal and Fault recordings can create trivial shortcut learning (mitigated by explicit resampling check and validation gate).
  - All CWRU data comes from a single laboratory test rig, so findings do not guarantee industrial generalization.

## 5. Requirements Traceability Matrix

A complete live mapping from `FR-01..FR-16` and `NFR-01..NFR-07` to concrete source files and test files is maintained alongside `docs/acceptance_criteria.md` and confirmed in the final delivery report.
