# Acceptance Criteria

Final verification status based strictly on observed command outputs from this session.

| ID | Criterion | Verification Evidence | Status |
|----|-----------|----------------------|--------|
| AC-01 | Real official CWRU `.mat` recordings acquired from `engineering.case.edu` and verified | `bearing-fd download`: `64/64 succeeded, 0 failed`; `data/manifests/download_manifest.json` & `dataset_manifest.csv` with SHA-256 hashes | PASS |
| AC-02 | Dataset validation checks missing/corrupt files, empty/non-1D signals, NaN/Inf, duplicates, sampling rates, labels, imbalance, and logs exclusions | `bearing-fd validate`: `included=40, excluded=24, warnings=11`; `validation_report.json` + `test_validation.py` + `test_edge_and_adversarial.py` | PASS |
| AC-03 | Signal preprocessing handles configurable window length, overlap, DC removal, matched `5 kHz` low-pass, NaN/Inf policy, anti-aliased resampling, and provenance | `test_preprocessing.py` (11 tests) + `test_edge_and_adversarial.py` + real-data `48→12 kHz` resampling in CLI `predict` | PASS |
| AC-04 | Time-domain (`rms`, `kurtosis`, +7 active stats; dead `mean` excluded by default) and FFT frequency-domain (13 features) = 22 features verified on analytical signals | `test_features_math.py` (5 tests incl. sinusoid RMS, Fisher/Pearson kurtosis, exact FFT bin, multi-`fs`, extreme `1e±200` safety) | PASS |
| AC-05 | Protocol A (recording-level evaluation with unseen 3 HP load test) executes with zero recording/hash overlap | `data/manifests/split_audit.json` (`all_non_diagnostic_splits_clean: true`) + `test_splitting_and_leakage.py` | PASS |
| AC-06 | Protocol B (12-fold LOFSO: `0.007"`, `0.014"`, `0.021"` × 4 rotated Normal loads) executes with held-out diameters absent from train/val | `split_audit.json` (14 splits clean) + `reports/unseen_fault_size_results.csv` + `test_splitting_and_leakage.py` | PASS |
| AC-07 | Protocol C (naive random window split) executed strictly as a leakage-inflation diagnostic and flagged clearly | `reports/experiment_report.md` notice + `leaky_diagnostic: true` in `experiment_summary.json` | PASS |
| AC-08 | `DummyClassifier`, `RandomForestClassifier`, and `CalibratedClassifierCV(SVC)` (inside `StandardScaler` `Pipeline`) trained via training-only `StratifiedGroupKFold` CV with deterministic seeds | `models.py` (100% coverage) + `test_models_and_persistence.py` + zero deprecation warnings *(see `final_verification_report.md` regarding physical-bearing CV caveat)* | PASS |
| AC-09 | Window-level and recording-level metrics (accuracy, balanced accuracy, precision, recall, F1, macro-F1, per-class metrics, confusion matrices, timing) generated from real runs | `reports/experiment_summary.json`, `model_comparison.csv`, `experiment_report.md` | PASS |
| AC-10 | All required plots generated from real experimental outputs and visually checked | 8 PNGs in `reports/figures/` inspected via `read_file` | PASS |
| AC-11 | Model artifact bundle saved with schema, preprocessing config, classes, versions, and SHA-256 checksum; reloads and predicts on new compatible recordings | `test_models_and_persistence.py` + `test_predict.py` + live CLI `predict` on `108.mat` (`InnerRace`, 119/119) & `100.mat` (`Normal`, 117/117) | PASS |
| AC-12 | CLI supports download, validate, extract-features, train, evaluate, predict, report, and run-all | `test_cli_and_e2e.py` (paths with spaces) + real CLI `download`, `validate`, `evaluate`, `predict` | PASS |
| AC-13 | Full pytest suite passes (unit, math, integration, E2E, edge/adversarial, property-based, leakage, audit regressions, real-data smoke) | `pytest --cov`: **`99 passed, 0 failed, 3 expected sklearn f_classif warnings`**; `pip check`: `No broken requirements found.` | PASS |
| AC-14 | Core deterministic module coverage ≥ 90% where practical | **`94%` core module coverage** (all core modules 91–100%; `cli.py` 82%, `ablation.py` 24% orchestration script → `79%` overall) | PASS |
| AC-15 | Static checks (`ruff`, `mypy`) executed and issues fixed | `ruff check src tests scripts`: `All checks passed!`; `mypy --no-incremental src`: `Success: no issues found in 22 source files` | PASS |
| AC-16 | Clean repo with `.gitignore`, `pyproject.toml`, `requirements.txt`, CI workflow, `README.md`, `docs/*` | All files created and cross-checked against final outputs | PASS |
| AC-17 | Final report discloses real metrics, bugs fixed, remaining limitations, and unverified behaviors honestly | Final delivery report delivered | PASS |
