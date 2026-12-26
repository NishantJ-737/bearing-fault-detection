# Final Independent Principal-Engineer & Scientific Verification Report

**Audit Date:** 2026-12-26  
**Scope:** Complete repository audit including v1 baseline (`baselines/v1_baseline/`), Phase 6 physics-informed modules, inference contracts, packaging, CI configuration, security posture (`pip-audit`), raw-data fresh-environment reproduction, and documentation consistency.  
**Meaning of `PASS`:** Documented acceptance criteria and engineering controls were verified through actual execution; `PASS` does **not** mean all possible bugs, vulnerabilities, or scientific limitations have been eliminated.

---

## 1. Executive Release Decision

**DECISION: `PASS` (with documented scientific, CV-design, and transitive-dependency limitations)**

- Core pipeline reproducibility is **exact** on Windows / Python 3.14.4 (`42/42` split-model records + all extra diagnostics matched `0` metric mismatches from raw `.mat` files in a fresh isolated venv).
- All **99** pytest tests pass (`0` failures; `3` expected sklearn `f_classif` synthetic-data warnings), **`pip check`** is clean, **`ruff`** is clean, and **`mypy --no-incremental src`** passes on all **22** source files.
- **No unresolved critical code/integrity defects remain.** However, **two important scientific caveats** (CV grouping by `recording_id` vs physical fault bearing; pooled SK mixture bias in archived Phase 6 runs) and **one unpatched transitive dependency advisory** (`pillow 13.0.0`, `CVE-2026-137940`, unused `PIL.ImageMath` path) remain explicitly disclosed below.
- This repository is suitable for **undergraduate research-internship portfolio presentation and methodological demonstration**, **not** for industrial deployment or clinical/safety-critical claims.

---

## 2. Severity-Ranked Findings, Evidence & Fixes

| ID | Severity | Risk # | Finding & Observed Evidence | Fix Applied | Verification / Status |
|---|---|---:|---|---|---|
| **FIN-01** | **HIGH** | 1, 3 | **`recording_id`-grouped CV leaks same physical bearing across motor loads inside `train_df`.** In Protocol B holdout `0.014"`, all 3 `StratifiedGroupKFold(recording_id)` CV folds share **all 7 physical bearings** (`B007`, `B021`, `IR007`, `IR021`, `Normal`, `OR007@6`, `OR021@6`). Resulting Protocol B `cv_f1_macro` (`0.920–0.994`) massively overestimates unseen-diameter test F1 (`0.467–0.757`). Diagnostic 2-fold physical-fault-bearing CV on `0.014"` yielded RF `cv=0.5371` (`test=0.3445`) and SVM `cv=0.3510` (`test=0.3065`, selecting strongest regularization `C=0.5`). Calibration reuses the same 3-fold `StratifiedGroupKFold` split, contributing to Platt-calibrated SVM overconfidence (`97–100%` OOD FAR). | Preserved baseline `models.py` behavior (no silent metric shift / unnecessary refactor); explicitly documented in `code_walkthrough.md`, `acceptance_criteria.md`, `interview_guide.md`, and this report. | **DISCLOSED (architectural limitation — fix requires multi-bearing Normal data & separate calibration bearings)** |
| **FIN-02** | **HIGH** | 4, 5 | **Mixture-bias in `compute_spectral_kurtosis_profile` pooled mode.** On a synthetic mixture of two *stationary* colored Gaussian noise sets (`[500,1500]` + `[3500,4500]` Hz), pooled SK yielded **`max SK = 3.5737` (mean `1.9901`)** instead of `≈ 0`, because between-class spectral variance inflates `E[|X|^4]/E[|X|^2]^2`. Per-class CWRU Protocol A training SK differs: `InnerRace` (`3.5–4.5k`, `2.98`), `Ball` (`3.5–4.5k`, `1.75`), `OuterRace` (**`1.5–2.5k`, `3.25`**), `Normal` (`2.5–3.5k`, `0.33`). | Added `pooling` parameter to `envelope.py`, switching default to **`"per_window_mean"`** (`max = 0.42` on stationary mixture; `"per_window_median"` `max = 0.01`) while retaining `"pooled"` opt-in for reproducing archived Phase 6 outputs (`reports/phase6/` kept unchanged; note `"per_window_mean"` picks `[2500, 3500]` `0.85` vs `[3500, 4500]` `0.73` on CWRU Proto A). | **FIXED + REGRESSION TEST** (`test_spectral_kurtosis_per_window_eliminates_stationary_mixture_bias`) |
| **FIN-03** | **HIGH** | 10 | **`persistence.py` accepted `schema_version: true` (`bool == 1`), unvalidated `feature_columns` types/duplicates, and lacked `model_filename` mismatch warning.** Also `.gitignore` omitted `data/raw_fe/*.mat`, `artifacts/phase6/models/*/*.joblib`, `artifacts/phase6/models/*/*.json`, and `*.tmp` (risking accidental commit of 87 MB binaries + pickles). | Hardened `persistence.py` (reject `bool` `schema_version`, validate non-empty unique string `feature_columns`, warn when `model_filename` differs while preserving legitimate pair renaming + authoritative SHA-256 check, clarify sidecar SHA-256 is integrity-only, not authenticity). Updated `.gitignore`. | **FIXED + REGRESSION TEST** (`test_persistence_rejects_bool_schema_swapped_filename_and_bad_cols`) |
| **FIN-04** | **HIGH** | 8, 9 | **`predict.py` lacked cross-checks on `schema_version: 2` sidecar flags, `envelope_band_hz` vs `lowpass_cutoff_hz`, malformed `geometry_json`, and invalid `predict_proba` outputs.** Tampered `requires_rpm: false` or `requires_bearing_geometry: false` could bypass explicit input guards; malformed JSON threw raw `JSONDecodeError`/`KeyError`/`TypeError`. | Hardened `predict.py` (`feature_set_requirements` cross-check, `envelope_band_hz` bounds vs `lowpass_cutoff_hz`, strict JSON object/field/non-bool `num_balls` checks raising `ValueError`, warning on `--rpm` override and CLI `--skip-checksum`, `predict_proba` shape/finiteness guard). | **FIXED + REGRESSION TEST** (`test_predict_rejects_tampered_v2_flags_bad_band_malformed_json_and_nan_proba`) |
| **FIN-05** | **MEDIUM** | 11 | **Transitive known vulnerability in `pillow 13.0.0`: `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`).** Found by `pip-audit` (transitive dep of `matplotlib 3.11.2`). CWE-190 integer divide/modulo overflow (`INT32_MIN / -1`) in `PIL.ImageMath` on crafted mode-`I` TIFFs; **`fix_versions: []`** (no patched release available yet). Local package `bearing-fault-detection 0.1.0` skipped (not on PyPI). | Documented honestly in `requirements-lock.txt`, `README.md`, and this report. Reachability assessment: this repo never calls `PIL.ImageMath` or parses untrusted TIFFs (uses Matplotlib `Agg` only to write PNGs from trusted internal arrays). | **MITIGATED / MONITOR UPSTREAM** |
| **FIN-06** | **MEDIUM** | 11 | **Dependency & Python-version alignment gaps.** No pinned lockfile existed; `requirements.txt` mixes runtime + dev deps without header note; `ci.yml` omitted `pip check` and only targets Python `3.12` on Linux while `pyproject.toml` declares `>=3.10` and `mypy` sets `python_version = "3.12"`. | Added `requirements-lock.txt` (verified Windows / Python 3.14.4 snapshot), clarified `requirements.txt` header, added `pip check` to `.github/workflows/ci.yml`, and documented `mypy` `python_version = "3.12"` rationale in `pyproject.toml`. | **FIXED (Python 3.10–3.13 & Linux CI remain unexecuted locally)** |
| **FIN-07** | **MEDIUM** | 12 | **`np.ptp(arr)` in `envelope.py` emitted `RuntimeWarning: overflow encountered in subtract` on `1e308` sinusoids.** Output remained finite due to scaling, but `max - min` overflowed to `inf`. | Replaced `np.ptp(arr) == 0.0` with overflow-safe `bool(np.all(arr == arr[0]))` in `bandpass_filter_signal` and `compute_spectral_kurtosis_profile`. | **FIXED + REGRESSION TEST** (`test_bandpass_1e308_extreme_magnitude_emits_zero_warnings`) |
| **FIN-08** | **MEDIUM** | 14 | **Stale documentation & contradictory numbers across 5 docs:** `README.md` (`82 passed, 0 warnings, 94% total, 17 files`), `interview_guide.md` (`82 tests`, pre-LP `0.9446` SVM, stale Protocol B `~0.53–0.60`, stale `#1 next step`, `GroupKFold`), `architecture.md`, `code_walkthrough.md`, `acceptance_criteria.md` (`GroupKFold`, `82 passed`, `17 source files`). | Updated all 5 documents to match verified current state (`99` tests, `22` `src/` files, `94.0%` core / `79%` total coverage, `StratifiedGroupKFold`, Phase 6 results & caveats). | **FIXED** |
| **FIN-09** | **LOW** | 2, 7 | **Repeated test-set exposure & non-IID CI assumptions.** Protocols A/B were observed iteratively across Phases 1–6 (development benchmarks, not untouched confirmation); `F_combined_physics_robust` was selected for the robustness suite using observed Protocol B mean F1. Wilson 95% CIs are approximate binomial intervals assuming independent trials, whereas cross-load recordings and 12 Protocol B folds are dependent. | Explicitly disclosed in `ablation_methodology.md`, `scientific_improvement_report.md`, `README.md`, `interview_guide.md`, and `evaluation.py` docstring. Zero `"exact Wilson"` claims remain. | **DISCLOSED** |
| **FIN-10** | **LOW** | 6, 13 | **Residual post-5kHz-LP spectral distribution differences & `ablation.py` runtime.** Matched `5,000 Hz` LP suppresses `[>5 kHz]` to `4e-6..2e-4`, but `Normal_1` still carries `30.2%` `[0–0.5 kHz]` and `38.0%` `[3.5–4.5 kHz]` (baseline structural energy, SK `-0.12`) vs faults (`0.17–1.83%` `<0.5 kHz`). Native `48 kHz` fault `.mat` files (`109.mat`+) are not downloaded for cross-rate verification. Cached SOS envelope extraction runs in **`5.73 ms/window`**, **`0.13 MB` peak traced RAM** (200 windows). | Disclosed; SOS caching verified bit-identical and benchmarked. | **VERIFIED & DISCLOSED** |

---

## 3. Audit Checklist Across All 14 Prioritized Risks

1. **Recording vs physical-bearing independence:** Audited & quantified (FIN-01). Protocol A shares all 9 faulty physical bearings across loads; Protocol B isolates faulty physical bearings (`0.007"`, `0.014"`, `0.021"`) while `Normal` remains 4 baseline recordings on one rig.
2. **Repeated test-set exposure:** Disclosed (FIN-09). CWRU `12k Fan-End SKF 6203-2RS` (`34` recs / `3,919` windows) remained untouched during tuning/selection (same test rig, different bearing model). External multi-rig datasets (`NASA IMS`, `Paderborn KAt`, `Zenodo PU`) remained unreachable (timeout / self-signed TLS / HTTP 403).
3. **Group-aware HPO & calibration:** Audited (FIN-01). Tuning & Platt calibration use `StratifiedGroupKFold` grouped by `recording_id` inside `train_df` with zero window leakage across folds; physical-bearing CV gap (`+0.614` on `0.014"`) and calibration-fold reuse are explicitly disclosed.
4. **Training-only preprocessing, feature selection, and filter selection:** Verified. Stateless per-window DC removal, `resample_poly`, matched `5 kHz` LP, `StandardScaler`/`RobustScaler`/`SelectKBest(20)` strictly inside `Pipeline`, and SK band selection strictly on `train_df`. Mixture-bias defect fixed in `envelope.py` (FIN-02).
5. **Hilbert envelope & bearing frequency correctness:** Verified mathematically against synthetic AM signal, impulse/shape/clearance sine wave formulas, and official CWRU `SKF 6205-2RS` & `SKF 6203-2RS` defect tables (`BPFO`, `BPFI`, `FTF`, `2×BSF`). NTN geometry intentionally omitted. Fixed-RPM normalization (`f / f_r`) strictly distinguished from tachometer order tracking.
6. **Acquisition-system & sampling-rate confounders:** Verified post-`5 kHz`-LP Welch PSD fractions (`>5 kHz` suppressed to `≤2.2e-4`). Residual analog/baseline differences & lack of native `48 kHz` fault check disclosed (FIN-10).
7. **Statistical validity of CIs & repeated-fold summaries:** Approximate Wilson score binomial 95% CIs properly labeled (never "exact"); dependence of loads & 12 Protocol B folds explicitly disclosed (FIN-09).
8. **Feature schema ordering, uniqueness & model compatibility:** Audited & hardened (`persistence.py`, `predict.py`, `validate_feature_schema`, duplicate/case-insensitive metadata checks).
9. **Missing `fs`, `RPM`, and bearing-geometry metadata:** Audited & hardened (`100.mat` missing `--sampling-rate` rejected; missing RPM/geometry on `schema_version: 2` rejected; malformed `geometry_json` rejected with `ValueError`; `Normal_1` / `Normal_2` catalog approx RPM logged).
10. **Model artifact security & unsafe pickle:** Audited & hardened (FIN-03, FIN-04). Explicit trust boundary documented: `joblib` uses pickle; sidecar SHA-256 catches accidental corruption / single-file modification only, NOT adversarial dual-file replacement.
11. **Dependency reproducibility & Python-version compatibility:** Audited (FIN-05, FIN-06). Created [requirements-lock.txt](../requirements-lock.txt). `pyproject.toml` (`>=3.10`), `requirements.txt`, and `ci.yml` (`3.12`) aligned and documented.
12. **Numerical stability & extreme inputs:** Tested `1e308`, `1e-308`, `1e12` DC + sine, single end spike, `float_max / 4` constant, zero, `0.1` IEEE-754 constant, NaN/Inf. All finite; `1e308` subtract overflow warning fixed (FIN-07).
13. **Memory & execution-time limits:** Benchmarked cached SOS envelope extraction (`1.146 s` for 200 windows = `5.73 ms/win`, `0.13 MB` peak traced memory). Full v1 pipeline reproduced in `6m59s`; full Phase 6 ablation + robustness suite requires multi-core execution (`~30–40 min` total).
14. **Stale documentation & contradictory claims:** Audited via regex scan across `README.md` and all `docs/*.md`; all identified stale items fixed (FIN-08).

---

## 4. `pip-audit` Exact Results (Isolated Environment)

Executed `pip-audit` inside an isolated venv scanning `.venv/Lib/site-packages` (`PIP_AUDIT_EXIT=1`):
- **Audited cleanly (0 published advisories matched):** `41` packages (`ast-serialize 0.13.1`, `certifi 2026.11.20`, `charset-normalizer 3.5.3`, `cloudpickle 3.1.3`, `colorama 0.4.6`, `contourpy 1.4.0`, `coverage 7.18.0`, `cycler 0.12.1`, `fonttools 4.69.1`, `idna 3.22`, `iniconfig 2.3.1`, `joblib 1.6.0`, `kiwisolver 1.5.1`, `librt 0.17.0`, `matplotlib 3.11.2`, `mypy 2.5.0`, `mypy-extensions 1.2.0`, `narwhals 2.31.0`, `numpy 2.5.5`, `packaging 26.4`, `pandas 3.1.2`, `pathspec 1.1.1`, `pip 26.3.1`, `pluggy 1.7.0`, `pygments 2.21.1`, `pyparsing 3.3.4`, `pytest 9.2.0`, `pytest-cov 7.1.0`, `python-dateutil 4.0.0`, `pyyaml 6.0.5`, `requests 2.34.2`, `ruff 0.17.8`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `setuptools 84.2.1`, `threadpoolctl 3.8.0`, `types-pyyaml 6.0.12.20261223`, `typing-extensions 4.16.0`, `tzdata 2026.6`, `urllib3 2.8.1`, `wheel 0.48.0`).
- **Confirmed vulnerability (`1` package):** **`pillow 13.0.0`** — **`CVE-2026-137940`** (`GHSA-rr9w-vmjp-9cg9`), `fix_versions: []` (CWE-190 divide/modulo overflow in `PIL.ImageMath` on crafted mode-`I` TIFFs; unreachable in this repository).
- **Unavailable / skipped (`1` package):** `bearing-fault-detection 0.1.0` (*not found on PyPI; local editable package*).
- **Scope note:** A clean `pip-audit` result for the remaining packages does **not** prove complete security; it reflects only currently published PyPI/OSV advisories at audit time.

---

## 5. Fresh-Environment Reproduction From Raw Data

Executed inside a brand-new isolated venv (`scratch/repro_venv`, Python `3.14.4`, `pip install -e ".[dev]"`) running `bearing-fd --config repro_v1.yaml evaluate` directly on `data/raw/*.mat` (`6m59s`, exit `0`):
- Validation: `included=40, excluded=24, warnings=11`; `4,643` windows (`0` rejected); `leakage_clean: true`.
- Exact deterministic comparison vs `baselines/v1_baseline/reports/experiment_summary.json` (excluding variable timing fields):
  - **`42` split-model records checked (`best_params`, `cv_score_f1_macro`, `train_accuracy`, `train_macro_f1`, `window_metrics`, `recording_metrics`, `confusion_matrix_window`, `confusion_matrix_recording`):** **`metric_mismatches = 0`**
  - **`extra_experiments` (NTN `0.028"`, off-center OR `@3:00`/`@12:00`, 4-load LOLO):** **`exact_match = True`**

---

## 6. Post-Edit Quality Checks & Test Results

Executed in `.venv` after all fixes:
- `python -m pip check` → **`No broken requirements found.`**
- `ruff check src tests scripts` → **`All checks passed!`**
- `mypy --no-incremental src` → **`Success: no issues found in 22 source files`**
- `pytest --cov=bearing_fault_detection --cov-report=term-missing` → **`99 passed, 0 failed, 3 warnings`** (`29.12s`; 3 expected sklearn `f_classif` divide-by-zero warnings on constant synthetic test feature)
- Coverage: **91–100%** across all core deterministic modules (`__init__`, `cwru_catalog`, `evaluation`, `logging_utils`, `models`, `reporting`, `robust_features` 100%; `validation`, `visualization` 97%; `config`, `features`, `physics_features`, `predict` 95%; `data_loader`, `persistence`, `phase6_features`, `preprocessing` 94%; `acquisition`, `envelope` 92%; `splitting` 91%; `cli` 82%; `ablation` 24% real-data orchestration script).
  - **Core coverage excluding `ablation.py`:** `2,373 / 2,525 = 94.0%`
  - **Total package coverage:** `2,540 / 3,229 = 79%`

---

## 7. Explicitly Unverified Items

- **Remote GitHub Actions CI execution:** `.github/workflows/ci.yml` was validated statically, NOT executed on GitHub runners (no remote repo / `.git` present).
- **Cross-platform execution (Linux / macOS):** All commands ran on Windows 11 (`win32`, PowerShell 5.1).
- **Python `3.10`, `3.11`, `3.12`, `3.13`:** Locally only Python `3.14.4` (and legacy `3.8`, unsupported) are installed; compatibility below `3.14` is static (`ruff target-version = "py310"`, `mypy python_version = "3.12"`) rather than executed.
- **External multi-rig datasets:** `NASA IMS`, `Paderborn KAt`, and `Zenodo PU` could not be downloaded in this environment.
- **Native `48 kHz` fault recordings** (`109.mat`+) were not acquired for cross-rate confirmation.
- **Re-running full Phase 6 ablation under new default `pooling="per_window_mean"`:** Existing `reports/phase6/` remains locked to the `"pooled"` SK band (`[3500, 4500] Hz`), which matches `per_window_median` (`0.0866` vs `0.0841`) and `InnerRace`/`Ball` SK; running under `per_window_mean` (`[2500, 3500] Hz`) is left as a future experiment rather than overwriting archived evidence.

---

## 8. Remaining Risks Summary

1. **Scientific:** Single CWRU lab rig, 4 Normal baseline files, cross-load bearing dependence in Protocol A and internal CV, weak `0.014"` generalization, `@3:00` OR / FE SVM collapse, NTN `0.028"` out-of-geometry failure, severe Platt-calibrated SVM overconfidence on OOD inputs.
2. **Security:** Unpatched transitive `pillow 13.0.0` `CVE-2026-137940` (`fix_versions: []`, unreachable path); inherent Python pickle trust requirement on `.joblib` artifacts.
3. **Operational:** `ablation.py` full run takes ~30–40 min on 6 workers; `requirements-lock.txt` is verified for Windows / Python 3.14.4 only.
