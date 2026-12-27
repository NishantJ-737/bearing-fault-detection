# Bearing Fault Detection Using Vibration Signal Analysis and Machine Learning

A reproducible, leakage-audited classical machine learning benchmark for diagnosing rolling-element bearing faults from real **Case Western Reserve University (CWRU)** accelerometer recordings.

**Live Demo:** **[bearing-fault-detection-nishant.streamlit.app](https://bearing-fault-detection-nishant.streamlit.app/)** *(Streamlit Community Cloud — fetch real CWRU `.mat` files on demand, inspect synthetic demos, or upload `.mat`/`.csv`/`.npy`)*  
**Release:** `v0.2.2` | **Code license:** MIT (raw CWRU data excluded; see [Licensing](#licensing--dataset-notice)) | **Cloud guide:** [docs/deployment.md](docs/deployment.md)

---

## Research Motivation & Problem Statement

Many published CWRU machine learning pipelines report `99–100%` accuracy by randomly splitting overlapping vibration windows across training and test sets. Because windows from the same `.mat` recording share background noise, mounting resonance, and sensor artifacts, random splitting measures **recording memorization** rather than fault generalization.

This project builds a modular, interpretable, classical ML pipeline to answer three concrete research questions:
1. How severely does naive random window splitting inflate accuracy compared to recording-level and unseen-fault-size splits?
2. Can **time-domain + FFT** features (`Random Forest` vs scaled `RBF SVM`) generalize across **unseen motor loads** (Protocol A) and **unseen fault diameters** (12-fold Protocol B)?
3. How much do **physics-informed improvements** — bandpass Hilbert envelope demodulation, training-only Spectral Kurtosis band selection, verified defect-frequency features (`BPFO`, `BPFI ± f_r`, `2×BSF`, `FTF`), fixed-RPM shaft-order normalization, and dimensionless robust features — improve generalization, gain invariance, and out-of-distribution (OOD) behavior?

---

## Architecture & Data Flow

```mermaid
flowchart LR
    A["Official CWRU .mat Files<br/>(downloaded locally)"] --> B["acquisition.py<br/>Retry + SHA-256 Manifest"]
    B --> C["data_loader.py<br/>DE/FE + RPM Parsing<br/>(99.mat Disambiguation)"]
    C --> D["validation.py<br/>Integrity, Duplicates<br/>& Exclusion Audit"]
    D --> E["preprocessing.py<br/>48→12 kHz Resample<br/>Matched 5 kHz LP + Windowing"]
    E --> F["features.py / envelope.py<br/>physics_features.py / robust_features.py"]
    F --> G["splitting.py<br/>Protocol A / B (12-fold) / C<br/>+ Leakage Assertions"]
    G --> H["models.py / ablation.py<br/>Dummy, RF, Scaled RBF SVM<br/>StratifiedGroupKFold CV"]
    H --> I["evaluation.py<br/>Window & Recording Metrics<br/>Approx. Wilson 95% CIs"]
    H --> J["persistence.py<br/>schema v1/v2 .joblib + .meta.json<br/>SHA-256 Sidecar Check"]
    I --> K["visualization.py & reporting.py<br/>CSV / JSON / MD / PNGs"]
    J --> L["predict.py & cli.py<br/>Strict Inference Contract"]
```

See [docs/architecture.md](docs/architecture.md) and [docs/code_walkthrough.md](docs/code_walkthrough.md) for module-level details.

---

## Dataset Source & Experimental Subset

All experimental data comes directly from the **Case Western Reserve University Bearing Data Center** (`https://engineering.case.edu/bearingdatacenter`):
- **Primary balanced SKF subset (`40` recordings, `4,643` windows):**
  - `Normal_0`–`Normal_3` (`97–100.mat`, **48 kHz** verified against `109.mat`; anti-alias resampled 4:1 to `12 kHz`).
  - `SKF 6205-2RS JEM` Drive-End `12 kHz` faults (pit depth `0.011"`): `InnerRace`, `Ball`, and centered `OuterRace @6:00` across `0.007"`, `0.014"`, `0.021"` and motor loads `0–3 HP` (~1797–1730 RPM).
- **Additional stress-test recordings (`24` excluded from primary splits):**
  - `16` off-center `OuterRace` recordings (`@3:00`, `@12:00`; unavailable for `0.014"`).
  - `8` `NTN` `0.028"` recordings (`3001–3008.mat`, depth `0.050"`, IR & Ball only; internal geometry **unpublished** by CWRU).
- **Untouched Fan-End evaluation (`34` recordings, `3,919` windows):**
  - `30` `CWRU 12k Fan-End` fault files (`270–297, 313, 315.mat`, `SKF 6203-2RS JEM`) + `97–100.mat` `FE_time` — kept untouched during tuning/selection (**same test rig, different bearing model**).
- **Verified quirks handled explicitly:** stale `X098_DE_time` inside `99.mat` resolved by numeric file stem; missing `RPM` keys in `98.mat`, `99.mat`, and `3001–3008.mat` logged explicitly; CWRU prose `@3:00`/`@6:00` wording discrepancy preserved verbatim from the data tables.

---

## Signal Processing, ML Methodology & Leakage Prevention

- **Preprocessing:** `window_length=2048` (`0.171 s`, `Δf = 5.86 Hz`), `overlap=0.5`, stateless per-window DC removal, anti-aliased `scipy.signal.resample_poly` (`48 → 12 kHz`), and a matched 8th-order zero-phase **`5,000 Hz` Butterworth low-pass** (`sosfiltfilt`) applied identically to all recordings to neutralize the `[5.4–6.0 kHz]` `resample_poly` vs DAT filter asymmetry.
- **v1 Baseline (`A_baseline_22`, 22 features):** 9 active time-domain features (RMS, Fisher excess kurtosis, skewness, crest factor, etc.; post-DC `mean` excluded) + 13 Hann-windowed FFT features (dominant freq/amp, centroid, bandwidth, entropy, band energies/ratios capped at `5,000 Hz`).
- **Phase 6 Physics-Informed Features (`B–F`):**
  - Order-4 zero-phase bandpass + `scipy.signal.hilbert` envelope extraction (DC removed) with **training-only STFT Spectral Kurtosis** band selection (`[3500, 4500] Hz` in archived Phase 6 run; default updated to `"per_window_mean"` to eliminate cross-class mixture bias — see [docs/final_verification_report.md](docs/final_verification_report.md)).
  - Verified geometry-parameterized defect-frequency ratios & SNRs (`1×–3×` `BPFO`, `BPFI ± f_r`, `2×BSF`, `FTF`) with tolerance `max(1.5·Δf, 0.03·f_t)`.
  - **Fixed-RPM shaft-order normalization** (`order = f / f_r`) — explicitly distinguished from true tachometer angular resampling, which CWRU scalar `RPM` data cannot support.
  - Dimensionless robust time features (`mad`, `iqr`, `mad_to_iqr_ratio`, `robust_crest_factor`, impulse/shape/clearance factors, zero-crossing rate).
- **Models & Tuning:** `DummyClassifier(most_frequent)`, `RandomForestClassifier`, and `Pipeline(scaler, SVC(kernel="rbf"))` wrapped in group-aware `CalibratedClassifierCV(..., ensemble=False)`. Equal hyperparameter grids tuned strictly inside `train_df` via `StratifiedGroupKFold(n_splits=3)` with deterministic `random_seed=42`.
- **Leakage Prevention (`data/manifests/split_audit.json`):** `14/14` non-diagnostic splits verified clean (zero overlapping `recording_id`, zero duplicate signal SHA-256 hash, zero held-out fault diameter in training, zero metadata/target columns inside features).
  - *Important caveat:* In Protocol B, grouping internal CV by `recording_id` still places other loads of the same physical bearing into validation, inflating `cv_f1_macro` (`0.920–0.994`) relative to unseen-diameter test performance. See [docs/final_verification_report.md](docs/final_verification_report.md).

---

## Experimental Results (Real Official CWRU Data)

> **Leakage Warning:** Protocol C (`naive_random_leaky`) splits overlapping windows from the same recordings across train and test. It is included **solely as a diagnostic contrast** and must **never** be cited as genuine generalization accuracy.

### 1. v1 22-Feature Baseline (`configs/baseline_v1.yaml`, matched `5 kHz` LP)

| Protocol / Split | Model | Window Bal. Acc | Window Macro F1 | Rec Acc (Approx. Wilson 95% CI) | Rec Macro F1 | Normal Rec Recall |
|---|---|---:|---:|---:|---:|---:|
| **Protocol C — Naive random *(LEAKY diagnostic only)*** | `random_forest` | 0.9986 | 0.9986 | 1.0000 `[0.912, 1.000]` | 1.0000 | 1.00 |
| **Protocol C — Naive random *(LEAKY diagnostic only)*** | `svm_rbf` | 1.0000 | 1.0000 | 1.0000 `[0.912, 1.000]` | 1.0000 | 1.00 |
| **Protocol A — Recording-level (unseen `3 HP` load)** | `dummy_most_frequent` | 0.2500 | 0.1155 | 0.3000 `[0.108, 0.603]` | 0.1154 | 0.00 |
| **Protocol A — Recording-level (unseen `3 HP` load)** | `random_forest` | 0.8997 | **0.9019** | 1.0000 `[0.723, 1.000]` | **1.0000** | 1.00 |
| **Protocol A — Recording-level (unseen `3 HP` load)** | `svm_rbf` | 0.9181 | **0.9199** | 0.9000 `[0.596, 0.982]` | **0.9143** | 1.00 |
| **Protocol B — 12-fold LOFSO mean ± SD (`3 sizes × 4 Normal loads`)** | `dummy_most_frequent` | 0.2500 | 0.1186 ± 0.0016 | — | 0.1176 | 0.00 |
| **Protocol B — 12-fold LOFSO mean ± SD (`3 sizes × 4 Normal loads`)** | `random_forest` | 0.5691 | **0.4938 ± 0.1187** *(0.344–0.611)* | — | **0.5014** | **1.00 (12/12)** |
| **Protocol B — 12-fold LOFSO mean ± SD (`3 sizes × 4 Normal loads`)** | `svm_rbf` | 0.5500 | **0.4667 ± 0.2628** *(0.141–0.828)* | — | **0.4634** | **0.75 (9/12)** |

Even with `overlap = 0.0`, Protocol C still scores `0.9970` (RF) / `1.0000` (SVM), showing recording-fingerprint memorization rather than overlap alone. On NTN `0.028"` (`934` windows), both baseline models score **`0.0000`**.

### 2. Phase 6 Controlled Ablations (`configs/phase6_ablation.yaml`, Development Benchmark)

| Config (# Feats, SK `3.5–4.5k`) | Proto B RF F1 ± SD (Norm) | Proto B SVM F1 ± SD (Norm) | Proto A `3 HP` (RF / SVM) | `0 HP` Normal (RF / SVM) | `@12:00` OR (RF / SVM) | Untouched FE `6203` (RF / SVM) |
|---|---:|---:|---:|---:|---:|---:|
| **A — `baseline_22` (22)** | `0.4938 ± 0.1187` (12/12) | `0.4667 ± 0.2628` (9/12) | `0.9019 / 0.9199` | `1.0 / 0.0` | `0.233 / 0.309` | `0.5413 / 0.4615` |
| **B — `+envelope` (31)** | `0.5755 ± 0.2600` (12/12) | `0.5009 ± 0.2320` (10/12) | `0.9880 / 0.9747` | `1.0 / 0.0` | `0.368 / 0.376` | `0.5982 / 0.4963` |
| **C — `+physics_freq` (41)** | `0.7425 ± 0.2941` (12/12) | `0.5714 ± 0.2970` (11/12) | `0.9676 / 0.9768` | `1.0 / 0.0` | `0.112 / 0.224` | `0.7046 / 0.2391` |
| **D — `+order_norm` (33)** | **`0.7567 ± 0.2960`** (12/12) | `0.5883 ± 0.2340` *(K20: `0.7355`)* (12/12) | `0.9922 / 0.9958` | `1.0 / 1.0` | `0.480 / 0.507` | `0.5714 / 0.4437` |
| **E — `scale_inv_robust` (53)** | `0.7132 ± 0.1758` (12/12) | `0.6330 ± 0.1158` *(K20: **`0.7727`**)* (12/12) | `0.9929 / 0.9943` | `1.0 / 1.0` | **`0.857 / 0.800`** | `0.7141 / 0.2506` |
| **F — `combined` (69)** | `0.6831 ± 0.2368` (12/12) | **`0.6656 ± 0.1666`** *(K20: `0.7509`)* (12/12) | **`0.9950`** `/ 0.9950` | `1.0 / 1.0` | `0.844 / 0.541` | **`0.7445`** `/ 0.2610` |

- **Key Phase 6 takeaways:** `E_scale_invariant_robust` maintained exact invariance across `0.5×–5.0×` amplitude scaling (`0.9929` RF / `0.9943` SVM), lifted `0.014"` RF recall (`0.348 → 0.554`), cut RF log-loss (`4.917 → 2.069`), and enabled RF abstention (`τ=0.9`: `1.000` selective F1, `83.6%` coverage, `0.2%` `@12:00` FAR).
- **Important negative results:** `RobustScaler` degraded SVM on `D/E/F`; recording-balanced weights had negligible impact (`±0.001–0.008`); Platt-calibrated RBF SVM was severely overconfident on OOD inputs (`97–100%` FAR); geometry-parameterized SVM collapsed to `Normal=0.0` on `FE SKF 6203-2RS`.
- **Recommendation:** Retain `A_baseline_22` as the minimal zero-metadata benchmark; prefer `E_scale_invariant_robust` (RF or SVM+`SelectKBest(20)`) when RPM and bearing geometry are known, or `D_baseline_plus_order_norm` (RF) when only RPM is available.

### Representative Figures

![Baseline Protocol Comparison](reports/figures/protocol_comparison.png)

![Phase 6 Protocol B Ablation](reports/phase6/figures/ablation_protocol_b_comparison.png)

![Hilbert Envelope Spectra](reports/phase6/figures/envelope_spectrum_comparison.png)

![Amplitude and RPM Sensitivity](reports/phase6/figures/perturbation_sensitivity.png)

---

## Generalization Limitations

- **Single laboratory rig:** CWRU uses clean, fixed-speed EDM-seeded single-point defects — results do **not** establish industrial reliability.
- **Small independent sample size:** Only `4` Normal baseline recordings exist (`Normal_1`/`Normal_2` lack embedded RPM); faulty recordings across `0–3 HP` loads are the same physical bearings; the 12 Protocol B folds are dependent.
- **Approximate intervals:** Wilson 95% CIs are approximate binomial score intervals (not exact) and assume independent Bernoulli trials.
- **Development-benchmark status:** Protocols A/B were inspected across Phases 1–6; `CWRU 12k FE` was kept untouched (still same rig, different bearing model). External multi-rig datasets (`NASA IMS`, `Paderborn KAt`, `Zenodo PU`) could not be fetched directly during verification.
- **Persistent failure modes:** `0.014"` non-monotonic amplitudes (`OR014@6` RMS `0.096 g` ≈ `Normal`), `@3:00` OR under SVM (`0.000`), `NTN 0.028"` depth/hardware shift, and SVM overconfidence under distribution shift.

---

## Installation & Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

```powershell
# Optional Streamlit interactive research demonstration
pip install -e ".[dev,demo]"
streamlit run app.py
```

- `requirements.txt` targets **Streamlit Community Cloud** (`Linux` / **Python `3.12`**, `scikit-learn==1.10.0`, `joblib==1.6.0`, `streamlit>=1.50,<2.0`, `-e .`).
- `requirements-lock.txt` is the Windows / Python `3.14.4` local dev snapshot (core + dev).
- Advisory note: transitive `pillow==13.0.0` carries `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`, OSV `last_affected: 13.0.0`, NVD CVSS 4.0 `5.7 MEDIUM` local vector `AV:L`; fix target `13.1.0` not yet on PyPI as of `2026-12-27`). Not exploitable via the `.mat/.csv/.npy` upload endpoint (`PIL.ImageMath` unused). See [docs/deployment_verification_report.md](docs/deployment_verification_report.md).

### Run the Full Pipeline & Phase 6 Ablations
```powershell
bearing-fd run-all                                         # Download (cached), validate, train, evaluate, report
bearing-fd --config configs/baseline_v1.yaml evaluate      # Reproduce preserved v1 baseline
python scripts/run_phase6_ablation.py --workers 6          # Run Phase 6 A-F ablations -> reports/phase6/
```

### Launch the Lightweight Streamlit Demonstration App (Local or Cloud)
**Public deployment:** https://bearing-fault-detection-nishant.streamlit.app/

#### Live Deployed Screenshots
All screenshots below were captured directly from the live public Streamlit Community Cloud app (zero mockups).

**Real CWRU `108.mat` (`IR007_3`) — `Phase 6E RF` Prediction & Hilbert Envelope Spectrum (`BPFI = 155.3 Hz`):**

| Prediction & Diagnostics (Tab 1) | Signal & Hilbert Envelope Analysis (Tab 2) |
|---|---|
| ![Live CWRU 108.mat Prediction](docs/screenshots/demo_live_cwru_108_prediction.png) | ![Live CWRU 108.mat Hilbert Envelope](docs/screenshots/demo_live_cwru_108_envelope.png) |

**Real CWRU Benchmarks, Transparent Synthetic Disagreement Explainer & Mobile View (`390×844`):**

| Benchmark Comparison (Tab 3) | Synthetic RBF Collapse Explainer (`max \|z\| = 97.5`) | Mobile Layout (`390×844`) |
|---|---|---|
| ![Live Benchmark Comparison](docs/screenshots/demo_live_benchmarks.png) | ![Live Synthetic RBF Collapse Explainer](docs/screenshots/demo_live_synthetic_disagreement.png) | ![Live Mobile Layout](docs/screenshots/demo_live_mobile.png) |

```powershell
pip install -r requirements.txt    # Cloud-equivalent install (Python 3.12 recommended; includes -e .)
# OR for local dev + tests:
pip install -e ".[dev,demo]"
streamlit run app.py
```
The app reuses the verified preprocessing, feature extraction, and prediction modules directly, restricting deserialization strictly to the **5 maintainer-pinned bundles** in `deploy/models/` verified against SHA-256 digests and sizes in `deploy/model_manifest.json` (`1.19 MB` total). When raw CWRU `.mat` files are absent (fresh cloud clone), users can click **`Real CWRU (Official Fetch)`** to download any of the 8 allowlisted official `engineering.case.edu` `.mat` files on demand (SHA-256 verified into a temp cache, **never redistributed in Git**), inspect **clearly labeled mathematical synthetic demos** (with transparent distribution-shift disagreement explanations when models differ from the simulated pattern), or upload `.mat`/`.csv`/`.npy` files (max `25 MB`, `128 MB` MAT decompression guard, `1,000,000`-sample cap; model/pickle uploads prohibited; no auto-training or upload retention). See [docs/deployment.md](docs/deployment.md) for exact **Streamlit Community Cloud** setup steps (`NishantJ-737/bearing-fault-detection`, Python `3.12`). *It is an experimental bearing fault classification demonstration, NOT an industrial safety monitoring system.*

### Example Predictions (Verified CLI Outputs)
```powershell
# v1 baseline (schema_version 1; no RPM/geometry needed)
bearing-fd predict --input data/raw/108.mat --model artifacts/models/svm_rbf_protocol_a.joblib --sampling-rate 12000
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib --sampling-rate 48000

# Phase 6 physics-informed model (schema_version 2; refuses silent RPM/geometry guesses)
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/C_baseline_plus_physics_freq/svm_rbf_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE
# -> predicted_label: "InnerRace", window_vote_counts: {"InnerRace": 119}, mean_prob: 0.9923

bearing-fd predict --input data/raw/100.mat --model artifacts/phase6/models/E_scale_invariant_robust/random_forest_protocol_a.joblib --sampling-rate 48000 --bearing-model SKF_6205_2RS_DE
# -> predicted_label: "Normal", window_vote_counts: {"Normal": 117}, mean_prob: 0.9306
```
*(Security notice: `.joblib` bundles use Python pickle internally. Sidecar SHA-256 verification detects accidental corruption or single-file modification only — load artifacts strictly from trusted sources.)*

---

## Testing & Reproducibility

```powershell
python -m pip check
ruff check src tests scripts
mypy src
pytest -m "not real_data" --cov=bearing_fault_detection --cov-report=term-missing   # CI-safe (no download)
pytest --cov=bearing_fault_detection --cov-report=term-missing                      # Includes real CWRU smoke test
```

- **Current remote GitHub Actions CI ([run `52067457997`](https://github.com/NishantJ-737/bearing-fault-detection/actions/runs/52067457997), commit `9ac4b2d`):**
  - `checks (ubuntu-latest, Python 3.12.16)`: **`success`** — `pip check`, `ruff`, `mypy` (`25` files), **`121 passed, 1 deselected, 3 warnings` in `49.15s` (`80%` total coverage across `3,943` statements)**.
  - `checks (windows-latest, Python 3.12.10)`: **`success`** — `pip check`, `ruff`, `mypy` (`25` files), **`121 passed, 1 deselected, 3 warnings` in `70.72s` (`80%` total coverage across `3,943` statements)**.
  - `dependency-audit` (`ubuntu-latest`, Python `3.12.16`, `continue-on-error: true`): **`failure`** (exit `1`) — sole finding is upstream-unpatched transitive `pillow 13.0.0` `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`; non-exploitable via `.mat/.csv/.npy` uploads, `PIL.ImageMath` unused).
- **Historical local `v0.1.0` pre-release baseline (Windows 11, Python `3.14.4`):** **`99 passed, 0 failed`** (`3` expected sklearn `f_classif` warnings on a constant synthetic test feature), **`94.0%`** core module coverage excluding `ablation.py` (**`79%`** total across `3,229` statements), `pip check` clean, `ruff` clean, `mypy` clean on `22` files. Fresh-venv raw-data v1 reproduction matched **`42/42` split-model records (`metric_mismatches=0`)** and all extra diagnostics. *(Note: the 3 pytest warnings are expected sklearn `f_classif` divide-by-zero warnings on a constant synthetic test feature; `real_data` smoke test is deselected in CI because raw CWRU `.mat` files are not redistributed.)*

See [docs/reproducibility.md](docs/reproducibility.md) for clean-checkout instructions and smoke-test commands.

---

## Repository Structure

```text
bearing-fault-detection/
├── app.py                  # Optional lightweight Streamlit research demo (pip install -e ".[demo]")
├── configs/                # baseline_v1.yaml, default.yaml, phase6_ablation.yaml
├── src/bearing_fault_detection/  # 23 modular Python source files (incl. demo_service.py)
├── scripts/                # run_pipeline.py, run_phase6_ablation.py, complete_phase6_outputs.py
├── tests/                  # 18 test modules (unit, math, leakage, audit, demo/AppTest, real-data)
├── data/manifests/         # Committed SHA-256, validation, and split-audit manifests (raw .mat ignored)
├── baselines/v1_baseline/  # Immutable snapshot of v1 config, reports, figures, manifests, checksums
├── reports/                # v1 reports/figures + reports/phase6/ ablation CSV/JSON/figures
├── deploy/                 # 5 pinned cloud model bundles (1.19 MB) + model_manifest.json
├── .streamlit/             # Streamlit server & upload-limit configuration
├── .python-version         # Targets Python 3.12 for Streamlit Community Cloud
├── docs/                   # Research, audits, deployment, screenshots & docs/learning/ study package
├── .github/workflows/      # ci.yml (ubuntu + windows Python 3.12 + advisory pip-audit)
├── CHANGELOG.md
├── LICENSE                 # MIT (original source code only; CWRU data excluded)
├── pyproject.toml
├── requirements.txt
└── requirements-lock.txt
```

---

## Licensing & Dataset Notice

- **Source code:** Licensed under the [MIT License](LICENSE).
- **CWRU dataset:** Raw `.mat` files are **not** included or redistributed under the MIT License; download directly from CWRU and follow their citation terms.
- **Third-party packages:** Installed separately under their own licenses (NumPy, SciPy, scikit-learn, pandas, joblib: BSD-3-Clause; Matplotlib: PSF/Matplotlib; PyYAML, pytest: MIT; requests: Apache-2.0).

---

## References & Acknowledgements

- Case Western Reserve University Bearing Data Center: https://engineering.case.edu/bearingdatacenter
- Antoni, J. (2006). *The spectral kurtosis: a useful tool for characterising non-stationary signals.* MSSP, 20(2), 282–307. DOI: `10.1016/j.ymssp.2004.09.001`
- Antoni, J. (2007). *Fast computation of the kurtogram for the detection of transient faults.* MSSP, 21(1), 108–124. DOI: `10.1016/j.ymssp.2005.12.002`
- Randall, R. B., & Antoni, J. (2011). *Rolling element bearing diagnostics—A tutorial.* MSSP, 25(2), 485–520. DOI: `10.1016/j.ymssp.2010.07.017`
- Smith, W. A., & Randall, R. B. (2015). *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study.* MSSP, 64–65, 100–131. DOI: `10.1016/j.ymssp.2015.04.021`
- Hendriks, J., Dumond, P., & Knox, D. A. (2022). *Towards better benchmarking using the CWRU bearing fault dataset.* MSSP, 169, 108732. DOI: `10.1016/j.ymssp.2021.108732`

Additional project documentation: [deployment.md](docs/deployment.md) · [deployment_verification_report.md](docs/deployment_verification_report.md) · [reproducibility.md](docs/reproducibility.md) · [scientific_improvement_report.md](docs/scientific_improvement_report.md) · [final_verification_report.md](docs/final_verification_report.md) · [research_validity_report.md](docs/research_validity_report.md) · [audit_report.md](docs/audit_report.md) · [interview_guide.md](docs/interview_guide.md) · [learning/START_HERE.md](docs/learning/START_HERE.md).
