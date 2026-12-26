# Phase 6 Pre-Experiment Ablation & Robustness Methodology

> **Lock Date:** Written *before* implementing or running any Phase 6 ablation experiments. This protocol prevents cherry-picking feature sets, resonance bands, models, or favorable fault diameters after observing test metrics.

---

## 1. Benchmark Hygiene & Development vs. Confirmation Status

| Dataset / Evaluation Set | Role in Phase 6 | Status |
|---|---|---|
| **CWRU 12k DE SKF (`40` recordings, `4,643` windows)** — Protocol A (`3 HP`), LOLO (`0–3 HP`), 12-fold Protocol B | Controlled feature & model-robustness ablation benchmark | **Development benchmark** (previously inspected in Phases 1–5; **not** untouched confirmation) |
| **CWRU 12k DE Off-Center OR (`@3:00`, `@12:00`, `16` recordings)** | Load-zone transfer stress test | **Diagnostic transfer benchmark** (previously inspected) |
| **CWRU 12k DE NTN `0.028"` (`8` recordings, `934` windows)** | Cross-hardware/depth transfer stress test (no published NTN geometry!) | **Out-of-geometry stress test** (cannot supply true NTN defect multipliers without inventing constants) |
| **CWRU 12k Fan-End `SKF 6203-2RS JEM` (`270–297, 313, 315.mat` + `97–100.mat` `FE_time`)** | Geometry-parameterized cross-bearing-model check (same rig, **different bearing model**) | **Held-out untouched evaluation** — never used for resonance-band selection, feature selection, or hyperparameter tuning |

*External independent rigs (NASA IMS, Paderborn KAt) could not be fetched directly in this session (HTTP 403 / self-signed TLS chain). We explicitly disclose that true multi-rig independent confirmation remains unavailable.*

---

## 2. Pre-Registered Feature Configurations (Controlled Ablations A–F)

All configurations share identical preprocessing (`target_fs = 12,000 Hz`, `window_length = 2048`, `overlap = 0.5`, per-window DC removal, matched 8th-order zero-phase `5,000 Hz` Butterworth low-pass) so feature representation is the sole manipulated variable. Zero target labels, fault diameters, fault depths, or filename IDs are passed to any feature extractor.

| ID | Configuration Name | Feature Contents | Scale-Invariance Intent |
|---|---|---|---|
| **A** | `baseline_22` | Exact v1 verified 22 features (9 time + 13 Hann FFT, `mean` excluded) | Reproducible reference baseline |
| **B** | `baseline_plus_envelope` | **A** + Hilbert envelope features (training-only SK-selected band-pass `[f_lo, f_hi]`, analytic envelope `|x_a| - mean(|x_a|)`, envelope RMS, kurtosis, crest factor, skewness, spectral entropy, dominant envelope freq & order, top-peak-to-median SNR) | Add demodulated impact periodicity without relying on bearing geometry |
| **C** | `baseline_plus_physics_freq` | **A** + geometry- & RPM-parameterized envelope & raw-spectrum fault-frequency energy ratios at `1×, 2×, 3×` of `BPFO`, `BPFI`, `2×BSF`, `FTF`, plus `BPFI ± f_r` sideband ratio, peak-to-median ratios at each defect family, and `BPFI / BPFO`, `2×BSF / BPFO`, `2×BSF / BPFI` contrasts | Directly encode SKF bearing defect kinematics (`f_d` normalized by envelope AC power) |
| **D** | `baseline_plus_order_norm` | **A** + fixed-RPM shaft-order-normalized spectral & envelope features (`order = f / f_r` bands covering `[0.2, 2.0]`, `[2.0, 4.2]`, `[4.2, 5.1]`, `[5.1, 6.2]`, `[6.2, 12.0]`, `[12.0, 40.0]`, order-domain spectral centroid, bandwidth, dominant order — explicitly **not** tachometer angular resampling) | Remove constant-RPM speed drift (`1730–1797 RPM`) |
| **E** | `scale_invariant_robust` | Strictly scale-invariant & robust subset: shape/impulse/clearance factors, `MAD/IQR` ratio, robust crest (`Q99 / 1.4826·MAD`), excess kurtosis, skewness, crest factor, baseline `fft_band_ratio_*`, spectral entropy, normalized order centroid, envelope kurtosis/crest/entropy, **relative** fault-frequency energy ratios & peak-to-median SNRs (dropping all absolute `g` / `g^2` gain-dependent columns) | Test whether gain invariance cures `0.014"` non-monotonic amplitude & load shifts |
| **F** | `combined_physics_robust` | **A** + envelope (**B** delta) + physics defect-frequency (**C** delta) + order-normalized (**D** delta) + robust/dimensionless (**E** delta) — deduplicated | Full physics-informed feature representation |

### Note on Resonance-Band Selection (Zero Test Leakage)
- Band-pass candidate bands below the `5,000 Hz` low-pass cutoff (e.g., `[500, 1500]`, `[1500, 2500]`, `[2500, 3500]`, `[3500, 4500]`, `[1500, 4500]`, `[2000, 4500]` Hz) are scored using **STFT / sub-band Spectral Kurtosis computed strictly on `train_df` raw training windows** (no test windows, no test labels, no final-test metric feedback!).
- To prevent silent mismatch between training and inference, the exact chosen `[f_lo, f_hi]` band is stored in the trained artifact / evaluation record and applied verbatim to validation/test/inference recordings.
- We also evaluate a fixed broad structural-resonance band (`[1500, 4500] Hz` — strictly inside `5,000 Hz` LP, physically covering typical rolling-element bearing housing resonances) as a transparent, dataset-independent control.

---

## 3. Fixed Model-Selection & Tuning Budget

To guarantee a fair apples-to-apples comparison across A–F:
- **Models retained:** `DummyClassifier(most_frequent)` (reference floor), `RandomForestClassifier`, and `Pipeline(scaler, SVC(kernel="rbf"))` wrapped in group-aware `CalibratedClassifierCV(..., cv=sgkf_splits, ensemble=False)`. No deep learning, XGBoost, or extra model families are added.
- **Equal hyperparameter grids** (identical to v1 baseline `configs/default.yaml`):
  - RF: `n_estimators ∈ {100, 200}`, `max_depth ∈ {None, 10, 20}`, `min_samples_leaf ∈ {1, 2}` (12 combos).
  - SVM: `C ∈ {0.5, 1.0, 10.0, 50.0}`, `gamma ∈ {"scale", "auto"}`, `kernel = "rbf"` (8 combos).
- **CV splitting:** `StratifiedGroupKFold(n_splits=3)` grouped by `recording_id` strictly inside `train_df`. Random seed fixed at `42`.

---

## 4. Model Robustness Ablations (Targeted on Baseline A & Best Physics Config)

Using identical partitions and equal tuning budget, evaluate:
1. **Scaler:** `StandardScaler` vs `RobustScaler` (inside SVM `Pipeline`).
2. **Sample weighting:** `class_weight="balanced"` (v1 default) vs **recording-and-class balanced sample weights** (so `Normal_0` with 58 windows has equal total influence as `Normal_1/2/3` with ~117 windows, preventing half-length recordings from being downweighted 2×!).
3. **Training-only feature selection:** `SelectKBest(f_classif, k)` or `VarianceThreshold` + `SelectKBest` fitted strictly inside CV `Pipeline` (preventing overfitting on high-dimensional F).
4. **Amplitude & speed perturbation sensitivity:** Scale test signals by `0.5×, 2.0×, 5.0×` and perturb assumed RPM by `±2%, ±5%` at test time to measure graceful degradation vs brittle failure.
5. **Calibration reliability:** Brier score (multiclass) and multiclass log-loss + expected calibration error (ECE, 10 bins) comparing RF vs calibrated RBF SVM on Protocol A & 12-fold Protocol B.
6. **Uncertainty / abstention (OOD rejection):** Evaluate simple max-calibrated-probability thresholding (`τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9}`) on in-distribution Protocol A/B vs out-of-distribution NTN `0.028"` and off-center `@12:00` — reporting coverage (accepted fraction), selective macro-F1, false acceptance rate on OOD/errors, and false rejection rate on correct ID predictions.

---

## 5. Primary Evaluation Metrics & Decision Rule

- **Primary ranking metric:** **12-fold Protocol B window macro-F1 (mean ± SD)** alongside **recording-level macro-F1**, **balanced accuracy**, and **Normal recording recall** (`0..12/12`), because Protocol B (`3 unseen fault sizes × 4 rotated Normal loads`) is the core scientific bottleneck of v1.
- **Secondary metrics:** Protocol A (`3 HP`) window/recording macro-F1, 4-load LOLO (specifically `Normal_0` recall under SVM), off-center OR `@3:00` / `@12:00` recall, NTN `0.028"` behavior (for non-geometry configs; explicitly skipped/marked N/A for geometry-requiring configs), **untouched `CWRU 12k Fan-End SKF 6203-2RS` transfer**, and train/inference runtime cost.
- **Retention rule:** Adopt a Phase 6 configuration over the v1 baseline (`A`) **only** if it yields a clear, consistent, scientifically defensible improvement across the primary metrics without inflating complexity unnecessarily, degrading `Normal_0` catastrophically, or breaking inference contract clarity. Otherwise, **retain the v1 22-feature baseline** and document the negative result honestly.

---

## 6. Explicit Statistical Reporting Rules
- **Wilson 95% confidence intervals** are labeled **"approximate Wilson score binomial 95% CI"**, never "exact".
- Always report `mean ± SD`, `min`, and `max` across the 12 Protocol B folds, noting explicitly that those 12 folds are **dependent** and recordings from the same physical bearing across 0–3 HP loads are **not independent** samples.
- Preserve `baselines/v1_baseline/` and original `reports/` untouched; save all Phase 6 outputs under `reports/phase6/` and `artifacts/phase6/`.
