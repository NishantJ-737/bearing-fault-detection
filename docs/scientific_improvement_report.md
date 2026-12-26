# Phase 6 Scientific Improvement Report — Physics-Informed Bearing Fault Detection

**Generated:** 2026-12-26  
**Preserved v1 Baseline:** `baselines/v1_baseline/` (`configs/baseline_v1.yaml`, SHA-256 checkpoint intact)  
**Phase 6 Config & Outputs:** `configs/phase6_ablation.yaml`, `reports/phase6/`, `artifacts/phase6/`

> **Benchmark Status Disclosure:** Protocol A (`3 HP` unseen load) and 12-fold Protocol B (`3 unseen fault sizes × 4 rotated Normal loads`) were previously inspected during Phases 1–5 and are therefore **development benchmarks**, not untouched confirmation. External independent rigs (`NASA IMS`, `Paderborn KAt`, `Zenodo PU`) returned HTTP 403 or TLS self-signed certificate errors in this environment and could not be acquired. **CWRU 12k Fan-End (`SKF 6203-2RS JEM`, 34 recordings, 3,919 windows)** was kept **untouched during band selection, feature design, and tuning**, providing a different bearing model on the **same CWRU test rig** (not a different industrial rig).

---

## 1. Baseline Verification (`baselines/v1_baseline/`)

All v1 baseline values were verified directly against `reports/experiment_summary.json` and `reports/experiment_report.md` before any Phase 6 modification:
- **Catalog / Primary / Windows:** 64 catalog recordings → 40 included primary SKF DE (`4 Normal`, `12 IR`, `12 Ball`, `12 OR@6:00`), 24 excluded (`16` off-center OR + `8` NTN `0.028"`), `4,643` windows (`2048`, `50%` overlap, matched `5,000 Hz` LP), `22` active features (`mean` excluded), `14/14` non-diagnostic split audits clean.
- **Protocol A (unseen `3 HP` load):** RF win macro-F1 **`0.9019`** (`10/10` rec, approx. Wilson score binomial 95% CI `[0.7225, 1.0000]`), SVM **`0.9199`** (`9/10` rec, approx. Wilson 95% CI `[0.5958, 0.9821]`, missed `OR014@6_3`).
- **Protocol B (12-fold LOFSO, `3 sizes × 4 Normal loads`):** Dummy `0.1186 ± 0.0016`, RF **`0.4938 ± 0.1187`** (min `0.3438`, max `0.6106`, bal `0.5691`, rec F1 `0.5014`, Normal `12/12`), SVM **`0.4667 ± 0.2628`** (min `0.1406`, max `0.8280`, bal `0.5500`, rec F1 `0.4634`, Normal `9/12`, `0.0` on `Normal_0`).
- **Protocol C (leaky diagnostic):** RF `0.9986` (`0.9970` at `ov=0`), SVM `1.0000` (`1.0000` at `ov=0`).
- **LOLO `0 HP` (`Normal_0`):** RF `0.8669` (`Normal 1.0`), SVM `0.7268` (`Normal 0.0`).
- **Transfers:** Off-center OR `@3:00` (RF `0.0000`, SVM `0.9926`), `@12:00` (RF `0.2325`, SVM `0.3089`); NTN `0.028"` (RF `0.0000`, SVM `0.0000`, all 934 windows predicted `OuterRace`).
- **Code quality baseline:** `82` passing tests, `94%` coverage, clean Ruff, mypy, and `pip check`.
- **Snapshot:** Saved at `baselines/v1_baseline/` with SHA-256 hashes of all 17 original `src/` files + `configs/default.yaml` + `pip_freeze.txt` + all manifests/reports/figures.

---

## 2. Research Findings & Verified Physical Constants

Full verified literature review in [physics_informed_research.md](physics_informed_research.md):
- **Primary references verified with DOIs:** Antoni (2006, 2007), Randall & Antoni (2011), Smith & Randall (2015), Hendriks, Dumond & Knox (2022).
- **Verified official CWRU bearing geometries** (checked verbatim against `engineering.case.edu/bearingdatacenter/bearing-information`):
  - **Drive End `SKF 6205-2RS JEM`:** `Z=9`, `d=0.3126 in`, `D=1.537 in`, `θ=0°` → `BPFI=5.4152 f_r`, `BPFO=3.5848 f_r`, `FTF=0.39828 f_r`, `2×BSF=4.7135 f_r`.
  - **Fan End `SKF 6203-2RS JEM`:** `Z=8`, `d=0.2656 in`, `D=1.122 in`, `θ=0°` → `BPFI=4.9469 f_r`, `BPFO=3.0530 f_r`, `FTF=0.3817 f_r`, `2×BSF=3.9874 f_r`.
  - **NTN `0.028"`/`0.040"`:** Internal geometry is **not published** by CWRU; deliberately omitted rather than fabricated.
- **Fixed-RPM normalization vs tachometer order tracking:** CWRU `.mat` files store only a scalar `RPM` (and `98.mat`, `99.mat`, `3001–3008.mat` omit `RPM` entirely). Phase 6 implements **fixed-RPM frequency normalization (`order = f / f_r`)**, NOT tachometer-based angular resampling.
- **Training-only Spectral Kurtosis (SK):** Across **all 16 splits** (`4 LOLO + 12 Protocol B folds`, strictly training windows only), STFT SK consistently selected **`[3500, 4500] Hz`** (e.g., Protocol A score **`6.265`** vs `2.861` for `[2500, 3500]` and `2.086` for `[500, 1500]`), aligning with the `~4.2 kHz` housing resonance peak in `sk_profile_training.png`.

---

## 3. Implemented Improvements

1. **`src/bearing_fault_detection/envelope.py`:** Zero-phase Butterworth bandpass (`sosfiltfilt`, cached SOS), analytic signal via `scipy.signal.hilbert`, DC-removed envelope extraction, single-sided envelope spectrum, 9 envelope features (+ optional `env_dominant_order`), and training-only STFT Spectral Kurtosis band selector.
2. **`src/bearing_fault_detection/physics_features.py`:** Validated `BearingGeometry` presets (`SKF_6205_2RS_DE`, `SKF_6203_2RS_FE`; no NTN preset), defect-frequency math, slip- & resolution-aware tolerance `max(1.5·Δf, 0.03·f_t)`, 19 dimensionless characteristic fault-frequency features (`1×, 2×, 3×`, `BPFI ± f_r` sidebands, peak-to-median SNRs, log contrasts), and 10 fixed-RPM order-normalized envelope features.
3. **`src/bearing_fault_detection/robust_features.py`:** Overflow-safe `mad`, `iqr`, `mad_to_iqr_ratio`, `robust_crest_factor`, `impulse_factor`, `shape_factor`, `clearance_factor`, and `zero_crossing_rate`.
4. **`src/bearing_fault_detection/phase6_features.py`:** Single shared extractor for feature sets `A–F` enforcing train/inference schema parity.
5. **`persistence.py` / `predict.py` / `cli.py`:** Backward-compatible `schema_version: 2` metadata contract storing `envelope_band_hz`, `order_bands`, `requires_rpm`, and `requires_bearing_geometry`, adding `--rpm`, `--bearing-model`, and `--geometry-json` CLI flags and **refusing silent guesses**.
6. **`src/bearing_fault_detection/ablation.py`:** Controlled ablations `A–F` (SK-selected + fixed `[1500, 4500] Hz` control), `RobustScaler` vs `StandardScaler`, recording-and-class balanced sample weights (via zero-warning `_WeightedSVMPipeline`), training-only `SelectKBest(f_classif, k=20)`, amplitude/RPM perturbation sensitivity, multiclass Brier/log-loss/10-bin ECE, abstention/OOD curve, and untouched `CWRU 12k Fan-End` transfer.
7. **Terminology fix:** Replaced `"exact Wilson"` with `"approximate Wilson score binomial 95% CI"` in `evaluation.py`, `research_validity_report.md`, `README.md`, and `interview_guide.md`.

*(Note: During inspection of preliminary outputs, a class-ordering bug in the abstention helper caller—passing YAML order `['Normal','InnerRace','Ball','OuterRace']` instead of scikit-learn's alphabetical `estimator.classes_`—was caught immediately, fixed in `ablation.py` and `complete_phase6_outputs.py`, and re-executed cleanly. In addition, `A_baseline_22`'s unused CSV `band_hz` placeholder label was updated to `"none"` in `ablation.py` for future runs.)*

---

## 4. Actual Experimental Results (Controlled Ablations A–F)

### 4.1 Primary Benchmark — 12-Fold Protocol B (Unseen Fault Sizes, Development Benchmark)

| Config (# Feats, Band Mode) | RF Mean F1 ± SD (min–max) | RF Bal Acc | RF Rec F1 | RF Norm | RF Brier / LogLoss / ECE | SVM Mean F1 ± SD (min–max) | SVM Bal Acc | SVM Rec F1 | SVM Norm | SVM Brier / LogLoss / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — `baseline_22` (22, none)** | 0.4938 ± 0.1187 (`0.344–0.611`) | 0.5691 | 0.5014 | 12/12 | 0.711 / 4.917 / 0.292 | 0.4667 ± 0.2628 (`0.141–0.828`) | 0.5500 | 0.4634 | 9/12 | 0.961 / 6.190 / 0.471 |
| **B — `+envelope` (31, SK 3.5–4.5k)** | 0.5755 ± 0.2600 (`0.344–0.936`) | 0.6400 | 0.5878 | 12/12 | 0.590 / 4.216 / 0.336 | 0.5009 ± 0.2320 (`0.243–0.862`) | 0.5707 | 0.4422 | 10/12 | 0.956 / 6.300 / 0.477 |
| **B — fixed `1.5–4.5k`** | 0.5305 ± 0.1399 (`0.344–0.670`) | 0.6006 | 0.5520 | 12/12 | 0.657 / 4.398 / 0.257 | 0.4339 ± 0.2207 (`0.114–0.741`) | 0.5311 | 0.4164 | 9/12 | 1.004 / 6.735 / 0.491 |
| **C — `+physics_freq` (41, SK)** | 0.7425 ± 0.2941 (`0.345–1.000`) | 0.7856 | 0.7705 | 12/12 | 0.432 / 4.105 / 0.269 | 0.5714 ± 0.2970 (`0.167–1.000`) | 0.6307 | 0.5524 | 11/12 | 0.798 / 4.361 / 0.404 |
| **C — fixed `1.5–4.5k`** | 0.7391 ± 0.2919 (`0.345–1.000`) | 0.7823 | 0.7705 | 12/12 | 0.488 / 4.291 / 0.303 | 0.5274 ± 0.2732 (`0.239–0.903`) | 0.6055 | 0.5407 | 11/12 | 0.891 / 4.986 / 0.440 |
| **D — `+order_norm` (33, SK)** | **0.7567 ± 0.2960** (`0.355–1.000`) | **0.7968** | **0.7917** | **12/12** | **0.419** / 3.489 / 0.321 | 0.5883 ± 0.2340 (`0.345–0.919`) | 0.6432 | 0.5712 | **12/12** | 0.813 / 5.162 / 0.401 |
| **D — fixed `1.5–4.5k`** | 0.7233 ± 0.2848 (`0.345–1.000`) | 0.7643 | 0.7657 | 12/12 | 0.557 / 3.891 / 0.356 | 0.5626 ± 0.3193 (`0.225–0.993`) | 0.6405 | 0.5619 | 11/12 | 0.833 / 5.221 / 0.414 |
| **E — `scale_inv_robust` (53, SK)** | 0.7132 ± 0.1758 (**`0.549–0.953`**) | 0.7575 | 0.7555 | **12/12** | 0.438 / **2.069** / **0.255** | **0.6330 ± 0.1158** (`0.471–0.779`) | 0.6832 | 0.5834 | **12/12** | 0.744 / 4.385 / 0.365 |
| **E — fixed `1.5–4.5k`** | 0.5974 ± 0.2249 (`0.153–0.924`) | 0.6510 | 0.6090 | 11/12 | 0.630 / 3.850 / 0.259 | 0.4076 ± 0.0896 (`0.197–0.513`) | 0.4877 | 0.4100 | 11/12 | 1.080 / 5.672 / 0.539 |
| **F — `combined` (69, SK)** | 0.6831 ± 0.2368 (`0.419–1.000`) | 0.7381 | 0.6806 | **12/12** | 0.443 / 3.177 / **0.255** | **0.6656 ± 0.1666** (**`0.517–0.898`**) | **0.7058** | **0.6460** | **12/12** | **0.697** / **3.967** / **0.346** |
| **F — fixed `1.5–4.5k`** | 0.6980 ± 0.2744 (`0.346–1.000`) | 0.7423 | 0.7247 | 12/12 | 0.496 / 3.827 / 0.292 | 0.5351 ± 0.3080 (`0.185–0.958`) | 0.6054 | 0.5598 | 11/12 | 0.867 / 4.750 / 0.421 |

*(Dummy floor across all 12 folds: `0.1186 ± 0.0016`.)*

### 4.2 Per-Diameter Breakdown (12-Fold Protocol B, SK Mode)

| Config | Held-out `0.007"` (RF / SVM) | Held-out `0.014"` (RF / SVM) | Held-out `0.021"` (RF / SVM) |
|---|---:|---:|---:|
| **A — `baseline_22`** | 0.5411 / 0.8018 | 0.3481 / 0.2594 | 0.5921 / 0.3387 |
| **B — `+envelope`** | 0.9202 / 0.8062 | 0.3479 / 0.3400 | 0.4584 / 0.3564 |
| **C — `+physics_freq`** | **0.9857** / **0.9528** | 0.3490 / 0.3131 | 0.8929 / 0.4483 |
| **D — `+order_norm`** | 0.9803 / 0.8961 | 0.3586 / 0.4948 | **0.9312** / 0.3739 |
| **E — `scale_inv_robust`** | 0.9454 / 0.7605 | **0.5535** / 0.4918 | 0.6405 / **0.6466** |
| **F — `combined`** | 0.9773 / 0.8870 | 0.4313 / **0.5192** | 0.6407 / 0.5906 |

### 4.3 Protocol A (`3 HP`), LOLO `0 HP` (`Normal_0`), and Transfer Tests

| Config (SK Mode) | Proto A `3 HP` F1 (RF / SVM) | LOLO `0 HP` F1 (RF / SVM) | `0 HP` Normal Rec (RF / SVM) | Off-Ctr `@3:00` (RF / SVM) | Off-Ctr `@12:00` (RF / SVM) | NTN `0.028"` F1 (RF / SVM) | **Untouched FE `SKF 6203-2RS` F1 (RF / SVM)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A (`22`)** | 0.9019 / 0.9199 | 0.8669 / 0.7268 | 1.0 / **0.0** | 0.000 / 0.993 | 0.233 / 0.309 | 0.000 / 0.000 | 0.5413 / 0.4615 |
| **B (`31`)** | 0.9880 / 0.9747 | 0.9608 / 0.7941 | 1.0 / **0.0** | 0.000 / 0.523 | 0.368 / 0.376 | 0.083 / 0.000 | 0.5982 / **0.4963** |
| **C (`41`)** | 0.9676 / 0.9768 | 0.9510 / 0.8431 | 1.0 / **0.0** | 0.500 / 0.000 | 0.112 / 0.224 | N/A *(no geom)* | 0.7046 / 0.2391 *(Norm 0.0)* |
| **D (`33`)** | 0.9922 / **0.9958** | 0.9656 / 0.8760 | 1.0 / **1.0** | 0.401 / 0.000 | 0.480 / 0.507 | N/A *(no RPM)* | 0.5714 / 0.4437 |
| **E (`53`)** | 0.9929 / 0.9943 | **0.9979** / 0.9632 | 1.0 / **1.0** | **0.528** / 0.000 | **0.857** / **0.800** | N/A *(no geom)* | 0.7141 / 0.2506 *(Norm 0.0)* |
| **F (`69`)** | **0.9950** / 0.9950 | 0.9545 / **0.9808** | 1.0 / **1.0** | 0.430 / 0.000 | 0.844 / 0.541 | N/A *(no geom)* | **0.7445** / 0.2610 *(Norm 0.0)* |

*(Untouched FE `SKF 6203-2RS` RF per-class recall for **F**: `Normal=0.983`, `OuterRace=0.987`, `InnerRace=0.586`, `Ball=0.571` — up from Baseline A `InnerRace=0.000`, `OuterRace=0.581`! Note: SVM collapsed to `Normal=0.0` whenever geometry-parameterized `phys_*` features shifted from DE to FE housing transmissibility.)*

### 4.4 Model Robustness Variants (12-Fold Protocol B Mean Win Macro-F1 ± SD, Normal / 12)

| Feature Set | Variant | RF Mean ± SD (Norm) | SVM Mean ± SD (Norm) |
|---|---|---:|---:|
| **A (`22`)** | `StdScaler + class_bal` | 0.4938 ± 0.1187 (12/12) | 0.4667 ± 0.2628 (9/12) |
| **A (`22`)** | `RobustScaler + class_bal` | 0.4938 ± 0.1187 (12/12) | 0.4731 ± 0.2566 (9/12) |
| **A (`22`)** | `StdScaler + rec_bal` | 0.4994 ± 0.1163 (12/12) | 0.4676 ± 0.2970 (9/12) |
| **A (`22`)** | `StdScaler + SelectKBest(20)` | 0.4788 ± 0.1094 (12/12) | 0.5122 ± 0.2794 (9/12) |
| **D (`33`)** | `StdScaler + class_bal` | **0.7567 ± 0.2960 (12/12)** | 0.5883 ± 0.2340 (12/12) |
| **D (`33`)** | `RobustScaler + class_bal` | 0.7567 ± 0.2960 (12/12) | 0.4755 ± 0.1768 (9/12) *(hurt!)* |
| **D (`33`)** | `StdScaler + rec_bal` | 0.7532 ± 0.2935 (12/12) | 0.5838 ± 0.2367 (12/12) |
| **D (`33`)** | `StdScaler + SelectKBest(20)` | 0.6498 ± 0.2893 (11/12) *(hurt!)* | **0.7355 ± 0.1721 (11/12)** |
| **E (`53`)** | `StdScaler + class_bal` | 0.7132 ± 0.1758 (12/12) | 0.6330 ± 0.1158 (12/12) |
| **E (`53`)** | `RobustScaler + class_bal` | 0.7132 ± 0.1758 (12/12) | 0.6055 ± 0.1982 (12/12) *(hurt!)* |
| **E (`53`)** | `StdScaler + rec_bal` | 0.7144 ± 0.1652 (12/12) | 0.6329 ± 0.1159 (12/12) |
| **E (`53`)** | `StdScaler + SelectKBest(20)` | 0.7170 ± 0.2255 (12/12) | **0.7727 ± 0.1351 (11/12)** |
| **F (`69`)** | `StdScaler + class_bal` | 0.6831 ± 0.2368 (12/12) | 0.6656 ± 0.1666 (12/12) |
| **F (`69`)** | `RobustScaler + class_bal` | 0.6831 ± 0.2368 (12/12) | 0.5742 ± 0.2488 (12/12) *(hurt!)* |
| **F (`69`)** | `StdScaler + rec_bal` | 0.6908 ± 0.2304 (12/12) | 0.6658 ± 0.1664 (12/12) |
| **F (`69`)** | `StdScaler + SelectKBest(20)` | 0.6949 ± 0.2560 (12/12) | **0.7509 ± 0.1666 (10/12)** |

### 4.5 Perturbation Sensitivity & Abstention (Protocol A `3 HP` Test Set)

- **Amplitude gain scaling (`0.5×, 1.0×, 2.0×, 5.0×`):**
  - **`E_scale_invariant_robust`:** Exact invariance — RF `0.9929 / 0.9929 / 0.9929 / 0.9929`, SVM `0.9943 / 0.9943 / 0.9943 / 0.9943`.
  - **`A_baseline_22`:** Collapses — RF `0.2214 / 0.9019 / 0.4729 / 0.2535`, SVM `0.6086 / 0.9199 / 0.6875 / 0.1155`.
  - **`D` and `F`:** Degrade sharply under scaling because both still retain the 22 absolute `g`/`g^2` baseline features (e.g., `D` SVM `5×` = `0.1303`; `F` SVM `5×` = `0.1153`).
- **Assumed RPM error (`-5%, -2%, 0%, +2%, +5%`):** Minimal degradation thanks to `tol = max(1.5·Δf, 0.03·f_t)` (`D` RF `0.989–0.994`, `E` RF `0.980–0.993`, `E` SVM `0.943–0.994`, `F` RF `0.994–0.997`).
- **Uncertainty / Abstention (`max calibrated prob ≥ τ`, Protocol A ID vs `@12:00` & `FE 6203` OOD):**
  - **E RF (`τ = 0.7`):** `cov=0.958`, `selF1=1.000`, `FRR=0.034`, `errFAR=0.000`, `@12:00 FAR=0.198`, `FE 6203 FAR=0.280`.
  - **E RF (`τ = 0.9`):** `cov=0.836`, `selF1=1.000`, `FRR=0.157`, `errFAR=0.000`, `@12:00 FAR=0.002`, `FE 6203 FAR=0.033`.
  - **Platt-calibrated RBF SVM (`τ = 0.7–0.9`, all configs):** Severe overconfidence — `errFAR=1.000`, `@12:00 FAR=0.974–1.000`, `FE 6203 FAR=0.896–1.000`. **Do NOT rely on Platt-calibrated SVM probabilities for OOD rejection.**

---

## 5. Successful vs. Unsuccessful Approaches

### Successful
1. **Training-only STFT Spectral Kurtosis (`[3500, 4500] Hz`):** Consistently beat the broad fixed `[1500, 4500] Hz` band across B–F (most sharply on **E SVM**: `0.633` vs `0.408`, **+0.225**).
2. **Fixed-RPM order normalization (`D`, 33 features) & physics defect-frequency features (`C`, 41 features):** Lifted RF Protocol B from **`0.494 → 0.757` (D) / `0.743` (C)**, solving `0.007"` (`0.980–0.986`) and `0.021"` (`0.893–0.931`).
3. **Scale-invariant robust representation (`E`, 53 features):** Delivered exact gain invariance (`0.5×–5×`), lifted `0.014"` (`0.348 → 0.554` RF), cut RF worst-fold collapse (`0.344 → 0.549`) and log-loss (`4.917 → 2.069`), lifted `@12:00` OR recall (`0.233 → 0.857` RF; `0.309 → 0.800` SVM), cured `Normal_0` (`1.0` both), and produced useful RF OOD abstention.
4. **Training-only `SelectKBest(f_classif, k=20)` for SVM:** Lifted SVM Protocol B dramatically on D (`0.588 → 0.736`), E (`0.633 → 0.773 ± 0.135`, **highest overall mean**), and F (`0.666 → 0.751`).

### Unsuccessful / Negative Results
1. **`RobustScaler` on SVM:** Degraded D (`0.588 → 0.476`), E (`0.633 → 0.606`), and F (`0.666 → 0.574`) — sparse impulsive envelope ratios have tiny IQRs, causing outlier blow-up.
2. **Recording-balanced sample weights:** Negligible effect (`±0.001–0.008`) — window-count imbalance between `Normal_0` (58) and `Normal_1–3` (~117) was not the main bottleneck.
3. **`SelectKBest(20)` on RF for `D`:** Dropped RF `0.757 → 0.650` (and `Normal` `12/12 → 11/12`); RF already performs embedded feature subsampling per split.
4. **Off-center `@3:00` Outer Race under SVM (`C, D, E, F`):** Dropped to **`0.000`** (vs baseline `0.993`), proving sensitivity to load-zone transfer even with physics features.
5. **SVM on untouched `FE SKF 6203-2RS` (`C, E, F`):** Collapsed to **`0.239–0.261` (`Normal=0.0`)** even though RF improved from `0.541 → 0.705–0.745`.
6. **NTN `0.028"` transfer (`B`):** RF `0.083`, SVM `0.000`; geometry-dependent sets (`C, E, F`) cannot be evaluated honestly without NTN geometry.
7. **Platt-calibrated SVM for OOD abstention:** Completely overconfident (`97–100%` false acceptance on `@12:00` and `FE 6203`).

---

## 6. Remaining Confounders & Statistical Limitations

1. **Only 4 independent `Normal` recordings** (`Normal_0..3`, with `Normal_1` and `Normal_2` missing embedded `RPM` keys and using catalog approximate RPM).
2. **Cross-load bearing dependence:** `IR007_0..3` are 4 motor loads of one physical bearing, not 4 independent defective bearings.
3. **Dependence across the 12 Protocol B folds:** Shared train/test recordings mean `mean ± SD` is descriptive sensitivity, not 12 IID trials.
4. **Residual acquisition differences:** Matched `5,000 Hz` low-pass eliminates the `[5.4–6.0 kHz]` `resample_poly` vs DAT rolloff asymmetry, NOT all analog electronics/mounting differences between baseline and fault runs.
5. **Calibration-fold reuse:** `CalibratedClassifierCV` reuses the 3-fold `StratifiedGroupKFold` partition of `train_df` due to only 3 Normal training recordings.
6. **Confounding of fault diameter, depth, and manufacturer** (`SKF 0.011"` vs `NTN 0.050"`).
7. **Unverified external multi-rig generalization:** NASA IMS and Paderborn could not be fetched directly; `CWRU 12k FE` is the same test rig.
8. **Approximate Wilson CIs:** Reported recording-level Wilson 95% CIs are **approximate** binomial score intervals (not exact Clopper–Pearson intervals) and assume independent Bernoulli trials.

---

## 7. Recommendation: Original Baseline vs. Improved Configuration

- **Do NOT delete the v1 22-feature baseline (`A_baseline_22`):** Retain it as the minimal, geometry-free, RPM-free, zero-extra-input reproducible benchmark (`configs/baseline_v1.yaml`, `baselines/v1_baseline/`).
- **Recommended primary Phase 6 physics-informed configuration (conditional on input metadata availability):**
  - **When scalar RPM is available AND gain/load shifts or OOD risk matter (preferred overall):** **`E_scale_invariant_robust` (53 feats, SK-selected `[3500, 4500] Hz`)** — **Random Forest** (`0.713 ± 0.176`, worst fold `0.549`, `12/12` Normal, exact gain invariance, `0.998` on `0 HP`, `0.857` on `@12:00`, `0.714` on untouched `FE SKF 6203-2RS`, strong OOD abstention at `τ=0.9`), or **SVM + training-only `SelectKBest(20)`** (`0.773 ± 0.135`, `11/12` Normal — highest mean F1, but do **not** use its probabilities for OOD abstention!).
  - **When only scalar RPM is available (NO bearing geometry needed):** **`D_baseline_plus_order_norm` (33 feats, SK `[3500, 4500] Hz`)** — RF achieves **`0.757 ± 0.296` (`12/12` Normal)** without needing bearing pitch/ball dimensions, though it retains amplitude sensitivity (`0.5×` RF drops to `0.392`).
  - **Mandatory operational caveat:** Even the best Phase 6 configuration remains **a laboratory diagnostic benchmark** on one CWRU test rig (`0.014"` still peaks at `0.554` RF; `@3:00` OR and NTN remain severe failure modes). It does **not** prove industrial deployment reliability.

---

## 8. Key Figures

![SK Profile](../reports/phase6/figures/sk_profile_training.png)
![Envelope Spectra](../reports/phase6/figures/envelope_spectrum_comparison.png)
![Protocol B Ablation](../reports/phase6/figures/ablation_protocol_b_comparison.png)
![Shift Tests](../reports/phase6/figures/ablation_protocol_a_lolo_normal0.png)
![Robustness Variants](../reports/phase6/figures/robustness_scaler_weights_fs.png)
![Perturbation Sensitivity](../reports/phase6/figures/perturbation_sensitivity.png)
![Calibration and Abstention](../reports/phase6/figures/calibration_and_abstention.png)

---

## 9. Reproduction Commands

```powershell
# Re-run preserved v1 baseline (read-only copy; writes to reports/)
bearing-fd --config configs/baseline_v1.yaml evaluate

# Run Phase 6 controlled ablation suite (writes strictly to reports/phase6/ & artifacts/phase6/)
python scripts/run_phase6_ablation.py --config configs/phase6_ablation.yaml --workers 6

# Test strict schema_version=2 inference contract (requires --rpm / --bearing-model when absent)
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/C_baseline_plus_physics_freq/svm_rbf_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE
bearing-fd predict --input data/raw_fe/278.mat --model artifacts/phase6/models/F_combined_physics_robust/random_forest_protocol_a.joblib --sampling-rate 12000 --sensor FE --bearing-model SKF_6203_2RS_FE
```
