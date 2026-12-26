# 08 — 1-Page Quick Revision Cheat Sheet

Read this **10–15 minutes** before an interview. Every value is verified directly from repository outputs.

---

## 1. Headline Experimental Numbers (Real Official CWRU Data)

- **Dataset:** `64` DE `.mat` → **`40` primary SKF `6205-2RS`** (`4 Normal`, `12 IR`, `12 Ball`, `12 OR@6:00`), `24` stress-test (`16` off-center OR + `8` NTN `0.028"`), **`4,643` windows** (`len=2048`, `ov=0.5`, matched `5 kHz` LP) + `34` untouched **`FE SKF 6203-2RS`** (`3,919` win, same rig).

| Experiment / Model | v1 Baseline `A` (`22`) | Phase 6 `D` (`33`, no geom) | Phase 6 `E` (`53`, scale-inv) | Phase 6 `F` (`69`, all) |
|---|---:|---:|---:|---:|
| **Proto C** *(LEAKY diagnostic!)* | RF `0.9986` / SVM `1.0000` *(ov=0: `0.997/1.000`)* | — | — | — |
| **Proto A** *(unseen `3 HP` load)* | RF `0.9019` (`10/10`) / SVM `0.9199` (`9/10`) | `0.9922 / 0.9958` | `0.9929 / 0.9943` | **`0.9950`** `/ 0.9950` |
| **Proto B** *(12-fold LOFSO)* RF | `0.4938 ± 0.1187` (12/12) | **`0.7567 ± 0.2960`** (12/12) | `0.7132 ± 0.1758` (**min `0.549`**) | `0.6831 ± 0.2368` |
| **Proto B** *(12-fold LOFSO)* SVM | `0.4667 ± 0.2628` (9/12) | `0.5883` *(K20: `0.736`)* | `0.6330` *(K20: **`0.773`**)* | **`0.6656`** *(K20: `0.751`)* |
| **Held-out `0.014"`** (RF / SVM) | `0.348 / 0.259` | `0.359 / 0.495` | **`0.554`** `/ 0.492` | `0.431 / 0.519` |
| **LOLO `0 HP` `Normal_0`** | RF `1.0` / SVM **`0.0`** | `1.0 / 1.0` | `1.0 / 1.0` | `1.0 / 1.0` |
| **Gain `0.5×–5×`** | Collapses (`0.22–0.25`) | Degrades | **Exact (`0.993 / 0.994`)** | Degrades |
| **Off-center `@12:00` OR** | `0.233 / 0.309` | `0.480 / 0.507` | **`0.857 / 0.800`** | `0.844 / 0.541` |
| **Off-center `@3:00` OR** | `0.000 / 0.993` | `0.401 / 0.000` | `0.528 / 0.000` | `0.430 / 0.000` |
| **Untouched FE `6203`** | `0.541 / 0.462` | `0.571 / 0.444` | `0.714 / 0.251` *(Norm `0.0`)* | **`0.745`** `/ 0.261` |
| **NTN `0.028"`** | **`0.000 / 0.000`** *(all `OR`)* | N/A *(no RPM)* | N/A *(no geom)* | N/A *(no geom)* |

*Dummy floor:* Proto A `0.1155`, Proto B `0.1186 ± 0.0016` (balanced acc `0.2500`).  
*Abstention (`E` RF, `τ=0.9`):* `cov=0.836`, `selF1=1.000`, `@12:00 FAR=0.002`, `FE FAR=0.033`. (Platt SVM: `97–100%` FAR — useless!)  
*Quality:* `111/111` tests pass, `91–100%` core coverage (`80%` total across `23` `src/` modules), Ruff & mypy clean, `14/14` non-diagnostic split audits clean, fresh-venv v1 reproduction **`42/42` exact (`metric_mismatches=0`)**.

---

## 2. 8 Essential Formulas & SKF Bearing Multipliers

1. **RMS:** $\sqrt{\frac{1}{N}\sum x_i^2}$ *(sine: $A/\sqrt{2}$)*
2. **Excess Kurtosis (Fisher):** $\frac{\mu_4}{\sigma^4} - 3$ *(Gaussian=`0`, sine=`-1.5`, constant→`0.0`)*
3. **FFT bin spacing:** $\Delta f = f_s / N = 12000 / 2048 = 5.86\text{ Hz}$ *(Nyquist = `6000 Hz`)*
4. **Crest / Impulse / Shape / Clearance:** dimensionless ratios → exact gain invariance!
5. **Tolerance:** $\text{tol} = \max(1.5\,\Delta f,\; 0.03\,f_t)$ *(handles bin spacing + 3% slip)*
6. **Shaft order:** $f / f_r$, $f_r = \text{RPM}/60$ *(**fixed-RPM**, NOT tachometer order tracking!)*
7. **SKF `6205-2RS` DE (`Z=9, d=0.3126, D=1.537`):** `BPFO=3.5848`, `BPFI=5.4152`, `2×BSF=4.7135`, `FTF=0.39828` *(check: `BPFO+BPFI=9`!)*
8. **SKF `6203-2RS` FE (`Z=8, d=0.2656, D=1.122`):** `BPFO=3.0530`, `BPFI=4.9469`, `2×BSF=3.9874`, `FTF=0.3817`

---

## 3. Top 6 Bugs Found & Fixed (Interview Gold!)

1. **`99.mat` stale key:** Loaded `X098_DE_time` instead of `X099_DE_time` (corr `-0.086`) → resolved via stem regex.
2. **CV leakage in SVM calibration:** Default `CalibratedClassifierCV(cv=3)` leaked sorted overlapping windows; `GroupKFold` dropped `Normal` → switched both to `StratifiedGroupKFold`.
3. **Filter asymmetry (`[5.4–6.0 kHz]`):** `resample_poly` vs DAT rolloff → matched `5,000 Hz` zero-phase Butterworth LP across *all* recordings.
4. **Abstention class-order bug:** Passed YAML order instead of alphabetical `estimator.classes_` → fixed + regression test.
5. **SK pooled mixture bias (`FIN-02`):** Stationary Gaussian mix gave `max SK = 3.57` → default `pooling="per_window_mean"` (`0.42`).
6. **`bool` `schema_version` & `1e308` warning (`FIN-03/04/07`):** Rejected `bool`, cross-checked v2 flags, replaced `np.ptp` with `np.all(arr == arr[0])`.

---

## 4. Top 6 Honest Limitations & Negative Results

1. **Non-monotonic `0.014"`:** `OR014@6` is `0.0939 g` (**6× quieter** than `OR007@6` `0.5995 g`), capping Protocol B at `0.554` RF.
2. **Negative ablations:** `RobustScaler` hurt SVM (`D: 0.588→0.476`); `rec_bal` negligible (`±0.001–0.008`); `SelectKBest(20)` hurt RF on `D` (`0.757→0.650`).
3. **`FIN-01` CV optimism:** `recording_id` CV shares all 7 physical bearings in `0.014"` (`0.958` vs physical-bearing `0.537` RF).
4. **OOD failures:** Platt SVM `97–100%` FAR; `@3:00` SVM `0.000`; `FE 6203` SVM `Normal=0.0`; NTN `0.028"` `0.0%` (`0.050"` depth vs `0.011"`).
5. **Lab ≠ factory:** Single CWRU rig, 4 Normal files, fixed speed, EDM pits; `NASA IMS`/`Paderborn`/`Zenodo PU` unreachable (`403`/TLS/timeout).
6. **Dependency note:** `pillow 13.0.0` `CVE-2026-137940` (`fix_versions: []`, unused `PIL.ImageMath` path). Wilson CIs are **approximate** binomial intervals.

---

## 5. Exact Commands for Live Demo & Verification

```powershell
# Tests, lint, type check, package health
pytest -q
ruff check app.py src tests scripts
mypy --no-incremental src app.py
python -m pip check

# Live CLI predictions (strict schema v1/v2)
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib --sampling-rate 48000
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/E_scale_invariant_robust/random_forest_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE

# Launch optional Streamlit research demo UI
streamlit run app.py
```

*Recommended overall:* Keep `A_baseline_22` as the minimal zero-metadata benchmark; use **`E_scale_invariant_robust` RF** when RPM and geometry are known, or **`D_baseline_plus_order_norm` RF** when only RPM is known.
