# Research Validity Report — Bearing Fault Detection (CWRU)

**Review Date:** 2026-12-25  
**Reviewer Role:** Skeptical Scientific Reviewer (independent verification from raw `.mat` files)

---

## 1. Executive Verdict

The experimental methodology **does support** its core negative/scientific conclusions—namely, that (a) random window splitting causes massive recording-level leakage (~`1.00` macro-F1 even with **zero overlap**), and (b) classical RMS/kurtosis/FFT classifiers trained on CWRU SKF bearings **generalize poorly to unseen fault diameters, off-center outer-race positions, and different bearing hardware**.  
The methodology **does NOT support** claims of industrial reliability, high accuracy on unseen bearing faults, or statistically narrow confidence intervals on the `Normal` class.

---

## 2. Scientific Integrity Checks Performed From Raw `.mat` Data

| Check | Method | Result | Verdict |
|---|---|---|---|
| **Exact & partial duplicate signals** | SHA-256 of every full signal AND every non-overlapping 2,048-sample raw block across **all 64 official `.mat` files** (primary + off-center OR + NTN). | `0` exact duplicate full recordings; **`0` partial 2,048-sample duplicate blocks** across different files. | PASS |
| **Per-file metadata & anomalies** | Inspected length, DC offset, RMS, kurtosis, RPM source, and PSD on all 56 SKF `.mat` files. | Verified `99.mat` extracted `X099_DE_time` (not stale `X098_DE_time`, corr `-0.086`). Discovered **10× higher DC offset on `0 HP`** (`+0.021` to `+0.065 g` vs `+0.003 g` on `1–3 HP`), neutralized by stateless per-window DC removal. Discovered `B021` shifts regime mid-size (`kurt=5.55–6.41` at `0–1 HP` vs `0.11–0.30` at `2–3 HP`). | PASS (documented confounders) |
| **Resampling-filter asymmetry confound** | Compared `[5.4–6.0 kHz]` Welch PSD fraction of resampled `Normal` (`97–100.mat`) vs native 12 kHz faults. | **Found genuine confound:** resampled `Normal` carried **`0.00189–0.00262`** power in `[5.5–6.0 kHz]` vs median **`0.000088`** (`~30×` lower!) in native 12 kHz faults due to `resample_poly` transition width vs DAT anti-alias rolloff (`~5.35 kHz`). **Corrected** in the main pipeline by applying a matched 8th-order zero-phase **`5,000 Hz` Butterworth low-pass (`sosfiltfilt`)** to *all* recordings and capping bands at `5,000 Hz`. | **FIXED IN PIPELINE** |
| **Single-load `Normal_3` selection bias in LOFSO** | Rotated ALL 4 Normal loads (`0, 1, 2, 3 HP`) × 3 unseen fault sizes = **12 folds**. | **Found genuine methodological bias:** holding out only `Normal_3` made `svm_rbf` look *stronger* than `random_forest` (`0.512` vs `0.494` pre-fix). Across all 12 honest folds, **`random_forest` outperforms `svm_rbf`** in mean F1, balanced accuracy, variance (2.2× lower SD), worst-case fold (`0.344` vs `0.141`), and `Normal` recall (`12/12` vs `9/12`!). | **FIXED IN PIPELINE** |
| **Leakage isolation & test contamination** | Verified `split_audit.json` across **14 splits** (`Protocol A` + 12 `Protocol B` folds + `Protocol C`). | `all_non_diagnostic_splits_clean = true`: zero overlapping `recording_id`, zero overlapping `source_hash`, zero held-out fault diameter in training, `StandardScaler`/`StratifiedGroupKFold`/calibration all strictly inside `train_df`. | PASS |
| **Non-IID effective sample size** | Added **approximate Wilson score binomial 95% confidence intervals** at the **recording level** (`N = 10` or `13`). (Wilson intervals are approximate, not exact, and assume independent Bernoulli trials.) | `10/10` (`100%` RF Protocol A) carries approx. 95% CI **`[0.7225, 1.0000]`**; `1/1` (`100%` Normal recall) carries approx. 95% CI **`[0.2065, 1.0000]`**. | **FIXED IN PIPELINE** |

---

## 3. Control & Ablation Experiments

| Experiment | Setup | Verified Finding | Scientific Meaning |
|---|---|---|---|
| **S1 — Zero-overlap (`overlap=0.0`)** | No shared samples between windows. | Protocol C leaky still scored **RF `0.9970`, SVM `1.0000`**; Protocol A (3 HP) scored **RF `0.9440`, SVM `0.9565`**. | Leakage in Protocol C is caused by **recording-level background/resonance memorization**, not merely overlapping samples. |
| **S2 — Full 12-fold Protocol B (unfiltered `6 kHz` vs matched `5 kHz` LP)** | `3 sizes × 4 Normal loads` | Pre-LP: RF `0.4854 ± 0.1055`, SVM `0.4365 ± 0.2308`. **Matched `5 kHz` LP (official final pipeline):** RF **`0.4938 ± 0.1187`** (`Normal 12/12`), SVM **`0.4667 ± 0.2628`** (`Normal 9/12`). | Unseen fault-size generalization is weak and high-variance even after eliminating filter asymmetry. |
| **S3 — Scale-invariant feature ablation (11 features)** | Dropped all amplitude/energy features (`std, var, rms, peak, ptp, energy, dom_amp, band_energy`). | Protocol A (3 HP): RF `0.7874`, SVM `0.8654`. Protocol B (`Normal_3` 3-fold): RF `0.4508`, SVM `0.4444`. | Dropping raw amplitude **does not fix** LOFSO—coarse global FFT/kurtosis features lack fault-mechanism specificity without envelope demodulation / order tracking. |
| **S4 — Off-center Outer Race transfer (`@3:00`, `@12:00`)** | Models trained only on centered `@6:00` (matched `5 kHz` LP). | RF: `@3:00` = **`0.0000`** (`0/941`), `@12:00` = **`0.2325`** (`219/942`). SVM: `@3:00` = **`0.9926`** (`934/941`), `@12:00` = **`0.3089`** (`291/942`). | Even on the *same* SKF bearing, moving the outer-race defect relative to the load zone breaks classification dramatically. |
| **S5 — NTN `0.028"` cross-hardware transfer** | Trained on SKF (`0.011"` depth), tested on NTN (`0.050"` depth, IR & Ball only, 934 windows). | Both RF and SVM scored **`0.0000`** (all 934 predicted `OuterRace`). | High-amplitude NTN defects exceed SKF `OuterRace` energy, clamping both classifiers completely. |
| **S6 — Leave-One-Load-Out (`0–3 HP`)** | Matched `5 kHz` LP, rotating test load. | `0 HP`: RF `0.8669` (`Normal` `1.0`), **SVM `0.7268` (`Normal` `0.0`!)**. `1 HP`: RF `0.9993`, SVM `1.0000`. `2 HP`: RF `0.9965`, SVM `1.0000`. `3 HP`: RF `0.9019`, SVM `0.9199`. | Unloaded `Normal_0` (`0.0707 g` RMS, half-length) is the hardest Normal file and fails under RBF SVM when unseen. |

*(Note: Official `5 kHz` LP 12-fold results differ slightly from the standalone probe in `task-314` because `task-343` used the full `rf_param_grid` & `svm_param_grid` from `configs/default.yaml` rather than the smaller probe grid.)*

---

## 4. What the Verified Results Demonstrate — and Do NOT Demonstrate

### Demonstrated
1. Naive random window splitting produces **~`0.998–1.000`** macro-F1 on CWRU even with **zero window overlap**, grossly overstating real generalization.
2. On the **same single CWRU test rig** with centered `@6:00` defects and unseen motor load (`3 HP`, matched `5 kHz` LP), classical ML achieves **`0.9019` (RF) / `0.9199` (SVM)** window macro-F1 (`10/10` RF, `9/10` SVM recording accuracy; approx. Wilson 95% CIs `[0.723, 1.000]` and `[0.596, 0.982]`).
3. On **unseen fault diameters** (12-fold LOFSO across `0.007"`, `0.014"`, `0.021"` × 4 Normal loads), generalization collapses to **`0.4938 ± 0.1187` (RF)** and **`0.4667 ± 0.2628` (SVM)** win macro-F1—with **`0.014"`** failing worst (`~0.26–0.35`) due to non-monotonic SKF amplitudes (`OR014@6` RMS `0.096 g` ≈ `Normal` `0.06 g`, vs `OR007/021` `0.57–0.60 g`).
4. Off-center outer-race positions (`@12:00`: `23–31%` recall; `@3:00` RF: `0%`) and NTN `0.028"` hardware (`0%` both models) break these models completely.

### NOT Demonstrated
- **Not industrial deployment readiness:** CWRU is one clean laboratory rig with single-point EDM faults, fixed-speed motor operation, and no compound faults or plant noise.
- **Not statistically definitive `Normal`-class accuracy:** Only 4 Normal recordings exist (`1` held out per fold → approx. Wilson 95% CI `[0.207, 1.000]` for `1/1`).
- **Not proof that `0.007"`/`0.021"` generalize to arbitrary incipient/severe faults:** Only 3 SKF diameters exist.
- **Not native 48 kHz cross-rate validation:** Although matched `5 kHz` LP neutralizes the `[5.4–6.0 kHz]` rolloff confound, an independent check using native `48 kHz` fault data (`109–241.mat`) was not executed in the main pipeline.

---

## 5. Remaining Limitations & Recommended Next Research Steps
1. **Bandpass Hilbert envelope demodulation & order normalization (`f / f_r`)** to directly target `BPFO`, `BPFI ± f_r`, and `2×BSF` regardless of fault amplitude or load-induced RPM drift.
2. **Independent multi-rig validation** (e.g., Paderborn University or NASA IMS bearing datasets).
3. **Nested calibration or uncalibrated decision-score evaluation** (currently `CalibratedClassifierCV` reuses the 3-fold `StratifiedGroupKFold` partition of `train_df` due to having only 3 Normal training recordings).
4. **Separate physical recordings for `Normal`** (cannot be fixed within CWRU itself—only 4 exist).
5. **Note on `B021` load-dependent kurtosis drop & CWRU `3:00`/`6:00` documentation swap:** Consistent with Smith & Randall (2015) and Hendriks et al. (2022), CWRU should be treated as a diagnostic stress-test, not a solved classification benchmark.
