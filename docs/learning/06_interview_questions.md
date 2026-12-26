# 06 — Pitches, 105 Project-Specific Interview Questions & Mock Interview

Practice answering **aloud** before reading the answers. Keep every claim honest — never pretend Protocol C is real accuracy, never claim Wilson CIs are exact, and never invent personal history.

---

## 1. Elevator Pitches (30 sec / 2 min / 5 min)

### 30-Second Pitch
> "I built a leakage-audited bearing fault detection benchmark in Python using real vibration recordings from the CWRU dataset. Many tutorials report 99–100% accuracy by randomly splitting overlapping windows across train and test. I reproduced that leaky baseline (`0.999–1.000` F1), then replaced it with recording-level unseen-load and 12-fold unseen-fault-size splits. Baseline time+FFT models dropped to `0.49` RF / `0.47` SVM macro-F1 on unseen fault sizes. Adding physics-informed Hilbert envelope demodulation, training-only Spectral Kurtosis band selection, fixed-RPM order normalization, and scale-invariant robust features raised unseen-size F1 to `0.71–0.76` (RF) and `0.77` (SVM with `SelectKBest`), with exact `0.5×–5×` gain invariance — while honestly documenting failures like `0.014"` pits, NTN cross-hardware `0%`, and SVM OOD overconfidence."

### 2-Minute Explanation
> "The goal is to classify four bearing states — `Normal`, `InnerRace`, `Ball`, and `OuterRace` — from accelerometer vibration recordings in the official Case Western Reserve University (CWRU) dataset (`40` primary SKF `6205-2RS` Drive-End recordings, `4,643` windows, plus `24` stress-test recordings and `34` untouched Fan-End `SKF 6203-2RS` recordings).
>
> First, I ensured clean signal preprocessing: `48 → 12 kHz` anti-aliased resampling for Normal files, a matched `5 kHz` zero-phase Butterworth low-pass across *all* recordings to neutralize a `[5.4–6.0 kHz]` rolloff asymmetry, `2048`-sample windows (`50%` overlap), and per-window DC removal.
>
> Second, I audited leakage systematically across three protocols: Protocol C (intentionally leaky random window splitting, `0.999–1.000` — even `0.997–1.000` at zero overlap, proving recording memorization), Protocol A (unseen `3 HP` load, baseline `0.902` RF / `0.920` SVM), and 12-fold Protocol B (leaving out an entire fault diameter plus rotating the Normal baseline, baseline `0.494` RF / `0.467` SVM).
>
> Third, in Phase 6, I ran controlled ablations `A–F` adding Hilbert envelope features (band selected via training-only Spectral Kurtosis at `[3500, 4500] Hz`), verified SKF defect-frequency ratios (`BPFO`, `BPFI ± f_r`, `2×BSF`, `FTF`), fixed-RPM shaft-order normalization, and dimensionless robust features. That lifted Protocol B RF to `0.757` (`D`, no geometry needed) and `0.713` (`E`, exact `0.5×–5×` gain invariance and strong RF OOD abstention at `τ=0.9`), and SVM+`SelectKBest(20)` to `0.773`.
>
> Finally, I wrapped the exact pipeline in a strict `schema_version=2` CLI (`bearing-fd`), an optional Streamlit demo app, and `111` passing pytest tests — while documenting negative results like `RobustScaler` hurting SVM, Platt-calibrated SVM overconfidence on OOD data, `FIN-01` physical-bearing CV dependence, and `FIN-02` pooled SK mixture bias."

### 5-Minute Technical Walkthrough Outline
1. **Problem & Dataset Quirk (45s):** CWRU `64` DE `.mat` files → `40` primary SKF (`4 Normal`, `12 IR`, `12 Ball`, `12 OR@6:00`), `16` off-center OR, `8` NTN `0.028"` (`0.050"` depth, unpublished geometry). Mention `99.mat` stale `X098_DE_time` and missing `RPM` keys (`98`, `99`, `3001–3008`).
2. **Preprocessing & Confounder Fix (45s):** `48→12 kHz` `resample_poly` + matched `5 kHz` 8th-order zero-phase Butterworth LP (`sosfiltfilt`) to cancel `[5.4–6.0 kHz]` rolloff asymmetry; `2048` samples (`0.171 s`, `Δf=5.86 Hz`), `50%` overlap, DC removal, `mean` dropped (`include_mean=False`).
3. **Evaluation Protocols & Leakage Audits (60s):** Why random window split (`0.9986/1.0000`, `0.9970/1.0000` at `ov=0`) measures recording memorization; Protocol A (`3 HP`), LOLO (`0–3 HP`, `Normal_0` trap), 12-fold Protocol B (`0.014"` non-monotonic RMS `0.0939 g` vs `0.5995 g`!); `14/14` non-diagnostic split audits clean; `FIN-01` caveat (internal CV groups by `recording_id`, not physical bearing — `0.958` vs `0.537` RF on `0.014"`).
4. **Baseline vs Phase 6 Physics-Informed Ablations (75s):** `A–F` table: Hilbert envelope + SK (`[3500, 4500] Hz`, noting `FIN-02` mixture bias fix to `per_window_mean`); `SKF 6205/6203` formulas (`BPFI=5.4152 f_r`, `BPFO=3.5848 f_r`, `2×BSF=4.7135 f_r`, `FTF=0.39828 f_r`); fixed-RPM order normalization (NOT tachometer resampling!); `E` exact `0.5×–5×` gain invariance, `0.014"` `0.348→0.554`, `@12:00` `0.233→0.857`, untouched `FE 6203` RF `0.541→0.745` (`F`).
5. **Negative Results, Engineering & Demo (75s):** `RobustScaler`, `rec_bal`, `SelectKBest` on RF `D`, Platt SVM OOD `97–100%` FAR, `@3:00` SVM `0.0`, `FE` SVM `Normal=0.0`, NTN `0.0%`; `schema v2` refusing silent guesses; `demo_service.py` + `app.py` (no model upload, 25 MB cap); `111` tests, `91–100%` core coverage, `pip-audit` `pillow 13.0.0` disclosure; why lab CWRU ≠ industrial deployment.

---

## 2. 105 Project-Specific Interview Questions & Answers

### Part A — Beginner Foundations (Q1–Q15)

**Q1. What problem does this project solve?**
Classifying whether a rolling-element bearing is `Normal`, or has an `InnerRace`, `Ball`, or `OuterRace` fault, using vibration acceleration signals from an accelerometer.

**Q2. What are the four main mechanical parts of a ball bearing?**
Outer race (stationary ring), inner race (rotating ring on the shaft), rolling elements (balls), and cage (retainer keeping balls spaced evenly).

**Q3. Why do damaged bearings vibrate differently?**
Every time a rolling element crosses a spall or pit, it creates a sharp metal-on-metal impact pulse that excites the bearing housing's natural resonance frequency, repeating at a geometry-specific rate.

**Q4. Why is an accelerometer used instead of a microphone?**
Accelerometers bolt onto the bearing housing and measure structural vibration directly in `g` with much higher signal-to-noise ratio than airborne sound, which is easily drowned out by factory noise.

**Q5. What is sampling frequency (`fs`)?**
How many vibration readings per second the sensor records (in Hz). In CWRU Drive-End data, `Normal` files are `48,000 Hz` and `12k` fault files are `12,000 Hz`.

**Q6. What is the Nyquist frequency and why does it matter?**
`fs / 2`. Signals above Nyquist fold back ("alias") into fake lower frequencies. At `12 kHz`, the Nyquist limit is `6,000 Hz`.

**Q7. What are the four fault classes in this project?**
`Normal`, `InnerRace`, `Ball`, and centered `OuterRace` (`@6:00` load zone).

**Q8. Why did you exclude off-center `OuterRace` (`@3:00`, `@12:00`) and `NTN 0.028"` from primary splits?**
Off-center OR lacks `0.014"` files (breaking balanced folds), and NTN `0.028"` has only IR & Ball (no OR), a `4.5×` deeper pit (`0.050"` vs `0.011"`), and unpublished internal geometry. Both are kept as **stress tests** instead!

**Q9. What is motor load (`0–3 HP`) in CWRU?**
External torque applied by a dynamometer (`0` = unloaded ~`1797 RPM` down to `3 HP` ~`1721–1730 RPM`). Higher load slows the shaft slightly and increases radial contact pressure.

**Q10. Why is `Normal_0` special?**
It's the unloaded baseline (`97.mat`), roughly half the length of `Normal_1–3` (`58` windows vs `117`), and has the highest Normal RMS (`0.0703 g` vs `0.055–0.060 g`) and negative excess kurtosis (`-0.2275`).

**Q11. Why does this project use classical ML instead of deep learning?**
With only `40` primary recordings (`4` Normal!), deep CNNs easily memorize recording fingerprints and lack physical interpretability. Classical ML with explicit physics features lets us test hypotheses transparently and satisfy the portfolio goals honestly.

**Q12. What is the difference between a window and a recording?**
A recording is one continuous `.mat` time series (`~122,000` samples ≈ `10 s` at `12 kHz`). A window is a short slice (`2048` samples ≈ `0.171 s`) cut from that recording.

**Q13. Why aren't windows independent samples?**
Adjacent windows with `50%` overlap share `1,024` identical samples, and even non-overlapping windows from the same `.mat` file share mounting, sensor noise, load, and pit geometry.

**Q14. What are the three evaluation protocols in the repository?**
Protocol A (recording-level, unseen `3 HP` load), Protocol B (12-fold leave-one-fault-size-out across `0.007"`, `0.014"`, `0.021"` × 4 rotated Normal loads), and Protocol C (intentionally leaky random window split for diagnostic contrast).

**Q15. What is a `DummyClassifier` doing in a scientific benchmark?**
It always predicts the majority class (`OuterRace`), setting the honest chance/imbalance floor (`0.1155` Proto A, `0.1186` Proto B window macro-F1; `0.25` balanced accuracy).

---

### Part B — Signal Processing & Envelope Analysis (Q16–Q30)

**Q16. Why `window_length = 2048` (`0.171 s`) and `overlap = 0.5`?**
Power-of-2 length makes FFT fast, gives `Δf = 12000 / 2048 = 5.86 Hz` (fine enough to separate `~100–160 Hz` defect rates and `~29 Hz` shaft speed), spans `~5` shaft revolutions per window, and `50%` Hann overlap recaptures attenuated edges while yielding `~117–119` windows per fault file.

**Q17. What does `compute_rms` measure physically?**
Effective vibration power/energy intensity: `sqrt(mean(x^2))`. Larger impacts generally raise RMS — *except* non-monotonic cases like `OR014@6` (`0.0939 g`)!

**Q18. Which kurtosis convention does `features.py` use?**
Fisher **excess** kurtosis (`scipy.stats.kurtosis(..., fisher=True, bias=False)`), where a Gaussian signal has kurtosis **`0`** (Pearson kurtosis would be `3`). Positive values indicate sharp, impulsive spikes.

**Q19. Why is `mean` excluded (`include_mean=False`) from active features?**
After per-window DC offset subtraction, the true mean is `0`, leaving only IEEE-754 rounding noise (`~1e-17`). `StandardScaler` would inflate that random noise to unit variance!

**Q20. Why do we apply a Hann window before computing the FFT?**
Truncating a signal abruptly creates sharp step discontinuities that smear energy across neighboring bins ("spectral leakage"). A Hann taper smoothly brings both window ends to zero.

**Q21. How do you compute the single-sided amplitude spectrum without doubling DC or Nyquist?**
Multiply interior bins (`1 .. N/2-1`) by `2`, leaving DC (`0`) and Nyquist (`N/2`, for even `N`) un-doubled, normalized by the coherent gain `sum(hann_window)`.

**Q22. Why resample `Normal` (`48 kHz`) down to `12 kHz` with `resample_poly` instead of slicing `[::4]`?**
Slicing skips samples without anti-alias filtering, folding `6–24 kHz` energy into `0–6 kHz`! `scipy.signal.resample_poly(x, 1, 4)` applies a polyphase FIR anti-aliasing low-pass first.

**Q23. Why did we ALSO add a matched `5,000 Hz` Butterworth low-pass to *all* recordings?**
Scientific validity review found a `30×` power asymmetry in `[5.4–6.0 kHz]` between `resample_poly`-filtered `Normal` files and DAT-recorded `12 kHz` fault files. Applying the exact same 8th-order zero-phase `5,000 Hz` LP (`sosfiltfilt`) to every file neutralized that filter-rolloff confounder.

**Q24. What does `sosfiltfilt` do vs `sosfilt`?**
`sosfilt` runs a filter forward once (shifting phase). `sosfiltfilt` runs forward then backward using second-order sections (`SOS`) for numerical stability, giving **zero phase distortion** and doubling the effective filter order (`8 → 16` rolloff slope).

**Q25. Why doesn't a raw FFT clearly reveal `BPFO` (`~107 Hz`)?**
Each tiny pit impact rings the housing's high-frequency resonance (`~2–4.5 kHz`) and fades quickly. In the raw FFT, the energy sits up at `~3–4 kHz` modulated by `107 Hz`, burying `107 Hz` beneath low-frequency shaft noise.

**Q26. How does Hilbert envelope demodulation reveal `BPFO` / `BPFI`?**
1) Bandpass-filter around the resonance (`[3500, 4500] Hz`), 2) compute the analytic signal `z(t) = x(t) + j·H{x(t)}` via `scipy.signal.hilbert`, 3) take `env(t) = |z(t)|`, 4) subtract the DC mean, 5) compute the FFT of `env(t)`. Now the repetition rate (`BPFO`, `BPFI ± f_r`, `2×BSF`) pops right out!

**Q27. What is Spectral Kurtosis (SK) and why select the band *only* on training data?**
SK measures kurtosis of STFT frequency bins across time to find the *most impulsive* resonance band. Selecting it only on `train_df` prevents peeking at test-set spectral characteristics.

**Q28. What is the `FIN-02` pooled SK mixture bias?**
When pooling `|X|^2` and `|X|^4` across heterogeneous classes (e.g., two *stationary* colored Gaussian noise sources), between-class variance inflates `E[|X|^4]/E[|X|^2]^2` to **`3.57`** instead of `≈ 0`! Defaulting to `pooling="per_window_mean"` (`0.42`) fixes it while preserving `"pooled"` opt-in for reproducing archived Phase 6 outputs.

**Q29. Why must we remove the DC component of the Hilbert envelope?**
Because `|z(t)| ≥ 0`, its mean is strictly positive, creating a giant spike at `0 Hz` that would dominate `env_dominant_freq_hz`, spectral centroid, and entropy if left in.

**Q30. What is the difference between `crest_factor`, `impulse_factor`, `shape_factor`, and `clearance_factor`?**
All are dimensionless amplitude-shape ratios: `crest = peak / rms`, `impulse = peak / mean(|x|)`, `shape = rms / mean(|x|)`, `clearance = peak / (mean(sqrt(|x|)))^2`. Multiplying the signal by `5×` leaves all four *unchanged*!

---

### Part C — Machine Learning & Models (Q31–Q45)

**Q31. How does Random Forest work?**
It trains an ensemble of decorrelated decision trees (`n_estimators = 100–200`), each seeing a bootstrapped sample of rows and a random subset of features at each split, and aggregates predictions by averaging class probabilities / voting.

**Q32. How does RBF SVM work?**
It maps features implicitly via the Radial Basis Function kernel `K(x, x') = exp(-γ ||x - x'||^2)` and finds maximum-margin separating hyperplanes (One-vs-One for 4 classes, controlled by regularization `C` and kernel width `γ`).

**Q33. Why does SVM require feature scaling while Random Forest does not?**
RBF kernel distance `||x - x'||^2` is dominated by whichever feature has the largest numeric scale (e.g., `fft_spectral_centroid_hz ≈ 3000` would crush `kurtosis ≈ 1` and `rms ≈ 0.1`!). Decision trees split one axis at a time using order thresholds, so monotonic scaling doesn't change splits.

**Q34. What does `C` control in SVM?**
The trade-off between a wide, smooth margin (small `C`, stronger regularization) and classifying every training point correctly (large `C`, tighter boundary, higher overfitting risk).

**Q35. Why wrap `StandardScaler` and `SVC` inside a scikit-learn `Pipeline`?**
So `fit()` computes mean/std **only on the current training fold** inside `StratifiedGroupKFold` CV — zero validation or test data leakage during scaling!

**Q36. Why did we compare `RobustScaler` vs `StandardScaler`, and what happened?**
`RobustScaler` divides by `IQR`, hoping to ignore outlier spikes. On sparse impulsive envelope features (`D`, `E`, `F`), `IQR` is tiny, blowing spikes up and hurting RBF SVM (`D: 0.588→0.476`, `E: 0.633→0.606`, `F: 0.666→0.574`).

**Q37. Why did `SelectKBest(f_classif, k=20)` help SVM so much (`E: 0.633 → 0.773`) yet hurt RF on `D` (`0.757 → 0.650`)?**
Uninformative or noisy dimensions degrade Euclidean distances in RBF SVM uniformly. Pruning to the top 20 ANOVA-F features sharpens the kernel. RF already ignores weak features per split and leverages multi-feature interactions that univariate `f_classif` discards.

**Q38. What is `class_weight="balanced"` and why use it?**
Normal has only `409` windows (`~4` files) vs `~1,411` windows per fault class (`12` files). Balanced weighting penalizes Normal mistakes `~3.45×` harder during training.

**Q39. Why use `StratifiedGroupKFold` instead of `KFold` or `GroupKFold`?**
Plain `KFold` leaks windows from the same recording across CV folds. `GroupKFold` ignores class labels and dropped `Normal` completely from one CV fold! `StratifiedGroupKFold` keeps recordings intact *and* balances all 4 classes across folds.

**Q40. What is Platt scaling (`CalibratedClassifierCV(method="sigmoid")`)?**
SVM outputs uncalibrated margins, not probabilities. Platt scaling fits a logistic sigmoid mapping margin scores to `[0, 1]` using inner CV folds (`ensemble=False`).

**Q41. Why is `macro F1` preferred over plain `accuracy` here?**
Plain accuracy weights `Normal` (`117` win in Proto A) 3× less than `InnerRace` (`354` win). Macro-F1 averages the 4 per-class F1 scores equally so failing on `Normal` costs a full 25% of the score!

**Q42. What is balanced accuracy?**
Mean of per-class recalls. For a Dummy classifier predicting one class out of 4, balanced accuracy is always exactly **`0.25`**.

**Q43. What is the difference between window-level and recording-level metrics?**
Window metrics score each `0.171 s` slice independently. Recording metrics aggregate all windows belonging to one `.mat` file (mean probability argmax / majority vote) — matching the real diagnostic decision unit.

**Q44. Why did recording-balanced sample weights (`rec_bal`) barely change anything (`±0.001–0.008`)?**
Because `Normal_0`'s failure was driven by its **higher RMS (`0.0703 g`)**, not by having `58` windows instead of `117`.

**Q45. Why did RF beat SVM on `0.007"`/`0.021"` in `D` (`0.757` vs `0.588`) yet SVM+K20 beat RF on `E` (`0.773` vs `0.713`)?**
Tree axis-aligned splits excel on a few strong order-normalized peaks (`D`), whereas after dropping redundant features (`K20`), smooth RBF boundaries interpolate slightly better across the scale-invariant feature cloud (`E`).

---

### Part D — Physics-Informed Phase 6 & Calibration (Q46–Q60)

**Q46. Give the verified SKF `6205-2RS` Drive-End geometry and defect multipliers.**
`Z=9`, `d=0.3126 in`, `D=1.537 in`, `θ=0°` → `BPFI = 5.4152 f_r`, `BPFO = 3.5848 f_r`, `FTF = 0.39828 f_r`, `2×BSF = 4.7135 f_r`.

**Q47. Why `2×BSF` instead of `1×BSF`?**
A pit on a rolling ball strikes *both* the inner race and outer race during one ball spin cycle, producing impacts at `2×BSF` (often modulated by `FTF`!).

**Q48. What are `BPFI ± f_r` sidebands and why don't `BPFO` faults show them?**
The inner race rotates with the shaft, so the pit passes into and out of the stationary load zone once per revolution (`f_r`), amplitude-modulating `BPFI` into `BPFI ± f_r` sidebands. An outer-race pit stays fixed in the load zone!

**Q49. Where did the `SKF 6203-2RS` Fan-End constants come from?**
Verified verbatim from CWRU's official `bearing-information` page (`Z=8`, `d=0.2656 in`, `D=1.122 in`, `θ=0°` → `BPFI=4.9469 f_r`, `BPFO=3.0530 f_r`, `FTF=0.3817 f_r`, `2×BSF=3.9874 f_r`).

**Q50. Why is `tol = max(1.5·Δf, 0.03·f_t)` used around each target defect frequency?**
`1.5·Δf` (`≈ 8.8 Hz` at `N=2048, fs=12 kHz`) prevents missing peaks between FFT bins, while `0.03·f_t` (`3%`) absorbs minor speed drift and rolling-element slip at higher harmonics (`2×`, `3×`).

**Q51. How do you explain *fixed-RPM frequency normalization* vs *tachometer-based order tracking*?**
CWRU stores only a single scalar `RPM` per file (no pulse-per-revolution encoder channel). Dividing frequency bins by constant `f_r = RPM/60` is **fixed-RPM normalization** — it cannot compensate for time-varying speed inside a window like true tachometer angular resampling can.

**Q52. Why is `E_scale_invariant_robust` (`53` features) invariant to `0.5×–5×` gain scaling?**
Every feature inside `E` is dimensionless/ratio-based (normalized band ratios, crest/impulse/shape/clearance factors, `mad/iqr`, kurtosis, skewness, entropy, peak-to-median SNRs, log contrasts) — it drops all 22 raw `g`/`g^2` amplitude baseline features!

**Q53. Why did `D` and `F` degrade under `5×` amplitude scaling?**
Both keep the original 22 absolute `g`/`g^2` features (`rms`, `var`, `signal_energy`, raw band energies), so `D` SVM dropped to `0.1303` and `F` SVM dropped to `0.1153` at `5×`.

**Q54. What are Brier score, log-loss, and ECE?**
Proper probability-quality metrics. **Brier:** mean squared error between one-hot label and probability vector. **Log-loss:** `-log(p_true)` (punishes confident wrong answers harshly!). **ECE:** weighted average gap between confidence and actual accuracy across 10 bins.

**Q55. Why was `E` RF's log-loss (`2.069`) so much better than `A` RF (`4.917`)?**
Better feature separation + fewer massively overconfident wrong predictions on unseen `0.014"` faults.

**Q56. What is OOD abstention (`max p ≥ τ`) and what happened on `E` RF vs SVM?**
If max class probability falls below threshold `τ`, the model declines to classify ("uncertain"). On `E` RF (`τ=0.9`), coverage stayed `83.6%`, selective F1 hit **`1.000`**, `@12:00` FAR dropped to **`0.2%`**, and `FE 6203` FAR to **`3.3%`**. Platt-calibrated SVM failed completely (`97–100%` FAR).

**Q57. Why did `E` SVM fail on `@3:00` OR (`0.000`) and `FE 6203` (`0.251`, `Normal=0.0`)?**
Changing load-zone position (`@3:00`) or bearing housing transfer path (`FE`) shifts dimensionless geometry-band ratios across RBF SVM's tight support-vector boundary.

**Q58. Which feature set would you recommend if a user has `RPM` but NO bearing geometry?**
**`D_baseline_plus_order_norm` (33 feats, RF)** — achieves `0.757 ± 0.296` (`12/12` Normal) without needing `Z, d, D, θ`, though note its raw-amplitude sensitivity (`0.5×` RF drops to `0.392`).

**Q59. Which feature set would you recommend overall when `RPM` and geometry are both known?**
**`E_scale_invariant_robust` (53 feats, RF)** — best balance of Protocol B stability (worst fold `0.549`), exact `0.5×–5×` gain invariance, `0 HP` `0.998`, `@12:00` `0.857`, untouched `FE` `0.714`, and honest OOD abstention.

**Q60. Why did SK select `[3500, 4500] Hz` in Phase 6, beating `[1500, 4500] Hz`?**
Housing resonance sits near `~4.2 kHz`. Narrowing out non-resonant low frequencies boosted impulse SNR — lifting `E` SVM from **`0.408 → 0.633` (+0.225)**! (And remember to disclose `FIN-02`: pooled SK vs new default `per_window_mean`.)

---

### Part E — Research Methodology, Leakage & Statistics (Q61–Q75)

**Q61. Define data leakage in one sentence.**
Any information from the evaluation/test set (or future target) influencing training, preprocessing, feature engineering, tuning, or evaluation.

**Q62. List five distinct ways leakage was prevented in this project.**
1) Disjoint `recording_id` splits, 2) zero duplicate `source_hash` SHA-256 across partitions, 3) held-out fault diameters absent from train/val in Protocol B, 4) target-revealing metadata stripped by `assert_features_are_clean`, 5) scalers, `SelectKBest`, SK band selection, tuning, and calibration fitted strictly inside `train_df`.

**Q63. Why did Protocol C still score `0.9970` (RF) / `1.0000` (SVM) with `overlap = 0.0`?**
Even without overlapping samples, windows from the same `.mat` recording share identical pit amplitude, mounting resonance, and noise floor — proving leakage occurs at the **recording level**, not just the sample-overlap level!

**Q64. What is `FIN-01` (recording-level vs physical-bearing-level CV)?**
In Protocol B holdout `0.014"`, grouping internal CV by `recording_id` still puts other motor loads (`0, 1, 2, 3 HP`) of the *exact same 7 physical bearings* into both train and val folds, inflating CV F1 to **`0.958` RF / `0.922` SVM** vs physical-bearing 2-fold CV **`0.537` RF / `0.351` SVM**!

**Q65. Why couldn't we just fix `FIN-01` by grouping on `physical_bearing` for `Normal` too?**
Because CWRU only provides **4** Normal baseline recordings (`97–100.mat`) on one rig — there aren't enough independent Normal bearings to hold one out for calibration, one for validation, and one for test without losing class representation.

**Q66. What is calibration-fold reuse?**
`CalibratedClassifierCV` reuses the exact same 3-fold `StratifiedGroupKFold` partition of `train_df` already used for hyperparameter tuning, slightly making calibrated probabilities over-optimistic.

**Q67. Why must Protocol A and Protocol B now be called "development benchmarks"?**
Because we inspected their scores across Phases 1–6 to guide design choices (e.g., choosing `F` for robustness runs). Repeated test-set exposure invalidates treating them as untouched final confirmation.

**Q68. What is the difference between `CWRU 12k Fan-End` and a true external dataset?**
`FE 6203-2RS` is an untouched **bearing model and sensor**, which tests housing/geometry transfer honestly — *but* it shares the exact same CWRU test rig, motor, and EDM defect process. `NASA IMS`, `Paderborn KAt`, and `Zenodo PU` were unreachable (`HTTP 403` / self-signed TLS / timeout).

**Q69. Why are Wilson 95% CIs "approximate", NOT "exact"?**
Wilson score intervals invert the normal (`z`) approximation to the binomial distribution — not the exact binomial CDF (Clopper–Pearson). Moreover, they assume independent Bernoulli trials, whereas cross-load recordings are dependent.

**Q70. Why shouldn't you run a t-test across the 12 Protocol B folds claiming `p < 0.01`?**
Those 12 folds reuse overlapping subsets of the same 40 recordings (`3` diameters × `4` rotated Normal files). They are **not** 12 independent experiments, so `mean ± SD` is descriptive sensitivity, not IID inferential evidence.

**Q71. How does the `0.011"` vs `0.050"` pit depth confound NTN `0.028"`?**
You can't tell whether the `0.0%` collapse came from `0.028"` diameter, `4.5×` deeper pit (`0.050"`), NTN vs SKF manufacturing, or sensor shift — all four variables changed at once!

**Q72. What is the CWRU prose `@3:00`/`@6:00` discrepancy?**
CWRU's webpage prose and data tables occasionally swap `@3:00`/`@6:00` naming conventions for certain outer-race files. Our `cwru_catalog.py` preserves the exact table positions verbatim and documents the discrepancy.

**Q73. Why wasn't `100.mat` verified purely by trusting CWRU's filename label?**
We checked actual sample counts and spectral comparisons against native `48 kHz` `109.mat` to confirm `97–100.mat` are genuinely `48,000 Hz` (not `12,000 Hz`).

**Q74. Why is `99.mat` famous in CWRU debugging?**
It contains **two** time-series keys: stale `X098_DE_time` (correlation `-0.086` with `X099_DE_time`!) and the real `X099_DE_time`. Picking the "first `*_DE_time` key" silently loads the wrong recording!

**Q75. Why did `CWRU` `98.mat`, `99.mat`, and `3001–3008.mat` need explicit RPM handling?**
They omit the `RPM` variable completely inside the `.mat` file. Training logs catalog approximate RPM explicitly, whereas strict `schema v2` inference refuses to silently guess RPM!

---

### Part F — Math & Formulas (Q76–Q85)

**Q76. Calculate the RMS of `[3, -3, 3, -3]`.**
`sqrt((9+9+9+9)/4) = sqrt(9) = 3`.

**Q77. What is the RMS of a pure sinusoid `A sin(2πft)`?**
`A / sqrt(2) ≈ 0.7071 A`. (Used directly in `test_features_math.py`!)

**Q78. What is the exact Fisher excess kurtosis of a constant signal vs a pure sinusoid?**
Constant: undefined (`0/0`) — handled safely to return **`0.0`**. Pure sinusoid: **`-1.5`** (platykurtic — flatter tails than Gaussian `0`).

**Q79. What is the frequency bin spacing `Δf` for `fs = 12000 Hz`, `N = 2048`?**
`Δf = fs / N = 12000 / 2048 = 5.859375 Hz`.

**Q80. What is the formula for `BPFO` and `BPFI` (at contact angle `θ = 0°`)?**
- `BPFO = (Z/2) · f_r · (1 - d/D)`
- `BPFI = (Z/2) · f_r · (1 + d/D)`
*(Notice `BPFO + BPFI = Z · f_r` — exact sanity check! For SKF 6205: `3.5848 + 5.4152 = 9.0000`!)*

**Q81. What is the formula for `FTF` and `BSF` (at `θ = 0°`)?**
- `FTF = (1/2) · f_r · (1 - d/D)` *(Notice `BPFO = Z · FTF`!)*
- `BSF = (D / (2d)) · f_r · (1 - (d/D)^2)`

**Q82. Compute `BPFI` for `SKF 6205-2RS` at `1721 RPM` (`108.mat`).**
`f_r = 1721 / 60 = 28.683 Hz` → `BPFI = 5.4152 × 28.683 = 155.3 Hz`. (And notice `156.1 Hz` on the live Streamlit envelope peak — right inside `tol = 8.8 Hz`!)

**Q83. How is spectral entropy normalized to `[0, 1]`?**
Treat normalized PSD bins as a probability distribution `p_i = P_i / sum(P)`, compute `H = -sum(p_i log(p_i))`, and divide by `log(M)` (number of bins). `0` = pure single tone; `1` = perfectly flat white noise.

**Q84. What is the Wilson score CI formula concept?**
It finds the two values of true proportion `p` whose z-score relative to observed `p_hat` equals `±1.96`, guaranteeing the interval stays inside `[0, 1]` even when `p_hat = 1.0` (e.g., `10/10` → **`[0.7225, 1.0000]`**, NOT `[1.0, 1.0]`!).

**Q85. How do you compute F1 score from precision `P` and recall `R`?**
Harmonic mean: `F1 = 2PR / (P + R)`. Notice F1 drops near `0` if *either* precision or recall collapses!

---

### Part G — Python & Software Engineering (Q86–Q95)

**Q86. Why store config in YAML (`configs/*.yaml`) and validate into frozen dataclasses (`ProjectConfig`)?**
Experiments become reproducible, diffable artifacts rather than magic constants buried in scripts; `validate_config` catches bad overlaps, `bool` pretending to be `int`, or empty grids immediately.

**Q87. Why use atomic `.tmp → rename` downloads in `acquisition.py`?**
If internet drops mid-download, you never leave a half-written corrupted `.mat` file pretending to be complete.

**Q88. How does `phase6_features.py` guarantee train/inference parity?**
Both training (`ablation.py`) and inference (`predict.py`, `demo_service.py`) call the exact same `extract_phase6_features_table()` with validated `feature_set` and saved `envelope_band_hz` / `order_bands`.

**Q89. Why does `persistence.py` enforce `schema_version` as integer `1` or `2` and reject `bool`?**
In Python, `isinstance(True, int)` is `True` and `True == 1`! Rejecting `bool` prevents malformed JSON metadata from slipping past schema checks (`FIN-03`).

**Q90. What does the SHA-256 sidecar check in `.meta.json` protect against — and what does it NOT protect against?**
It catches accidental corruption or swapping a `.joblib` file without updating `.meta.json`. It does **NOT** provide cryptographic authenticity against an attacker who can edit *both* files — only trust local artifacts you generated!

**Q91. Why did `demo_service.py` forbid uploading `.joblib`/`.pkl` files?**
Python `pickle` / `joblib.load()` executes arbitrary Python code upon deserialization (Remote Code Execution risk). Uploaded models are banned completely; the app only lists trusted local models under `artifacts/`.

**Q92. Why keep Streamlit inside `[project.optional-dependencies] demo`?**
So core CLI/research users and CI don't have to install Streamlit and its transitive dependencies just to run tests or reproduce experiments.

**Q93. What did `_WeightedSVMPipeline` fix in `ablation.py`?**
`sklearn`'s `CalibratedClassifierCV` passes `sample_weight` to `estimator.fit(..., sample_weight=...)`, which `Pipeline` rejects unless routed to `svc__sample_weight`. The wrapper forwards weights cleanly with zero warnings.

**Q94. Why normalize line endings to LF in `.gitattributes`?**
On Windows (`core.autocrlf=true`), `git archive` converted `\n` to `\r\n`, changing SHA-256 hashes of archived baseline files and breaking `test_baseline_v1_checkpoint_preserved_intact`!

**Q95. Why enforce `predict.py` rejecting missing `--sampling-rate` / `--rpm` / `--bearing-model`?**
Silent assumptions (like guessing `12 kHz` for a `48 kHz` file or `1750 RPM` for a variable motor) silently shift *every* FFT and defect frequency by `2–4×`. Refusing loudly is safer than producing confident garbage!

---

### Part H — Testing, Security & Debugging (Q96–Q100)

**Q96. How do you test signal-processing math without trusting the real CWRU dataset?**
Use **analytically known synthetic signals**: constant array (RMS=`c`, kurt=`0`), pure sinusoid (RMS=`A/√2`, kurt=`-1.5`, exact peak bin), amplitude-modulated carrier `(1 + 0.5 cos(2π·107t)) cos(2π·4000t)` (Hilbert envelope peaks cleanly at `107 Hz`!).

**Q97. What numerical edge case hit `envelope.py` on `1e308` signals?**
`np.ptp(arr)` computes `max - min`, overflowing `float64` to `inf` and raising a `RuntimeWarning`. Fix: `bool(np.all(arr == arr[0]))` (`FIN-07`).

**Q98. Describe the class-ordering bug caught in Phase 6 abstention.**
YAML listed `['Normal', 'InnerRace', 'Ball', 'OuterRace']`, but scikit-learn sorts `estimator.classes_` alphabetically (`['Ball', 'InnerRace', 'Normal', 'OuterRace']`), turning `selF1` into `~0.50` until we indexed with `est.classes_` and added a regression test!

**Q99. What did `pip-audit` find, and why wasn't it patched immediately?**
`pillow 13.0.0` (transitive dep of `matplotlib`) had **`CVE-2026-137940`** (`CWE-190` overflow in `PIL.ImageMath` on crafted mode-`I` TIFFs) with **`fix_versions: []`** (no patched release yet). Reachability: this repo never calls `PIL.ImageMath` or parses untrusted TIFFs.

**Q100. Why are there `3` expected warnings in pytest?**
`sklearn.feature_selection.f_classif` warns on constant synthetic test columns (divide-by-zero F-stat → `0` score). We deliberately left real sklearn warnings visible instead of suppressing all warnings globally.

---

### Part I — Limitations, Failure Cases & Follow-Up Traps (Q101–Q105)

**Q101. "Your Protocol B F1 jumped from `0.494` to `0.773` — does that prove it's ready for a factory?"**
**No!** Still one CWRU lab rig, fixed speed, EDM single-point pits, `4` Normal recordings, `0.014"` still `0.554`, `@3:00` SVM `0.000`, NTN `0.0%`, and external rigs (`NASA IMS`, `Paderborn`) remain unverified.

**Q102. "Why didn't you use neural networks like a 1D-CNN to push `0.014"` to `95%`?"**
With `40` files (`12` fault bearings total, `4` Normal), a 1D-CNN has even greater risk of memorizing recording signatures — *and* optimizing until `0.014"` looks great on a repeatedly viewed dev benchmark risks overfitting the benchmark itself.

**Q103. "If you run `phase6_ablation.py` today with default `envelope.py`, will you get `[3500, 4500] Hz`?"**
Great catch! `FIN-02` changed the default SK pooling to `"per_window_mean"`, which selects `[2500, 3500] Hz` on Protocol A (`0.85` vs `0.73`). Archived `reports/phase6/` remains locked to `"pooled"` (`[3500, 4500] Hz`), which is kept opt-in for exact reproduction. Re-running under `"per_window_mean"` is honest future work.

**Q104. "How did you verify you didn't accidentally break the v1 baseline during Phase 6?"**
We snapshotted `baselines/v1_baseline/` with SHA-256 hashes of all 17 original files/reports, AND reproduced v1 from raw `.mat` files in a brand-new venv (`42/42` split-model records checked, **`metric_mismatches = 0`**).

**Q105. "What is the single highest-impact next scientific experiment if you had one more month?"**
Acquire a genuinely **independent multi-rig dataset** (e.g., Paderborn KAt or NASA IMS run-to-failure with natural spalling & multiple independent Normal bearings), separate tuning/calibration/test by **physical bearing** (fixing `FIN-01`), and re-run Phase 6 under `per_window_mean` SK without touching the new test rig until the very end!

---

## 3. Realistic Mock Interview (10 Tough Turns)

**Interviewer:** "I see `0.999` accuracy in some projects on CWRU. Why is yours only `0.49` baseline and `0.71–0.77` after Phase 6?"  
**Candidate:** "I reproduced `0.9986` RF / `1.0000` SVM in Protocol C by randomly splitting overlapping windows — and even `0.997–1.000` with zero overlap, proving the model was memorizing recordings rather than learning fault physics. When we hold out an entire fault diameter (`0.007"`, `0.014"`, `0.021"`), amplitude stops correlating monotonically with size — `OR014@6` is actually 6× quieter (`0.094 g`) than `OR007@6` (`0.600 g`). That's why naive time+FFT drops to `0.494` / `0.467`, and physics-informed features recover it to `0.713–0.773`."

**Interviewer:** "Wait — `SelectKBest(20)` pushed SVM to `0.773` on `E`. Why didn't you pick that as your sole recommended model?"  
**Candidate:** "Two reasons: first, it dropped Normal recall from `12/12` to `11/12` compared to RF `E` (`12/12`, worst fold `0.549`). Second, Platt-calibrated RBF SVM gave `97–100%` false acceptance on out-of-distribution `@12:00` and `FE 6203` recordings, whereas RF `E` at `τ=0.9` rejected `99.8%` of `@12:00` and `96.7%` of `FE 6203`! And on `FE 6203`, geometry-parameterized SVM collapsed to `Normal=0.0`."

**Interviewer:** "Hold on — isn't your internal CV in Protocol B still leaking?"  
**Candidate:** "Yes, and we explicitly documented that as `FIN-01` in `docs/final_verification_report.md`. Grouping CV by `recording_id` inside `train_df` keeps other motor loads of the same 7 physical bearings in train and val, which inflated CV F1 (`0.958` RF on `0.014"`) versus a diagnostic physical-bearing 2-fold CV (`0.537` RF, `0.351` SVM). Fixing it fully requires more independent Normal bearings than CWRU's 4 files."

**Interviewer:** "Walk me through the bug in Spectral Kurtosis you found during audit."  
**Candidate:** "Pooling `|X|^2` and `|X|^4` across all training windows mixed heterogeneous classes. Even on two *stationary* colored Gaussian noise sources, pooled SK spiked to `3.57` instead of `≈ 0`. Switching the default in `envelope.py` to `per_window_mean` dropped that artifact to `0.42` (`0.01` for median), and we kept `pooled` opt-in solely to reproduce the archived Phase 6 outputs transparently."

**Interviewer:** "Did you run a security scan? Any vulnerabilities?"  
**Candidate:** "Yes — `pip-audit` in an isolated venv scanned 43 packages and flagged one unpatched transitive dependency of Matplotlib: `pillow 13.0.0` (`CVE-2026-137940`, `fix_versions: []`, overflow in `PIL.ImageMath` on crafted mode-`I` TIFFs). We don't call `PIL.ImageMath` or parse untrusted TIFFs, and we documented it rather than hiding it. Also, `.joblib` uses pickle, so our Streamlit app blocks model uploads completely."

**Interviewer:** "Give me one experiment that *failed*."  
**Candidate:** "We hypothesized `RobustScaler` would protect SVM from impulsive outliers. It actually *hurt* SVM across `D`, `E`, and `F` (`D: 0.588 → 0.476`) because sparse envelope ratios have tiny IQRs, so dividing by IQR blew fault spikes up and warped the RBF kernel."

**Interviewer:** "What does `94%` core coverage prove?"  
**Candidate:** "It proves the math, preprocessing, leakage checks, and inference guards work reliably — *not* that the model generalizes to industrial factories."

**Interviewer:** "How about your Streamlit demo — does it re-implement feature extraction?"  
**Candidate:** "No — `demo_service.py` calls the exact `load_cwru_mat`, `segment_recording`, `phase6_features`, and `predict_recording` functions from the core package, enforces a 25 MB upload cap, blocks pickle uploads, and verifies SHA-256 sidecars on trusted local models."

**Interviewer:** "Be honest — did you do all of this alone from scratch?"  
**Candidate:** "I used AI-assisted engineering workflows alongside structured auditing and verification, and I'm focused on genuinely understanding, explaining, reproducing, and defending every module, formula, and failure mode myself — which is why every single number in this repo comes from executed code and logged artifacts rather than claims."

**Interviewer:** "What's the very first thing you'd improve next?"  
**Candidate:** "Run on an independent multi-rig dataset like Paderborn or NASA IMS with natural spalling, enforce physical-bearing CV splits throughout, and re-run Phase 6 using `per_window_mean` SK before ever touching the new test rig."

*(Next: [07_practical_exercises.md](07_practical_exercises.md))*
