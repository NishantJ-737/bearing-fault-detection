# Interview Preparation & Learning Guide — Bearing Fault Detection

> **Integrity note:** Study this guide so you genuinely understand every equation, assumption, failure mode, and line of code. Be transparent about your learning process and tools used when asked; never misrepresent how work was created.

---

## 1. Elevator Pitches

### 30-Second Explanation
> "This project classifies rolling-element bearing faults—Normal, Inner Race, Ball, and Outer Race—from real accelerometer recordings in the CWRU dataset. Instead of randomly splitting windows (which leaks recording fingerprints and produces fake ~1.00 accuracy even with zero overlap), I apply a matched `5 kHz` low-pass filter, isolate recordings and motor loads, and run a **12-fold Leave-One-Fault-Size-Out** benchmark (`3 sizes × 4 Normal loads`). Random splitting gives ~0.999–1.000 macro-F1, unseen `3 HP` load gives `0.902` (RF) / `0.920` (SVM), and unseen fault sizes drop to **`0.494 ± 0.119` (RF) / `0.467 ± 0.263` (SVM)**—showing why rigorous validation matters."

### 2-Minute Explanation
> "Bearings are critical rotating-machinery components; early cracks on the inner race, outer race, or balls create faint periodic impacts in vibration signals. Using the official Case Western Reserve University (CWRU) dataset, I built a modular Python pipeline with NumPy, SciPy, scikit-learn, Pandas, and Matplotlib.
>
> First, inspecting the real `.mat` files caught key dataset quirks: `99.mat` stores a stale `X098_DE_time` variable alongside `X099_DE_time`; NTN `0.028"` files use a different bearing manufacturer and 4.5× deeper pits than SKF; and the Normal baseline files (`97–100.mat`) are 48 kHz while the drive-end fault files are 12 kHz—verified by matching high-frequency peaks and anti-alias rolloff against `109.mat`. I anti-alias downsampled Normal files 4:1 to 12 kHz using `resample_poly` so the model can’t cheat on bandwidth.
>
> Next, I split signals into 2,048-sample windows (0.171 s, 50% overlap) *after* tracking recording provenance and extracted 22 active features: 9 time-domain features (RMS, excess kurtosis, crest factor, peak-to-peak, etc., intentionally dropping post-DC-removal `mean` residuals) and 13 Hann-windowed FFT features (dominant frequency, spectral centroid/bandwidth/entropy, and band energies/ratios).
>
> Finally, I ran three protocols with automated leakage assertions, `StratifiedGroupKFold` CV, and group-aware Platt calibration: (C) naive random window splitting (diagnostic only: 0.999–1.000 macro-F1 even at `overlap=0.0`), (A) recording-level holdout on unseen `3 HP` load (`0.902` RF / `0.920` SVM window macro-F1; `10/10` RF, `9/10` SVM), and (B) **12-fold** Leave-One-Fault-Size-Out across `0.007"`, `0.014"`, `0.021"` × all 4 Normal loads (RF **`0.494 ± 0.119`**, `Normal 12/12` vs SVM **`0.467 ± 0.263`**, `Normal 9/12`—reversing the biased `Normal_3`-only ranking!). Off-center outer race (`@12:00` 23–31% recall) and NTN `0.028"` transfer (`0.0%` both models) confirm severe single-rig brittleness. Phase 6 then added Hilbert envelope demodulation, training-only Spectral Kurtosis, physics-informed defect frequencies, and scale-invariant robust features—raising Protocol B RF to **`0.757` (D) / `0.713` (E)** and SVM+`SelectKBest(20)` to **`0.773` (E)**. The workflow is CLI-driven, checksum-verified, and covered by **99 automated pytest tests** (`94%` core module coverage, `79%` total incl. `ablation.py`)."

---

## 2. Core Concepts Explained Simply

### What is a bearing and how do faults happen?
A deep-groove ball bearing has four parts: **inner race** (spins with the shaft), **outer race** (fixed in housing), **balls** (roll between races), and **cage** (keeps balls spaced). Repeated cyclic stress, poor lubrication, contamination, or misalignment can chip tiny pits (spalls) into a race or ball. Every time a ball rolls over a pit, it causes a tiny sharp impact—making the motor housing vibrate in a repeating pattern.

### Why vibration analysis works
Different fault locations create impacts at different repeating frequencies (dependent on bearing geometry and shaft speed `f_r = RPM / 60`). For CWRU's drive-end **SKF 6205-2RS JEM** bearing:
- `BPFI = 5.4152 × f_r` (Inner Race)
- `BPFO = 3.5848 × f_r` (Outer Race)
- `FTF = 0.39828 × f_r` (Cage)
- `2 × BSF = 4.7135 × f_r` (Ball hitting both races)

At 1,797 RPM (`f_r ≈ 29.95 Hz`), `BPFI ≈ 162.2 Hz`, `BPFO ≈ 107.4 Hz`, `2 × BSF ≈ 141.2 Hz`.

### Why divide signals into windows?
A raw 10-second signal at 12 kHz has ~121,000 samples—too few *examples* (only 40 `.mat` files) to fit ML classifiers directly. Slicing into **2,048-sample windows** (`2048 / 12000 ≈ 0.171 s`, covering ~5 shaft revolutions) yields 4,643 local snapshots, and `2048 = 2^11` makes FFT fast (`Δf = 12000 / 2048 = 5.86 Hz`). **Crucial rule:** windowing helps us summarize local physics, *not* create independent test subjects—windows from the same `.mat` file must stay on the same side of train/test!

### Key Mathematical Formulas

1. **RMS (Root Mean Square):**
   $$\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} x_i^2}$$
   Measures overall vibration energy/intensity. For a pure sine wave of amplitude $A$, $\text{RMS} = A / \sqrt{2}$.

2. **Excess (Fisher) Kurtosis:**
   $$\kappa = \frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^4}{\sigma^4} - 3$$
   Measures "spikiness" / heavy tails. Gaussian noise ≈ `0.0` (Pearson = `3.0`); sine wave = `-1.5`; sharp periodic bearing impacts push kurtosis much higher (e.g., `IR014` averages `17.61`!).

3. **Crest Factor:**
   $$\text{CF} = \frac{\max |x_i|}{\text{RMS}}$$
   Scale-invariant impulsiveness metric (a pure sine wave has $\text{CF} = \sqrt{2} \approx 1.414$).

4. **Discrete Fourier Transform (FFT):**
   $$X_k = \sum_{n=0}^{N-1} (x_n w_n)\, e^{-j 2\pi k n / N}$$
   Decomposes a time window into sinusoids at frequencies $f_k = k \cdot f_s / N$ (up to Nyquist $f_s / 2 = 6000\text{ Hz}$). Multiplying by a **Hann window** $w_n$ reduces **spectral leakage** (energy smearing across adjacent bins when a signal doesn't complete an integer number of cycles).

5. **Spectral Centroid & Bandwidth:**
   $$f_c = \frac{\sum_k f_k P_k}{\sum_k P_k}, \qquad B = \sqrt{\frac{\sum_k (f_k - f_c)^2 P_k}{\sum_k P_k}}$$
   Power-weighted mean and spread of the spectrum.

6. **Normalized Spectral Entropy:**
   $$H = -\frac{\sum_k p_k \ln p_k}{\ln K}, \qquad p_k = \frac{P_k}{\sum_j P_j}$$
   Near `0` when energy sits in one narrow tone; near `1` when energy spreads flat like white noise.

---

## 3. What Our Actual Results Demonstrate — and Do NOT Demonstrate

### What they demonstrate
- Random window splitting (Protocol C) produces **0.9986–1.0000** macro-F1 (**0.9970 / 1.0000 even with `overlap = 0.0`!**) because windows from the same recording share background noise and resonance fingerprints.
- On unseen `3 HP` load (Protocol A, matched `5 kHz` low-pass), performance is **0.9019** (RF, `10/10` rec, approx. Wilson score binomial 95% CI `[0.723, 1.000]`) / **0.9199** (SVM, `9/10` rec, approx. Wilson score binomial 95% CI `[0.596, 0.982]`).
- Leave-One-Load-Out across all 4 loads reveals unloaded `0 HP` (`Normal_0`, 58 windows, higher RMS `0.0707 g`) gives **0.0** Normal recall for SVM (`0.7268` win F1) vs `1.0` for RF (`0.8669` win F1), whereas loads `1–2 HP` hit `0.997–1.000`.
- On **12-fold** unseen fault-diameter LOFSO (`3 sizes × 4 Normal loads`, matched `5 kHz` LP), **Random Forest outperforms RBF SVM**: RF **`0.4938 ± 0.1187`** (`Normal` recall `12/12`) vs SVM **`0.4667 ± 0.2628`** (`Normal` recall `9/12`, `0.0` on `Normal_0`). `0.014"` collapses (`~0.26–0.35`) because `OR014@6` RMS (`0.096 g`) ≈ `Normal` (`0.06 g`)!
- Off-center outer race (`@12:00`: `23.3%` RF / `30.9%` SVM; `@3:00`: `0.0%` RF / `99.3%` SVM) and NTN `0.028"` (`0.0%` both models, all 934 clamped to `OuterRace`) confirm severe single-rig brittleness.

### What they do NOT demonstrate
- **Not industrial reliability:** CWRU is a clean laboratory rig with EDM-seeded single-point faults—real machines have variable speeds, multi-fault wear, background plant noise, and gradual degradation.
- **Not statistically broad Normal-class validation:** Only 4 Normal `.mat` recordings exist in CWRU, so each test set contains only 1 Normal recording.
- **Not complete outer-race position coverage:** `@3:00` and `@12:00` are missing for `0.014"`, so primary splits use `@6:00` only.

---

## 4. 55+ Interview Questions & Answers

### A. Domain & Vibration Physics
1. **What is a rolling-element bearing?** A mechanical component (inner race, outer race, balls, cage) that supports a rotating shaft while reducing friction.
2. **Name the four bearing conditions classified here.** Normal (healthy), Inner Race fault, Ball (rolling-element) fault, and Outer Race fault.
3. **Why does a bearing defect show up in vibration data?** Each ball hitting a pit generates a short impact impulse that rings the bearing housing's structural resonances at a repeating defect frequency.
4. **What are BPFO, BPFI, BSF, and FTF?** Ball Pass Frequency Outer race (`3.5848 f_r`), Inner race (`5.4152 f_r`), Ball Spin Frequency (`2 × BSF = 4.7135 f_r` per CWRU table), and Fundamental Train/Cage Frequency (`0.39828 f_r`).
5. **Why is an outer-race fault sensitive to `@3:00`, `@6:00`, `@12:00`?** The outer race is stationary, so fault position relative to the bearing load zone controls impact strength and SNR.
6. **Why does an inner-race fault create sidebands around BPFI?** Because the defect rotates into and out of the load zone once per shaft revolution (`f_r`), amplitude-modulating the impacts.
7. **Why are ball faults notoriously hard to diagnose?** A ball both orbits and spins; the defect strikes inner/outer races unevenly and can even stay partly out of contact, weakening or smearing fault signatures.
8. **What is the Nyquist frequency at 12,000 Hz?** `6,000 Hz` (`f_s / 2`). Frequencies above it fold back (alias) unless filtered out before sampling/downsampling.
9. **What is aliasing?** High-frequency content masquerading as lower frequencies after undersampling or downsampling without a low-pass anti-alias filter.
10. **How did you avoid aliasing when downsampling Normal files?** Using `scipy.signal.resample_poly(signal, up=1, down=4)`, which applies a FIR low-pass anti-aliasing filter before decimating 48 kHz → 12 kHz.

### B. CWRU Dataset & Data Engineering
11. **What is the CWRU Bearing Dataset?** A public benchmark of accelerometer recordings from a 2 hp motor test rig collected at Case Western Reserve University across loads 0–3 HP and EDM-seeded faults.
12. **Which bearing was used for `0.007"`, `0.014"`, `0.021"` vs `0.028"`?** SKF `6205-2RS JEM` (fault depth `0.011"`) for `0.007"–0.021"`, and NTN equivalent (fault depth `0.050"`) for `0.028"` (and `0.040"` OR).
13. **Why did you exclude `0.028"` from primary SKF splits?** Different bearing manufacturer, 4.5× deeper pit, and no outer-race `0.028"` data—mixing them confounds fault size with hardware change.
14. **How did you discover `99.mat` had a bug/quirk?** Running our validator rejected `99.mat` for ambiguous `*_DE_time` keys: `X098_DE_time` (stale workspace variable) and `X099_DE_time` were both saved in the file.
15. **How did you fix `99.mat` cleanly?** When multiple keys match `*_DE_time` and the filename is numeric, `resolve_cwru_signal_key` picks `X{int(stem):03d}_{sensor}_time` (`X099_DE_time`), while still rejecting genuinely ambiguous files.
16. **Why did `3001.mat`–`3008.mat` still load cleanly?** They use non-matching prefixes (`X056_DE_time`, `X051_DE_time`), so suffix matching (`endswith("_DE_time")`) handled them without hardcoding IDs.
17. **How did you prove `97–100.mat` are 48 kHz and not 12 kHz?** Comparing `97.mat` (243,938 samples) with known 48 kHz `109.mat` (also 243,938 samples) showed identical structural peaks at `4141–4144 Hz`, `4261–4264 Hz`, `8402–8409 Hz`, and matching `-10 dB` anti-alias rolloff at `~21.4–21.6 kHz`.
18. **What happens if you mix 48 kHz Normal with 12 kHz Faults without resampling?** A classifier can trivially separate Healthy vs Faulty using bandwidth/sampling-rate artifacts instead of real bearing physics.
19. **What did you notice about CWRU's official `@3:00` vs `@6:00` documentation?** The `12k` data table labels `@6:00` as centered in the load zone, while one paragraph in `apparatus-and-procedures` says `3 o'clock` is in the load zone. We preserved table labels verbatim and documented the discrepancy.
20. **How did you detect duplicate recordings?** Hashing contiguous `float64` signal bytes with SHA-256 so even renamed copies are caught and kept out of opposite splits.
21. **Why is there a class imbalance in the primary subset?** Only 4 Normal `.mat` recordings exist vs 12 each for IR, Ball, and OR (`3:1` recording ratio; `409` Normal vs `1410–1413` Fault windows ≈ `3.45:1`).

### C. Signal Processing & Features
22. **Why choose `window_length = 2048` and `overlap = 0.5`?** `2048` is a power of 2 (fast FFT), lasts `0.171 s` (~5 shaft revolutions at 1730–1797 RPM), gives `Δf = 5.86 Hz`, and 50% overlap smooths window-boundary tapering loss.
23. **Why subtract DC offset per window?** Piezoelectric sensors often carry a tiny constant bias (~0.01 g); removing per-window mean prevents DC bias from inflating RMS/energy and FFT bin 0 without learning anything from other windows or test data.
24. **What is the difference between `kurtosis` Fisher vs Pearson?** Fisher (excess) kurtosis subtracts 3 so a Gaussian distribution is `0.0`; Pearson leaves Gaussian at `3.0`. We explicitly configure and document `fisher=True, bias=True`.
25. **What is the difference between *spectral leakage* and *data leakage*?** Spectral leakage is FFT energy spreading across neighboring frequency bins due to finite-window truncation (mitigated by a Hann taper). Data leakage is information from test/validation contaminating training (mitigated by recording-level splitting and pipelines).
26. **Why apply a Hann window before FFT?** It smoothly tapers signal ends toward zero, greatly lowering sidelobe leakage compared to a rectangular cut.
27. **Why compute both band energy AND band ratio?** Band energy reflects absolute power (sensitive to amplitude/fault size), while band ratio (`band / total`) is scale-invariant and describes spectral *shape*.
28. **Why exclude FFT bin 0 (DC)?** DC carries no oscillatory vibration fault information; excluding it ensures dominant frequency and spectral centroid capture real dynamic motion.
29. **What numerical-stability issue did your adversarial tests catch?** Signals of magnitude `1e200` overflowed `np.std`, `scipy.stats.kurtosis`, and `amp^2`. Scaling centered signals by `max(|x - mean|)` before computing `std`, `skew`, `kurtosis`, and normalized FFT eliminated the overflow bug.
30. **What happened when a signal was all zeros or constant?** Safe guards return `rms=0` (for zeros), `kurtosis=0.0` (Fisher) / `3.0` (Pearson), `skewness=0.0`, `crest_factor=0.0`, and `fft_spectral_entropy=0.0`—no NaNs or division-by-zero.
31. **Which features mattered most to Random Forest?** `peak_to_peak`, `fft_band_energy_1500_3000_hz`, `fft_band_ratio_1500_3000_hz`, `std`, `var`, `signal_energy`, `rms`, and `peak`—heavily amplitude-driven, explaining why LOFSO struggled when fault amplitudes shifted non-monotonically.
32. **Why is Hilbert envelope analysis a top future improvement?** Raw FFT buries low-frequency defect rates (`107–162 Hz`) under shaft tones and noise; demodulating a high-frequency resonance band via `|hilbert(x)|` exposes `BPFO`, `BPFI ± f_r`, and `2×BSF` directly.

### D. Machine Learning & Modeling
33. **Why include a `DummyClassifier` baseline?** To confirm our ML models substantially beat majority-class guessing (`0.30` acc / `0.116` macro-F1).
34. **How does Random Forest work?** It trains many decision trees on bootstrapped data samples with random feature subsets at each split and averages/votes their predictions, lowering variance compared to a single tree.
35. **Why choose Random Forest here?** Works well on small-to-medium tabular features, captures nonlinear interactions, needs no feature scaling, handles class weights, and provides interpretable feature importances.
36. **How does an RBF SVM work?** It maps features implicitly via $K(u, v) = \exp(-\gamma \|u - v\|^2)$ and finds a maximum-margin separating hyperplane between classes.
37. **Why does SVM strictly require feature scaling while RF does not?** Tree splits depend only on feature ordering (monotonic invariant). RBF kernel distances are Euclidean—without scaling, `fft_spectral_centroid_hz` (~3,000) would crush `rms` (~0.3) and `kurtosis` (~0–17).
38. **Why put `StandardScaler` inside a scikit-learn `Pipeline`?** So during cross-validation and final training, mean/std are computed strictly from training folds—never touching validation or test data.
39. **Why did you use `CalibratedClassifierCV(SVC(...), ensemble=False)`?** `SVC(probability=True)` is deprecated in `scikit-learn 1.9+` (removed in 1.11). Wrapping `SVC` in `CalibratedClassifierCV` removes deprecation warnings while calibrating probabilities strictly inside training data.
40. **How did you handle class imbalance during training?** `class_weight="balanced"` in both RF and SVC, plus optimizing and reporting `f1_macro` and `balanced_accuracy` instead of raw accuracy alone.
41. **Why can't Random Forest extrapolate to NTN `0.028"` amplitudes?** Trees partition training feature space into axis-aligned boxes; any value above the highest training split falls into the outermost leaf (here, `OuterRace`).
42. **Why did auditing `CalibratedClassifierCV` matter so much?** Default `cv=3` ran unshuffled contiguous `StratifiedKFold`, misclassifying 346 `OuterRace` training windows (`train_f1 = 0.9019`, `test_f1 = 0.8768`). Switching to `StratifiedGroupKFold` for both tuning and calibration restored clean training fit (`1.0000`) and lifted Protocol A test macro-F1 (pre-5kHz-LP: `0.9446`, `10/10` rec; final matched `5 kHz` LP: **`0.9199`**, `9/10` rec).
43. **How were hyperparameters chosen?** `GridSearchCV` using `StratifiedGroupKFold` grouped by `recording_id` inside training data only, scoring `f1_macro` (fixing `GroupKFold` dropping `Normal` from one fold). *Important audit caveat:* in Protocol B, grouping CV by `recording_id` still puts other motor loads of the same physical bearing into validation, inflating `cv_f1_macro` (`0.92–0.99`) relative to unseen-diameter test performance (`0.47–0.76`). Test sets were never touched during tuning.
44. **Why avoid deep learning here?** With only 40 physical recordings on one lab rig, deep networks easily overfit recording fingerprints unless evaluated very carefully; classical ML + signal processing keeps the project interpretable and scientifically defensible for an undergrad portfolio.

### E. Data Leakage, Validation & Evaluation
45. **What is data leakage in vibration ML?** When information from the same physical recording, overlapping window, preprocessing fit, or target metadata leaks into training—producing artificially high scores that vanish on new bearings.
46. **Why did Protocol C score ~1.00?** Because 50% overlapping windows from the *exact same* `.mat` files landed in both train and test—the model memorized recording-specific noise and resonance fingerprints.
47. **In Protocol B, how did you split the Normal class if it has no fault diameter?** We rotated all 4 Normal loads (`0, 1, 2, 3 HP`) across all 3 unseen fault diameters (**12 folds total**, 1 held-out Normal load per fold, 3 in train), avoiding any unintended bias toward `Normal_3`.
48. **How do your automated leakage tests verify cleanliness?** They check disjoint `recording_id` sets, disjoint `source_hash` values, absence of the held-out `fault_diameter_in` in train, and absence of metadata column names (`rpm`, `motor_load_hp`, etc.) inside `feature_columns`.
49. **Why is `accuracy` alone misleading here?** Because `Normal` has ~3.45× fewer windows than each fault class; predicting a single majority class still scores ~30% accuracy while scoring `0.116` macro-F1.
50. **Why report BOTH window-level and recording-level metrics?** Window metrics show per-segment consistency; recording metrics reflect actual diagnostic decisions on one bearing test run (you don't deploy a separate alarm per 0.17 s slice without aggregating).
51. **Why did `0.014"` fail worse than `0.007"` and `0.021"`?** In SKF CWRU recordings, `0.014"` is non-monotonic in amplitude: `OR014@6` has RMS `0.096 g` (near Normal `0.059 g`, 6× quieter than `OR007` and `OR021`) and `IR014` has RMS `0.176 g` with kurtosis `17.61`. Models trained on `0.007"` + `0.021"` mistake both for `Ball` (`0.12–0.15 g`).
52. **Why did `NTN 0.028"` collapse completely?** NTN pit depth is `0.050"` (4.5× deeper than SKF `0.011"`), raising Ball RMS to `2.095 g` (15× SKF Ball!) and InnerRace RMS to `0.835 g`. Out-of-distribution inputs broke both models completely.
53. **If you had more time, what is your #1 technical next step?** Having already implemented Hilbert envelope demodulation, training-only Spectral Kurtosis, physics-informed defect frequencies, and fixed-RPM order normalization in Phase 6, the #1 next step is validation on **genuinely independent external multi-rig datasets** (e.g., Paderborn University or NASA IMS) plus physical-bearing-level CV inside training.
54. **Why does `persistence.py` verify SHA-256 before calling `joblib.load`?** `joblib` uses pickle internally, so verifying the sidecar checksum detects accidental corruption or file tampering (though users must still only load artifacts from trusted sources).
55. **What does "reproducible" mean in your project?** Fixed `random_seed=42`, single YAML config, official download URLs with SHA-256 manifests, saved library versions in `.meta.json`, pinned minimum dependency bounds in `pyproject.toml`, and deterministic tests verified in CI.

---

## 5. Cross-Questioning Scenarios to Practice

- **Interviewer:** *"Your baseline Protocol B average macro-F1 is only ~0.494 (RF) / 0.467 (SVM). Doesn't that mean your model is bad?"*
  - **Strong answer:** "No—it means the evaluation is honest. Under naive random splitting (Protocol C), the exact same models hit `0.999–1.000`. That drop matches the CWRU benchmark literature (Smith & Randall 2015; Hendriks et al. 2022) and pinpoints *why* raw RMS/FFT models struggle on unseen fault sizes—especially `0.014"` and NTN `0.028"`. Phase 6 physics-informed features lifted Protocol B RF to **`0.757` (D) / `0.713` (E)** and SVM+`SelectKBest(20)` to **`0.773` (E)**."
- **Interviewer:** *"Wait—did you use test results to pick `C` or `n_estimators`?"*
  - **Strong answer:** "No. Hyperparameters were selected solely by `StratifiedGroupKFold` CV grouped by `recording_id` inside `train_df`. Each test split—3 HP in Protocol A and each held-out diameter in Protocol B—was evaluated once after refitting. *(And note our final audit explicitly discloses that `recording_id`-grouped CV shares physical bearings across loads inside train, inflating CV scores.)*"
- **Interviewer:** *"How could a single file `97.mat` still create subtle leakage if you change `window_length`?"*
  - **Strong answer:** "Changing `window_length` doesn't leak across files as long as we split strictly by `recording_id` and `source_hash` *before* assigning windows to train/test. What *would* leak is splitting overlapping windows of `97.mat` across train and test, which our `verify_split_leakage` assertion explicitly forbids."

---

## 6. Live Demo Script (2 Minutes)

```powershell
# 1. Verify tests & leakage checks pass
pytest -m "not real_data"

# 2. Show dataset manifest & verified exclusions (64 total -> 40 primary SKF, 24 excluded)
bearing-fd validate

# 3. Predict on a held-out 3 HP Inner Race recording (12 kHz)
bearing-fd predict --input data/raw/108.mat --model artifacts/models/svm_rbf_protocol_a.joblib --sampling-rate 12000

# 4. Predict on held-out 3 HP Normal baseline (48 kHz -> auto anti-alias resampled to 12 kHz)
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib --sampling-rate 48000

# 5. Open reports/figures/protocol_comparison.png and confusion_matrices_protocol_b_window.png to discuss findings!
```

---

## 7. Phase 6 Physics-Informed Q&As (Questions 56–65)

56. **What is Hilbert envelope analysis and why does it help detect bearing faults?** Localized spalls generate brief impacts that excite high-frequency housing resonances (here `3.5–4.5 kHz`). Band-pass filtering around that resonance, computing the analytic signal `x_a(t) = x_bp(t) + j·H{x_bp(t)}`, taking `|x_a(t)| - mean(|x_a(t)|)`, and running FFT exposes slow impact repetition frequencies (`BPFO`, `BPFI ± f_r`, `2×BSF`) buried in raw FFTs.
57. **How did you pick the `[3500, 4500] Hz` resonance band without cheating?** Using training-only STFT Spectral Kurtosis (`SK(f) = E[|X|^4]/E[|X|^2]^2 - 2`, Antoni 2006) pooled strictly over unit-normalized **training** windows inside each split. All 16 splits picked `[3500, 4500] Hz` independently (`SK ≈ 6.265` on Protocol A vs `2.861` for `[2500, 3500]`).
58. **What is the difference between fixed-RPM order normalization and true tachometer order tracking?** Fixed-RPM normalization divides frequency bins by a single scalar shaft speed per recording (`order = f / f_r`), correcting constant load-speed shifts (`1730–1797 RPM`). True tachometer order tracking uses instantaneous pulse timestamps to angularly resample variable-speed shafts — impossible from CWRU `.mat` files, which contain at most one scalar `RPM`.
59. **Why did you NOT evaluate physics-frequency features on NTN `0.028"`?** CWRU's official bearing-information table publishes geometry for `SKF 6205-2RS` (DE) and `SKF 6203-2RS` (FE), NOT for the NTN replacement bearing. Substituting SKF 6205 multipliers silently would fabricate physical inputs.
60. **Which Phase 6 feature set performed best on 12-fold Protocol B?** On RF, **`D_baseline_plus_order_norm` (33 feats, no bearing geometry needed)** reached **`0.7567 ± 0.2960`** (vs baseline `0.4938`). For stability and invariance, **`E_scale_invariant_robust` (53 feats)** gave exact invariance across `0.5×–5×` gain scaling, worst-fold RF `0.549`, `0.014"` lift (`0.348 → 0.554`), and **`0.7727 ± 0.1351`** when paired with SVM + training-only `SelectKBest(20)`.
61. **Why did `RobustScaler` hurt SVM on `D/E/F`?** Sparse impulsive envelope-ratio features have tiny IQRs; dividing by IQR inflates rare spike outliers and distorts RBF kernel distances compared to `StandardScaler`.
62. **Why did Platt-calibrated RBF SVM fail as an OOD detector while RF abstention worked?** On Protocol A `3 HP` vs `@12:00` / `FE 6203` OOD, RF (`E`, `τ=0.9`) achieved `1.000` selective F1 (`83.6%` coverage) and only `0.2%` `@12:00` false acceptance, whereas calibrated SVM falsely accepted `97–100%` of OOD windows — classic overconfidence under distribution shift with small calibration folds (`3` Normal files).
63. **What happened on the untouched `CWRU 12k Fan-End SKF 6203-2RS` transfer?** RF improved steadily from `0.5413` (`A`) → `0.5982` (`B`) → `0.7046` (`C`) → `0.7141` (`E`) → `0.7445` (`F`), while SVM collapsed to `0.239–0.261` (`Normal=0.0`) on geometry-parameterized sets — showing residual housing-transmissibility shift even on the same rig.
64. **Are Wilson 95% confidence intervals exact?** No. Wilson score intervals are **approximate binomial confidence intervals** (normal score inversion), not exact Clopper–Pearson intervals, and assume independent trials.
65. **Why shouldn't you claim Protocol A/B Phase 6 improvements are untouched confirmation?** Because Protocol A and B were already inspected during Phases 1–5; they serve honestly as **development benchmarks**, whereas `CWRU 12k FE` was kept untouched during tuning (still same rig, different bearing model).
