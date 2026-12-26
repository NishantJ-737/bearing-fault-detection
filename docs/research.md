# Domain & Technical Research — Bearing Fault Detection on CWRU

## 1. What a Rolling-Element Bearing Is
A rolling-element bearing supports a rotating shaft while minimizing friction between the stationary housing and the rotating shaft. A deep-groove ball bearing (the type used in the CWRU test rig) consists of:
- **Inner race (ring):** typically press-fit onto the rotating shaft.
- **Outer race (ring):** typically seated in the stationary motor housing.
- **Rolling elements (balls):** roll between the inner and outer raceways to transfer radial/axial loads.
- **Cage (retainer):** keeps rolling elements evenly spaced.

## 2. How and Why Bearing Faults Develop
Common root causes include fatigue spalling under cyclic contact stress, inadequate or contaminated lubrication, misalignment, improper mounting, overloading, corrosion, and electrical fluting. A tiny subsurface fatigue crack propagates to the surface, creating a localized pit or spall.

The four conditions modeled in this project are:
1. **Normal (Healthy):** smooth rolling contact producing low-amplitude, approximately stationary vibration dominated by shaft rotation and background motor noise.
2. **Inner Race Fault (IR):** defect rotates *with* the shaft, repeatedly entering and leaving the load zone; produces sharp periodic impulses amplitude-modulated by the shaft rotational frequency (`f_r`).
3. **Outer Race Fault (OR):** defect stays *stationary* relative to the housing, so its vibration response strongly depends on whether it sits inside or outside the bearing load zone (`@6:00`, `@3:00`, `@12:00`).
4. **Ball / Rolling Element Fault (B):** defect spins on the rolling element and alternately contacts the inner and outer raceways (and sometimes the cage), often generating weaker or modulated signals that are notoriously harder to diagnose cleanly on CWRU.

## 3. Accelerometers and Vibration Signatures
Piezoelectric accelerometers (magnetically mounted at the 12 o'clock housing position in CWRU) measure acceleration (typically in *g*). Every time a ball strikes a localized defect, a brief mechanical impulse excites high-frequency structural resonances of the bearing/housing. Repeating impacts yield a train of damped impulses whose repetition rate matches the kinematic bearing defect frequencies:
- **FTF (Fundamental Train / Cage Frequency):** `0.5 * f_r * (1 - (d/D) cos θ)`
- **BPFO (Ball Pass Frequency, Outer Race):** `0.5 * N * f_r * (1 - (d/D) cos θ)`
- **BPFI (Ball Pass Frequency, Inner Race):** `0.5 * N * f_r * (1 + (d/D) cos θ)`
- **BSF (Ball Spin Frequency):** `(D / (2d)) * f_r * (1 - ((d/D) cos θ)^2)` (ball impacts often appear at `2 * BSF`)

For the CWRU drive-end **SKF 6205-2RS JEM** bearing (`ID = 0.9843 in`, `OD = 2.0472 in`, `Thickness = 0.5906 in`, `Ball Diameter = 0.3126 in`, `Pitch Diameter = 1.537 in`), the official CWRU Bearing Information table lists defect frequency multipliers (multiples of running speed `f_r = RPM / 60`):
- **Inner Ring (`BPFI`):** `5.4152 × f_r`
- **Outer Ring (`BPFO`):** `3.5848 × f_r`
- **Cage Train (`FTF`):** `0.39828 × f_r`
- **Rolling Element (`2 × BSF`):** `4.7135 × f_r`

Fault specifications verified directly from `engineering.case.edu/bearingdatacenter/fault-specifications`:
- SKF Drive-End faults: `0.007"`, `0.014"`, `0.021"` diameters all have depth **`0.011"`** (IR, OR, Ball).
- NTN equivalent Drive-End faults: `0.028"` (IR, Ball) and `0.040"` (OR) have depth **`0.050"`**.

### Verified Real-Data Quirks Observed After Download
1. **`99.mat` contains stale workspace variables:** Inspecting the official `99.mat` file revealed `['ans', 'X098_DE_time', 'X098_FE_time', 'X099_DE_time', 'X099_FE_time']`. The loader prefers `X{int(stem):03d}_{sensor}_time` (`X099_DE_time`) when unambiguous by filename.
2. **Non-matching variable prefixes on NTN files:** `3001.mat` stores `X056_DE_time` and `3008.mat` stores `X051_DE_time` (no `RPM` key inside `3001–3008.mat` or `98.mat`), handled via dynamic suffix matching and logged catalog RPM fallback.
3. **48 kHz confirmation on Normal baseline (`97.mat`–`100.mat`):** Comparing `97.mat` (length `243,938`) against known 48 kHz `109.mat` (also length `243,938`) showed identical high-frequency structural peaks near `4141–4144 Hz`, `4261–4264 Hz`, and `8402–8409 Hz` plus matching `-10 dB` anti-alias rolloff at `~21.4–21.6 kHz` (`0.89–0.90 × Nyquist`). Therefore `97.mat`–`100.mat` are anti-alias downsampled 4:1 (`scipy.signal.resample_poly(x, 1, 4)`) to `12,000 Hz` before windowing so the model cannot cheat on sampling-rate bandwidth differences.

## 4. Official CWRU Bearing Data Center Structure
Source: Case Western Reserve University Bearing Data Center (`https://engineering.case.edu/bearingdatacenter`).

### Test Rig (from official Apparatus & Procedures page)
- 2 hp motor (left), torque transducer/encoder (center), dynamometer (right), control electronics.
- Single-point faults seeded via electro-discharge machining (EDM) at diameters of `0.007"`, `0.014"`, `0.021"`, `0.028"`, and `0.040"` (7, 14, 21, 28, 40 mils).
- **Hardware change:** SKF bearings were used for `0.007"`, `0.014"`, and `0.021"` faults; **NTN equivalent bearings** were used for `0.028"` and `0.040"` faults.
- Motor loads tested: **0, 1, 2, 3 HP** at approximate speeds **1797, 1772, 1750, 1730 RPM** (`f_r ≈ 29.95, 29.53, 29.17, 28.83 Hz`).
- Accelerometers placed at Drive End (`DE`), Fan End (`FE`), and in some tests Base Plate (`BA`).
- **Sampling rates:** Official documentation states digital data was collected at **12,000 samples/s** and also **48,000 samples/s** for drive-end bearing faults. Normal baseline files (`97.mat`–`100.mat`) are widely documented in benchmark literature (and verified against actual sample counts upon download in Phase 3) to be **48,000 samples/s**.
- **Official `.mat` variable naming:** Each file uses prefixes like `X<id>_DE_time`, `X<id>_FE_time`, `X<id>_BA_time`, and `X<id>RPM` (some files lack `RPM` or `BA_time`, so the loader inspects keys dynamically and falls back safely to documented table RPMs with an explicit provenance flag).

### Official Documentation Discrepancy Noted
Comparing the official CWRU webpages retrieved during this project:
- The `12k-drive-end-bearing-fault-data` table headers list outer race fault positions as: **Centered `@6:00`**, **Orthogonal `@3:00`**, **Opposite `@12:00`**.
- One paragraph on the `apparatus-and-procedures` page states: *"`3 o'clock` (directly in the load zone), at `6 o'clock` (orthogonal to the load zone), and at `12 o'clock`"*.
We preserve the official file IDs and table position labels (`@6`, `@3`, `@12`) verbatim in our manifest and note this documentation discrepancy openly rather than silently assuming one wording.

### Key Subset Coverage (`12k Drive End` + `Normal Baseline`)
- **Normal Baseline:** `97.mat`–`100.mat` (loads 0–3 HP; no fault diameter).
- **SKF `0.007"`:** IR (`105–108`), Ball (`118–121`), OR@6 (`130–133`), OR@3 (`144–147`), OR@12 (`156, 158–160`).
- **SKF `0.014"`:** IR (`169–172`), Ball (`185–188`), OR@6 (`197–200`). (`@3:00` and `@12:00` unavailable.)
- **SKF `0.021"`:** IR (`209–212`), Ball (`222–225`), OR@6 (`234–237`), OR@3 (`246–249`), OR@12 (`258–261`).
- **NTN `0.028"`:** IR (`3001–3004`), Ball (`3005–3008`). (No Outer Race available; different bearing manufacturer — excluded from primary SKF LOFSO experiments, logged explicitly, and optionally evaluated as a separate cross-hardware check.)

## 5. Signal Processing & Feature Definitions
### Window Segmentation
Continuous vibration recordings are segmented into fixed-length windows (`2048` samples ≈ `0.171 s` at 12 kHz, spanning ~4.9–5.1 shaft revolutions across 1730–1797 RPM) with 50% overlap (`hop = 1024`) **only after** recordings are strictly partitioned into train/validation/test splits (for Protocols A and B). Window length `2048` is a power of two (efficient for FFT) giving frequency resolution `Δf = 12000 / 2048 = 5.86 Hz`, sufficient to distinguish coarse spectral distribution changes while retaining enough windows per recording for modeling.

### Time-Domain Features
Let `x` be a 1-D signal window of length `N` (after optional DC-offset removal `x_c = x - mean(x)` for dynamic metrics where noted; mean is computed on the raw window before centering):
- `mean`: arithmetic mean of raw window.
- `std`: population standard deviation (`ddof=0`).
- `var`: variance (`std^2`).
- `rms`: Root Mean Square, `sqrt(mean(x^2))` — measures overall vibration energy/severity.
- `peak`: `max(|x|)`.
- `peak_to_peak`: `max(x) - min(x)`.
- `skewness`: third standardized central moment (Fisher-Pearson, biased=True), returning `0.0` for constant/zero-variance windows.
- `kurtosis`: **excess kurtosis** (Fisher definition, `fisher=True`, `bias=True` in `scipy.stats.kurtosis`), where a Gaussian signal has kurtosis `0.0` (so Pearson kurtosis = excess kurtosis + 3). High kurtosis signals sharp, impulsive impacts typical of localized bearing spalls. Returns `0.0` for constant/zero-variance windows.
- `crest_factor`: `peak / rms` (scale-invariant impulsiveness metric; returns `0.0` if `rms == 0`).
- `signal_energy`: `sum(x^2)`.

### Frequency-Domain (FFT) Features
Computed on the DC-removed window multiplied by a **Hann window** `w` to reduce spectral leakage (not to be confused with ML data leakage!). Using `np.fft.rfft(x_c * w)` with coherent-gain amplitude scaling `A(f) = 2 |X(f)| / sum(w)` (with DC and Nyquist un-doubled) and power spectrum `P(f) = A(f)^2`:
- `fft_dominant_freq_hz`: frequency bin `f > 0` with largest amplitude (0.0 if energy is zero).
- `fft_dominant_amp`: peak non-DC amplitude.
- `fft_spectral_centroid_hz`: power-weighted mean frequency `sum(f * P) / sum(P)`.
- `fft_spectral_bandwidth_hz`: power-weighted standard deviation around centroid.
- `fft_spectral_entropy`: normalized Shannon entropy `-sum(p * log(p)) / log(K)` of normalized power `p = P / sum(P)` (range `[0, 1]`; `0.0` for pure tone or zero signal).
- `fft_band_energy_<low>_<high>_hz` (absolute power in band) and `fft_band_ratio_<low>_<high>_hz` (fraction of total power in band, scale-invariant!). Bands at 12 kHz (`Nyquist = 6000 Hz`): `[0, 500]`, `[500, 1500]`, `[1500, 3000]`, `[3000, 6000]` Hz.

*(Note: Why include band ratios and crest factor? Because absolute RMS/energy scales with fault size and load, whereas normalized spectral ratios and crest factor are less sensitive to pure amplitude scaling—crucial for unseen fault-size generalization.)*

## 6. Model Choice: Baseline, Random Forest, and SVM
- **Baseline (`DummyClassifier`, `strategy="most_frequent"` / `"stratified"`):** establishes chance floor under class imbalance.
- **Random Forest (`RandomForestClassifier`):** ensemble of decision trees trained on bootstrapped subsets with random feature subsampling. Handles nonlinear feature interactions, requires no feature scaling, provides interpretable Gini feature importances, and performs well on small-to-medium tabular feature sets. Limitation: cannot extrapolate beyond leaf thresholds seen in training (relevant when `0.021"` has larger RMS than `0.007"`/`0.014"`).
- **Support Vector Machine (`SVC` with RBF kernel inside `StandardScaler` `Pipeline`):** constructs maximum-margin separating hyperplanes in a kernel-induced feature space. Effective on modest sample counts with smooth continuous spectral/statistical features. Requires **strict training-only feature scaling** (`StandardScaler`) because RBF kernel distance `exp(-γ ||u - v||^2)` would otherwise be dominated by high-magnitude features (like `signal_energy` or `centroid_hz` in thousands of Hz vs `kurtosis` near 0–10).

## 7. Data Leakage & Literature Context
Two landmark *Mechanical Systems and Signal Processing* studies guide this methodology:
1. **Smith & Randall (2015)** — *"Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study"*: demonstrated via classical envelope/spectral kurtosis diagnostics that not all CWRU records exhibit textbook fault signatures (notably several ball fault files and certain outer race/resonance cases), warning against naive reliance on near-100% ML accuracy.
2. **Hendriks, Dumond & Knox (2022)** — *"Towards better benchmarking using the CWRU bearing fault dataset"*: demonstrated that randomly splitting windows from the same recording causes severe **data leakage** (models memorize recording-specific background noise/resonances) and that testing on unseen bearings/fault conditions reveals far lower, more realistic generalization.

Key leakage vectors prevented in this project:
1. Overlapping/adjacent windows split across train and test (fixed by recording-level splitting before feature extraction/partitioning).
2. Normal baseline recordings leaking across train/test in unseen fault-size evaluation (fixed by partitioning Normal files by motor load/recording ID).
3. Preprocessing leakage (fixed by fitting `StandardScaler` strictly inside `scikit-learn` `Pipeline` on training folds).
4. Hyperparameter-selection leakage (fixed by `GroupKFold` grouped by recording ID / fault size strictly inside training data).
5. Target-proxy metadata features (filename, recording ID, fault diameter, load, RPM excluded from model `X`).
6. Sampling-rate shortcut leakage (fixed by unifying Normal and fault signals to 12 kHz via anti-aliased polyphase resampling).

## 8. Key References
- Case Western Reserve University Bearing Data Center: `https://engineering.case.edu/bearingdatacenter`
- Smith, W. A., & Randall, R. B. (2015). *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study*. Mechanical Systems and Signal Processing, 64–65, 100–131.
- Hendriks, J., Dumond, P., & Knox, D. A. (2022). *Towards better benchmarking using the CWRU bearing fault dataset*. Mechanical Systems and Signal Processing, 169, 108732.
- SciPy Signal Processing & Stats documentation (`scipy.io.loadmat`, `scipy.signal.resample_poly`, `scipy.stats.kurtosis`).
- scikit-learn documentation (`Pipeline`, `GroupKFold`, `RandomForestClassifier`, `SVC`, `StandardScaler`).
