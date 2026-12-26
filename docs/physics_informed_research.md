# Physics-Informed Vibration Analysis Research (Phase 6)

> **Purpose:** Literature review and verified physical-constant reference supporting Phase 6 improvements over the v1 22-feature baseline (`baselines/v1_baseline/`). All citations, DOIs, bearing geometries, and dataset quirks below were verified directly against primary publications or official Case Western Reserve University (CWRU) web pages during this project.

---

## 1. Core Peer-Reviewed References (Verified)

1. **Antoni, J. (2006).** *The spectral kurtosis: a useful tool for characterising non-stationary signals.* Mechanical Systems and Signal Processing, 20(2), 282–307. DOI: `10.1016/j.ymssp.2004.09.001`
   - Formalizes Spectral Kurtosis (SK) via the Short-Time Fourier Transform (STFT) as the frequency-dependent excess kurtosis of complex spectral envelopes. Stationary Gaussian noise yields SK ≈ 0, persistent sinusoids yield negative SK, and repetitive impulsive transients (bearing spall impacts exciting structural resonances) yield large positive SK peaks.
2. **Antoni, J. (2007).** *Fast computation of the kurtogram for the detection of transient faults.* Mechanical Systems and Signal Processing, 21(1), 108–124. DOI: `10.1016/j.ymssp.2005.12.002`
   - Introduces the dyadic/1/3-binary kurtogram filterbank to locate optimal `(center frequency f_c, bandwidth Δf)` demodulation bands maximizing kurtosis of the filtered analytic envelope.
3. **Randall, R. B., & Antoni, J. (2011).** *Rolling element bearing diagnostics—A tutorial.* Mechanical Systems and Signal Processing, 25(2), 485–520. DOI: `10.1016/j.ymssp.2010.07.017`
   - Standard diagnostic pipeline: pre-whiten or remove discrete shaft/gear tones when needed → select high-impulsiveness resonance band (e.g., via SK/kurtogram) → band-pass filter → compute analytic signal via Hilbert transform → extract envelope `|x_a(t)|` → remove DC component → examine squared/linear envelope spectrum for characteristic defect frequencies and shaft-speed sidebands.
4. **Smith, W. A., & Randall, R. B. (2015).** *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study.* Mechanical Systems and Signal Processing, 64–65, 100–131. DOI: `10.1016/j.ymssp.2015.04.021`
   - Categorizes CWRU recordings by diagnostic clarity using envelope analysis, showing that several records (especially ball faults and some outer-race/inner-race records) exhibit non-classical or obscured defect signatures, impulse modulation, or background interference.
5. **Hendriks, J., Dumond, P., & Knox, D. A. (2022).** *Towards better benchmarking using the CWRU bearing fault dataset.* Mechanical Systems and Signal Processing, 169, 108732. DOI: `10.1016/j.ymssp.2021.108732`
   - Demonstrates that splitting recordings from the same physical bearing across train/test causes models to memorize bearing-specific traits rather than generalizable fault signatures, recommending physically disjoint evaluation partitions.

---

## 2. Verified Bearing Geometry & Characteristic Fault Frequencies

For a rolling-element bearing with pitch diameter `D`, rolling-element diameter `d`, number of balls `Z`, contact angle `θ`, and shaft rotational frequency `f_r = RPM / 60` (assuming pure rolling without slip and stationary outer race):

$$\text{FTF} = \frac{f_r}{2}\left(1 - \frac{d}{D}\cos\theta\right)$$

$$\text{BPFO} = \frac{Z f_r}{2}\left(1 - \frac{d}{D}\cos\theta\right) = Z \cdot \text{FTF}$$

$$\text{BPFI} = \frac{Z f_r}{2}\left(1 + \frac{d}{D}\cos\theta\right)$$

$$\text{BSF} = \frac{D f_r}{2d}\left[1 - \left(\frac{d}{D}\cos\theta\right)^2\right]$$

Note: A localized ball defect strikes **both** the inner and outer races once per ball revolution, so the dominant envelope signature typically appears at **`2 × BSF`** (often modulated by `FTF` as the ball moves through the load zone).

### Official CWRU Bearing Constants (`engineering.case.edu/bearingdatacenter/bearing-information`)

| Bearing Position & Model | `Z` | `d` (in) | `D` (in) | `θ` | `BPFI / f_r` | `BPFO / f_r` | `FTF / f_r` | `2×BSF / f_r` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Drive End — SKF 6205-2RS JEM** | 9 | 0.3126 | 1.537 | 0° | `5.4152` | `3.5848` | `0.39828` | `4.7135` | Primary dataset (`0.007"`, `0.014"`, `0.021"`, depth `0.011"`) |
| **Fan End — SKF 6203-2RS JEM** | 8 | 0.2656 | 1.122 | 0° | `4.9469` | `3.0530` | `0.3817` | `3.9874` | Same test rig, **different bearing model** (`270–318.mat`) |
| **Drive End — NTN equivalent (`0.028"`, `0.040"`)** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | **UNKNOWN** | Internal geometry is **not published** on CWRU's official page; depth `0.050"`. **Do NOT invent constants or substitute SKF 6205 multipliers silently.** |

*(Formula check: substituting `Z=9, d=0.3126, D=1.537, θ=0°` yields `BPFI=5.4152`, `BPFO=3.5848`, `FTF=0.39828`, `2×BSF=4.7135`, matching CWRU's published table to 4–5 significant digits. Substituting `Z=8, d=0.2656, D=1.122, θ=0°` yields `BPFI=4.9469`, `BPFO=3.0530`, `FTF=0.38162`, `2×BSF=3.9874`.)*

---

## 3. Signal Processing Foundations

### 3.1 Hilbert Transform & Envelope Analysis (Amplitude Demodulation)
A localized spall produces short broadband impulses recurring at defect rate `f_d` (`BPFO`, `BPFI`, `2×BSF`) that excite a high-frequency structural resonance `f_res`. The raw FFT often buries `f_d` under low-frequency shaft/unbalance noise, while the fault energy resides in sidebands `f_res ± k f_d`.

Envelope analysis isolates the modulation:
1. **Band-pass filter** around a resonance band `[f_lo, f_hi]` (selected strictly from physical reasoning or **training-only** Spectral Kurtosis — never tuned on test data).
2. **Analytic signal** via the Hilbert transform: `x_a(t) = x_bp(t) + j · H{x_bp(t)}` (`scipy.signal.hilbert`).
3. **Envelope extraction & DC removal**: `e(t) = |x_a(t)| - mean(|x_a(t)|)`. Removing the DC component prevents bin 0 from dominating envelope spectral normalization and entropy.
4. **Envelope spectrum**: single-sided Hann-windowed FFT of `e(t)` (or squared envelope `|x_a(t)|^2 - mean(|x_a(t)|^2)`), exposing peaks at `f_d`, harmonics `2 f_d, 3 f_d`, and sidebands `BPFI ± f_r` (inner race passes through the load zone once per shaft revolution) or `2×BSF ± FTF` (ball orbits through load zone at cage rate).

### 3.2 Frequency Resolution, Slip, and Sideband Tolerance
At `f_s = 12,000 Hz` and `N = 2,048` samples:
- Frequency bin spacing: **`Δf = 12000 / 2048 = 5.859 Hz`** (`window duration T = 0.1707 s`, ~5.0 shaft revolutions at 1,750 RPM).
- **Critical physical limitation:** Notice that `FTF ≈ 11.6–11.9 Hz` (`≈ 2 Δf`) and `f_r ≈ 28.8–30.0 Hz` (`≈ 5 Δf`). Hann windowing widens the main lobe to ~`1.44–2.0 Δf` (`~8.4–11.7 Hz`). Consequently:
  - `1× BPFO` (`103.5–107.4 Hz`), `2× BSF` (`135.9–141.2 Hz`), and `BPFI` (`156.1–162.2 Hz`) are separated by `~20–55 Hz` (`~3.5–9.4 Δf`) — distinguishable, though sidebands `BPFI ± f_r` (`±29 Hz`) are much cleaner than `2×BSF ± FTF` (`±11.7 Hz`).
  - Mechanical slip (typically 1–2% in rolling bearings) plus approximate RPM metadata shifts true defect frequencies by `±1–3 Hz`. Therefore, matching tolerance around target frequency `f_t` should use:
    `tol(f_t) = max(df_min_bins * Δf, slip_fraction * f_t)` (e.g., `max(1.5 * Δf, 0.03 * f_t)` ≈ `8.8 Hz` at `100–290 Hz`, scaling cleanly with higher harmonics and speed).

### 3.3 Fixed-RPM Frequency Normalization vs. True Tachometer Order Tracking
- **Fixed-RPM normalization (implemented in Phase 6):** Divides each frequency bin by the scalar shaft speed recorded for that `.mat` file (or passed explicitly at inference): `order = f / f_r`. This compensates for constant motor-load speed differences (`1797` vs `1730 RPM`, ~3.9% shift) without re-interpolating time samples.
- **True tachometer-based order tracking (NOT implemented here):** Uses instantaneous encoder/keyphasor pulse timestamps to angularly resample `x(t) → x(θ)` at equal shaft-angle increments, handling continuous speed ramp-ups/ramp-downs. CWRU `.mat` files provide only a scalar `RPM` value (and some files like `98.mat`, `99.mat`, `3001–3008.mat` omit `RPM` completely), so true tachometer order tracking is **physically impossible** from these recordings. We never claim to implement it.

### 3.4 Robust & Scale-Invariant Amplitude Features
Non-monotonic SKF amplitudes (`OR014@6` RMS `0.096 g` ≈ `Normal` `0.06 g`, whereas `OR007/021` reach `0.57–0.60 g`) and NTN depth scaling (`0.050"` vs `0.011"`) break raw-energy classifiers. Dimensionless/robust ratios characterize **shape & impulsiveness** independently of overall gain:
- **MAD** (median absolute deviation): `median(|x - median(x)|)` — robust spread (50% breakdown point).
- **IQR** (interquartile range): `Q3 - Q1` — robust spread ignoring extreme outlier spikes.
- **Robust crest factor**: `Q99(|x|) / (1.4826 * MAD)` — peakiness less sensitive to single-sample glitches.
- **Impulse factor**: `max(|x|) / mean(|x|)` — dimensionless impact sharpness (pure sine = `π / 2 ≈ 1.571`).
- **Shape factor**: `RMS / mean(|x|)` — waveform shape independent of gain (pure sine = `π / (2√2) ≈ 1.111`).
- **Clearance (margin) factor**: `max(|x|) / (mean(sqrt(|x|)))^2` — high sensitivity to early pitting impulses.
- **Relative envelope harmonic energies**: ratio of energy near `1×–3×` characteristic frequencies to total envelope AC energy (`∈ [0, 1]`), invariant to linear sensor gain scaling!

---

## 4. Known Confounders & Dataset Limitations Relevant to Phase 6

1. **Resampling filter asymmetry (`97–100.mat` at 48 kHz vs faults at 12 kHz):** Mitigated (not guaranteed eliminated) by matched 8th-order zero-phase `5,000 Hz` Butterworth low-pass (`sosfiltfilt`). Even below `5,000 Hz`, acquisition-system electronics, analog anti-alias phase/amplitude ripple, and transducer mounting between baseline runs and fault runs may remain.
2. **Only 4 independent `Normal` recordings:** `Normal_0..3` are 4 `.mat` files on one rig; each held-out fold has `N = 1` Normal recording.
3. **Cross-load bearing dependence:** Recordings `IR007_0..3` are 4 loads of the **same physical defective bearing**, not 4 independent defective bearings.
4. **Protocol B fold dependence:** The 12 folds (`3 fault sizes × 4 rotated Normal loads`) share overlapping training subsets and test fault recordings; their mean ± SD summarizes sensitivity across those 12 configurations, not 12 independent IID experiments.
5. **External dataset reachability in this environment:**
   - NASA IMS (`https://data.nasa.gov/docs/legacy/IMS.zip`): returned **HTTP 403 Forbidden** on probe.
   - Paderborn University KAt (`https://mb.uni-paderborn.de/kat/BearingDataCenter/`): failed TLS verification (`CERTIFICATE_VERIFY_FAILED`, self-signed certificate chain).
   - Zenodo PU record (`https://zenodo.org/api/records/1481188`): returned **HTTP 403 Forbidden**.
   - **CWRU 12k Fan-End (`SKF 6203-2RS JEM`)**: returned **HTTP 200 OK** (`270–297, 313, 315.mat`). This provides a genuinely distinct **bearing model** (different `Z, d, D` and characteristic fault frequencies) kept strictly untouched during tuning/selection — though it originates from the **same CWRU test rig** and therefore is **not** a fully independent industrial rig validation.
6. **Already-observed development benchmarks:** Protocol A (`3 HP`) and Protocol B (12-fold LOFSO) were already inspected during Phases 1–5. Any Phase 6 improvement on Protocols A/B must be reported honestly as **development-benchmark comparison**, not untouched confirmatory generalization.
7. **Wilson 95% confidence interval terminology:** Wilson score intervals are **approximate binomial confidence intervals** (normal-approximation score inversion), NOT exact (e.g., Clopper–Pearson) intervals. Moreover, applying them to correlated windows or non-IID recordings violates the independence assumption; they are reported strictly as descriptive recording-level uncertainty bounds.
