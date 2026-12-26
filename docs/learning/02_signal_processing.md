# 02 — Signal Processing (From Intuition to Exact Project Formulas)

This guide explains **every** signal-processing step our pipeline runs, with tiny worked examples first and exact formulas second. Code locations live in `preprocessing.py`, `features.py`, `envelope.py`, `physics_features.py`, and `robust_features.py`.

---

## 1. Windowing & Overlap (Slicing One Long Recording)

A single CWRU `.mat` file holds ~`121,000` samples (`~10 s`), and we only have **`40`** primary `.mat` files! That is too few rows to train a classifier directly on whole files.

So `segment_recording()` (`preprocessing.py:118`) slices each signal into short, fixed-length chunks called **windows**:
- **`window_length = 2048` samples** (`2^11`, fast for FFT!). At `12,000 Hz`: `2048 / 12000 = 0.1707 seconds` (covers **~5 full shaft revolutions** at 1,750 RPM).
- **`overlap = 0.5` (50%)** → `hop = 1024` samples. Window 0 is `[0:2048]`, Window 1 is `[1024:3072]`, Window 2 is `[2048:4096]`, etc.

```text
Samples: 0       1024      2048      3072      4096
         [---- Window 0 ----]
                   [---- Window 1 ----]
                             [---- Window 2 ----]
```

**Why overlap 50%?** Because FFT applies a **Hann taper** that gently shrinks the left & right edges of each window toward zero. Overlapping by 50% ensures an impact falling near the faded edge of Window 0 sits right in the strong center of Window 1!

**CRITICAL WARNING:** `Normal_0` (`243,938` samples at `48 kHz` → `60,985` samples at `12 kHz`) gives `58` windows. Those 58 windows are **NOT 58 independent bearings** — they MUST all stay in the same train OR test split!

---

## 2. DC Offset Removal, Resampling & Matched `5,000 Hz` Low-Pass

### A. Per-Window DC Removal (`preprocessing.py:194`)
Piezoelectric sensors often add a tiny constant drift (like `+0.02 g` on `0 HP` CWRU files vs `+0.003 g` on `1–3 HP`!). Subtracting the window's own mean (`chunk = chunk - np.mean(chunk)`) centers the wave at `0` without peeking at any other window or test file.
- *Tiny example:* `[10.1, 9.9, 10.1, 9.9]` → mean is `10.0` → DC-removed = `[0.1, -0.1, 0.1, -0.1]`.

### B. Anti-Aliased Resampling (`48 kHz → 12 kHz`, `preprocessing.py:58`)
Normal baseline files (`97–100.mat`) were recorded at `48 kHz`, while fault files were recorded at `12 kHz`. Without resampling, a classifier would cheat by spotting energy above `6 kHz`! We use `scipy.signal.resample_poly(arr, up=1, down=4)`.

### C. Matched `5,000 Hz` Zero-Phase Butterworth Low-Pass (`preprocessing.py:99`)
Even *after* resampling Normal to `12 kHz`, our scientific audit discovered a **hidden `30×` confound**!
- Native `12 kHz` CWRU fault files were recorded through a hardware DAT recorder whose anti-alias filter already started rolling off near `~5.35 kHz`.
- Our `resample_poly` kept energy cleanly up to `~5.8 kHz`.
- Result: resampled `Normal` carried **`~30×` more power** in `[5.5–6.0 kHz]` than native fault files!

**Fix:** Apply an **8th-order zero-phase Butterworth low-pass (`sosfiltfilt`) at `5,000 Hz`** identically to **every** recording (both Normal and Faults) so both share the exact same `0–5,000 Hz` bandwidth! (*"Zero-phase"* means `sosfiltfilt` filters forward and then backward, so spikes don't shift in time!)

---

## 3. Core Time-Domain Features (`features.py` & `robust_features.py`)

### A. RMS (Root Mean Square) — "Overall Loudness/Energy"
Formula (`features.py:119`):

$$\text{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_i^2}$$

- *Tiny example:* `x = [3, -3, 3, -3]`
  1. Square each: `[9, 9, 9, 9]`
  2. Average: `9`
  3. Square root: **`RMS = 3.0 g`** (Notice plain average = `0` — useless! Squaring fixes positive/negative cancellation.)
- For a pure sine wave `A sin(2πft)`, **`RMS = A / √2 ≈ 0.707 × A`**.

### B. Kurtosis — "Spikiness / Impact Sharpness"
Formula (Fisher **excess** kurtosis, `fisher=True, bias=True`, `features.py:131`):

$$\kappa = \frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^4}{\sigma^4} - 3$$

Because we raise deviations to the **4th power**, rare huge spikes explode!
- Sine wave: **`-1.5`** (flat, rounded)
- Pure Gaussian random noise: **`0.0`** (Pearson kurtosis = `3.0`)
- Sharp bearing impacts: **large positive** (e.g., `IR014` averages **`17.61`**!)

### C. Other Active Baseline Time Features (9 total; `mean` excluded!)
- `std` (`σ`), `var` (`σ²`), `peak` (`max|x|`), `peak_to_peak` (`max(x) - min(x)`), `skewness` (asymmetry of positive vs negative tails), `signal_energy` (`Σ xᵢ²`).
- **`crest_factor = peak / RMS`** (gain-invariant! Multiply `x` by 100 and `crest_factor` stays **identical**. Pure sine = `√2 ≈ 1.414`.)
- *Why is `mean` excluded by default?* After DC removal, `mean` is just floating-point rounding dust (`~1e-17`) — `StandardScaler` would blow that random noise up to variance `1.0`!

### D. Phase 6 Robust & Dimensionless Features (`robust_features.py:25`)
Raw `RMS` and `std` break if a sensor gain changes or a bearing pit produces quieter impacts (`OR014@6`!). Dimensionless ratios measure **shape**, NOT loudness:
- `mad = median(|x - median(x)|)` and `iqr = Q75 - Q25` (robust spread ignoring freak outliers)
- `mad_to_iqr_ratio = mad / iqr` (`≈ 0.5` for Gaussian)
- `robust_crest_factor = Q99(|x - median(x)|) / (1.4826 × mad)`
- `impulse_factor = max|x| / mean|x|` (pure sine = `π/2 ≈ 1.571`)
- `shape_factor = RMS / mean|x|` (pure sine = `π/(2√2) ≈ 1.111`)
- `clearance_factor = max|x| / (mean(√|x|))²` (very sensitive to early spall spikes)
- `zero_crossing_rate`: fraction of adjacent samples flipping sign around the mean.

---

## 4. FFT & Frequency-Domain Features (`features.py:149`)

### Intuition
The **Fast Fourier Transform (FFT)** tests how strongly every frequency bin `f_k = k × f_s / N` matches the signal.
- At `f_s = 12,000 Hz`, `N = 2048`: bin spacing **`Δf = 12000 / 2048 = 5.859 Hz`**.
- There are `N/2 + 1 = 1025` bins from `0 Hz` (DC, excluded from dynamic features) up to `6,000 Hz` (Nyquist).

### Why Apply a Hann Window Before FFT? (`features.py:103`)
If a sine wave doesn't finish an exact whole number of cycles inside the `2048`-sample cut, its sharp cut edges smear energy into neighboring bins (**spectral leakage** — *not* the same as ML data leakage!). Multiplying by a smooth bell-shaped **Hann window** tapers both ends to zero and slashes fake sidelobes.

### Key FFT Features (13 total)
- `fft_dominant_freq_hz`, `fft_dominant_amp`: tallest AC peak.
- `fft_spectral_centroid_hz`: power-weighted "center of mass" of the spectrum (`Σ f_k P_k / Σ P_k`).
- `fft_spectral_bandwidth_hz`: spread around the centroid.
- `fft_spectral_entropy ∈ [0, 1]`: `0` = single pure tone; `1` = flat white noise (`-Σ p_k ln p_k / ln K`).
- `fft_band_energy_*` (4 bands: `[0,500]`, `[500,1500]`, `[1500,3000]`, `[3000,5000] Hz`): raw power (amplitude-sensitive).
- `fft_band_ratio_*` (4 bands, sum to `1.0`): fraction of total power (gain-invariant!).

---

## 5. Hilbert Transform & Envelope Analysis (`envelope.py`)

### The Problem With Raw FFT
When a ball slams a pit `107` times per second (`BPFO = 107 Hz`), the impact does **not** look like a smooth `107 Hz` sine wave. It looks like a tiny sharp ringdown vibrating at the steel housing's **natural resonance** (`~3,500–4,500 Hz`), pulsing `107` times per second!
So in a raw FFT, the fault energy hides around `3,500–4,500 Hz`, while `107 Hz` gets drowned in motor shaft noise.

*Analogy:* **AM radio!** Your favorite song (`107 Hz` voice) rides on top of a high-frequency radio carrier (`4,000 Hz`). Your car radio strips off the carrier to recover the song — that is **amplitude demodulation (envelope analysis)**!

```text
Carrier × Impact pulse (bandpassed 3.5–4.5 kHz):
  /\/\/\____/\/\/\____/\/\/\____/\/\/\
           |
  Hilbert transform -> |x_a(t)| -> remove DC
           v
Envelope (slow repeating bumps at BPFO = 107 Hz!):
   ----      ----      ----      ----
           |
          FFT
           v
Envelope Spectrum: giant clean spike RIGHT at 107.3 Hz (+ 214.6 Hz, 321.9 Hz)!
```

### Exact Steps in `envelope.py`
1. **Band-pass filter** (`bandpass_filter_signal`, `L108`) around resonance `[f_lo, f_hi]` using cached order-4 zero-phase Butterworth SOS filter.
2. **Analytic signal** (`scipy.signal.hilbert`): `x_a(t) = x_bp(t) + j · H{x_bp(t)}`.
3. **Envelope & DC removal**: `e(t) = |x_a(t)| - mean(|x_a(t)|)`.
4. **Hann FFT of `e(t)`** → 9 envelope features (`env_rms`, `env_kurtosis`, `env_skewness`, `env_crest_factor`, `env_spectral_entropy`, `env_dominant_freq_hz`, `env_peak_to_median_snr`, `env_low_band_energy`, `env_low_band_ratio`).

### Training-Only Spectral Kurtosis (SK) Band Selection (`envelope.py:202, 309`)
How do you pick `[f_lo, f_hi]` without cheating on test results? **Spectral Kurtosis (Antoni 2006)**: take the Short-Time Fourier Transform `X(t, f)` of **training windows only**, and measure how impulsive each frequency band is:

$$\text{SK}(f) = \frac{E[|X(t, f)|^4]}{(E[|X(t, f)|^2])^2} - 2$$

- Stationary Gaussian noise → `SK ≈ 0`
- Impulsive bearing fault resonance → `SK > 0`
- **Archived Phase 6 run (`pooling="pooled"`):** picked **`[3500, 4500] Hz`** on **all 16 splits** (`SK = 6.265` on Protocol A vs `2.861` for `[2500, 3500]`).
- **Final Audit Discovery (FIN-02):** Pooling moments across heterogeneous classes inflated SK even on stationary Gaussian noise (`max = 3.57`)! We switched the default to **`pooling="per_window_mean"`** (`max = 0.42` on stationary mixtures; `max = 0.01` for `"per_window_median"`).

---

## 6. Bearing Characteristic Fault Frequencies (`physics_features.py`)

Using verified geometry `(Z balls, ball diameter d, pitch diameter D, contact angle θ)` and shaft speed `f_r = RPM / 60`:

| Frequency | Formula (`θ = 0°`) | CWRU DE `SKF 6205-2RS` (`Z=9`) | CWRU FE `SKF 6203-2RS` (`Z=8`) |
|---|---|---|---|
| **FTF** (Cage) | `0.5 · f_r · (1 - d/D)` | `0.39828 × f_r` | `0.3817 × f_r` |
| **BPFO** (Outer Race) | `Z · FTF` | `3.5848 × f_r` | `3.0530 × f_r` |
| **BPFI** (Inner Race) | `0.5 · Z · f_r · (1 + d/D)` | `5.4152 × f_r` | `4.9469 × f_r` |
| **2×BSF** (Ball hitting both races) | `(D/d) · f_r · (1 - (d/D)²)` | `4.7135 × f_r` | `3.9874 × f_r` |

### Worked Example (`108.mat`: `IR007_3`, embedded `RPM = 1721`)
- `f_r = 1721 / 60 = 28.68 Hz`
- `BPFO = 3.5848 × 28.68 = 102.8 Hz`
- `2×BSF = 4.7135 × 28.68 = 135.2 Hz`
- `BPFI = 5.4152 × 28.68 = 155.3 Hz` *(with load-zone sidebands at `155.3 ± 28.7 = 126.6 Hz, 184.0 Hz`!)*
- Tolerance half-width (`frequency_tolerance_hz`, `L152`): `max(1.5 × Δf, 0.03 × f_t) = max(8.79 Hz, 4.66 Hz) = 8.79 Hz` — wide enough to survive ~1–2% ball slip and Hann main-lobe broadening!

*(NTN `0.028"` note: CWRU does NOT publish NTN internal `Z, d, D`, so we deliberately refuse to invent NTN constants!)*

### Fixed-RPM Order Normalization vs. True Tachometer Order Tracking
When motor load rises (`0 → 3 HP`), shaft speed drops (`1797 → 1730 RPM`, ~3.9%). Dividing frequency bins by scalar `f_r` (`order = f / f_r`) aligns `BPFO` to `~3.58×` regardless of constant load!
- **Be exact in interviews:** That is **fixed-RPM frequency normalization**, **NOT** true tachometer-based order tracking (which needs instantaneous encoder pulse timestamps to handle ramping/accelerating speeds — impossible from CWRU's scalar `RPM`).

*(Next: [03_machine_learning.md](03_machine_learning.md))*
