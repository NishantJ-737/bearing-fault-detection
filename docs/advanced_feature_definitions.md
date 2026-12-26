# Advanced Feature Definitions & Inference Contracts (Phase 6)

This document defines every feature family added in Phase 6 (`envelope.py`, `physics_features.py`, `robust_features.py`, `phase6_features.py`) alongside the exact v1 22-feature baseline (`features.py`).

All features are strictly stateless per window (with bandpass selection performed strictly on **training** windows only when Spectral Kurtosis mode is active) and contain **zero** target labels, fault diameters, fault depths, or filename identifiers.

---

## 1. Feature Sets Compared in Controlled Ablations (A–F)

| ID | Config Name | Count | Requires Envelope Band | Requires Scalar RPM | Requires Bearing Geometry | Notes |
|---|---|---:|:---:|:---:|:---:|---|
| **A** | `A_baseline_22` | 22 | No | No | No | Identical to v1 verified baseline (`mean` excluded) |
| **B** | `B_baseline_plus_envelope` | 31 | Yes | No | No | Adds 9 Hilbert envelope features |
| **C** | `C_baseline_plus_physics_freq` | 41 | Yes | Yes | Yes | Adds 19 dimensionless characteristic fault-freq features |
| **D** | `D_baseline_plus_order_norm` | 33 | Yes | Yes | No | Adds 11 fixed-RPM shaft-order-normalized features (`order = f / f_r`) |
| **E** | `E_scale_invariant_robust` | 53 | Yes | Yes | Yes | Strictly dimensionless/gain-invariant subset across baseline, robust, envelope, physics, and order |
| **F** | `F_combined_physics_robust` | 69 | Yes | Yes | Yes | Deduplicated union of A + robust + B + C + D |

---

## 2. Hilbert Envelope Features (`src/bearing_fault_detection/envelope.py`)

Given a 1-D DC-removed vibration window `x[n]` at `f_s = 12,000 Hz`, filter with an order-4 zero-phase Butterworth bandpass (`sosfiltfilt`, effective 8th-order rolloff) over `[f_lo, f_hi]` Hz (strictly `< 5,000 Hz` LP cutoff), compute the analytic signal `x_a = hilbert(x_bp)`, extract `e[n] = |x_a[n]| - mean(|x_a[n]|)`, and compute its Hann-windowed single-sided FFT `(f_k, A_k, P_k)`.

| Feature Name | Unit | Mathematical Definition | Physical Meaning |
|---|---|---|---|
| `env_rms` | `g` | `sqrt(mean(e^2))` | Modulation energy inside resonance band |
| `env_kurtosis` | dimensionless | Excess (Fisher) kurtosis `E[(e-μ)^4]/σ^4 - 3` (`bias=True`) | Impulsiveness of demodulated impact train |
| `env_skewness` | dimensionless | `E[(e-μ)^3]/σ^3` (`bias=True`) | Asymmetry of sharp positive impact peaks |
| `env_crest_factor` | dimensionless | `max(|e|) / env_rms` | Gain-invariant envelope spikiness |
| `env_spectral_entropy` | `[0, 1]` | `-sum(p_k ln p_k) / ln K` (`p_k = P_k / sum P`) | `0` = single periodic defect tone; `1` = broadband noise |
| `env_dominant_freq_hz` | `Hz` | `argmax_k A_k` over `[max(1, lo/2), max(2.5*hi_low, BW/2)]` | Strongest modulation repetition frequency |
| `env_peak_to_median_snr` | ratio | `max(A_sub) / median(A_sub)` (clamped `≤ 1e6`) | Prominence of dominant defect modulation above floor |
| `env_low_band_energy` | `g^2` | `sum P_k` over `[10, 200] Hz` | Absolute energy across bearing defect range |
| `env_low_band_ratio` | `[0, 1]` | `sum_{[10,200]} P_k / sum_{AC} P_k` | Gain-invariant fraction of demodulated energy in defect range |
| `env_dominant_order` | `f / f_r` | `env_dominant_freq_hz / (RPM / 60)` *(Sets D, E, F)* | Dominant modulation frequency expressed as shaft order |

### Training-Only Spectral Kurtosis (SK) Band Selection
Following Antoni (2006), Eq. (17), STFT complex spectral kurtosis is pooled across **unit-normalized training windows only**:

$$\text{SK}(f) = \frac{E\!\left[|X(t, f)|^4\right]}{\left(E\!\left[|X(t, f)|^2\right]\right)^2} - 2$$

Candidate bands strictly below `max_freq_hz = 5,000 Hz` (`[500,1500]`, `[1500,2500]`, `[2500,3500]`, `[3500,4500]`, `[1500,4500]`, `[2000,4500]` Hz) are ranked by mean `SK(f)`. **Test windows are never passed to the band selector.**

---

## 3. Physics-Informed Characteristic Fault-Frequency Features (`src/bearing_fault_detection/physics_features.py`)

Characteristic frequencies computed from verified bearing geometry `(Z, d, D, θ)` and scalar shaft speed `f_r = RPM / 60`:

- `FTF = 0.5 · f_r · (1 - (d/D) cos θ)`
- `BPFO = Z · FTF`
- `BPFI = 0.5 · Z · f_r · (1 + (d/D) cos θ)`
- `2×BSF = (D/d) · f_r · (1 - ((d/D) cos θ)^2)`

Verified presets:
- `SKF_6205_2RS_DE`: `Z=9, d=0.3126 in, D=1.537 in, θ=0°` (CWRU Drive End).
- `SKF_6203_2RS_FE`: `Z=8, d=0.2656 in, D=1.122 in, θ=0°` (CWRU Fan End).
- **NTN `0.028"`/`0.040"`:** NOT registered because internal geometry is unpublished by CWRU.

Frequency matching tolerance half-width:

$$\Delta_{\text{tol}}(f_t) = \max\!\left(1.5 \cdot \Delta f,\; 0.03 \cdot f_t\right)$$

where `Δf = 12000 / 2048 = 5.859 Hz` (minimum half-width `8.79 Hz`), accounting for Hann-window main-lobe broadening, ~1–2% bearing slip, and approximate scalar RPM metadata.

All 19 `phys_*` features are **dimensionless** (gain-invariant):
- For each family `k ∈ {bpfo, bpfi, two_bsf, ftf}` on the **envelope spectrum**:
  - `phys_env_{k}_h1_ratio`: relative power within `1× f_k ± tol` divided by total AC envelope power.
  - `phys_env_{k}_h123_ratio`: summed relative power across `1×, 2×, 3× f_k` (capped at `1.0`).
  - `phys_env_{k}_h1_snr`: peak amplitude within `1× f_k ± tol` divided by background median in `[0.2 f_r, 15 f_r]`.
- `phys_env_bpfi_sideband_ratio`: summed relative power near `BPFI - f_r` and `BPFI + f_r` (load-zone modulation signature of inner-race defects).
- Log-ratio contrasts (`ε = 1e-4`):
  - `phys_env_log_bpfi_over_bpfo = ln((r_bpfi + ε) / (r_bpfo + ε))`
  - `phys_env_log_2bsf_over_bpfo = ln((r_2bsf + ε) / (r_bpfo + ε))`
  - `phys_env_log_2bsf_over_bpfi = ln((r_2bsf + ε) / (r_bpfi + ε))`
- Raw-spectrum `1×` relative power ratios: `phys_raw_bpfo_h1_ratio`, `phys_raw_bpfi_h1_ratio`, `phys_raw_two_bsf_h1_ratio`.

---

## 4. Fixed-RPM Shaft-Order-Normalized Features (`src/bearing_fault_detection/physics_features.py`)

> **Important Distinction:** Computing `order = f / f_r` from a single scalar `RPM` value per recording is **fixed-RPM frequency normalization**, **NOT** tachometer-based angular resampling order tracking. It corrects constant-load speed shifts (`1730–1797 RPM`) but cannot handle continuously varying speeds.

Computed on the envelope spectrum over `[0.2, 40.0]` shaft orders:
- `order_env_dominant_order`, `order_env_centroid_order`, `order_env_bandwidth_order`, `order_env_spectral_entropy`
- `order_env_band_ratio_0p2_2p0` (sub-synchronous / FTF / 1×–2×)
- `order_env_band_ratio_2p0_4p2` (covers `BPFO` 3.05–3.58× & FE `2×BSF` 3.99×)
- `order_env_band_ratio_4p2_5p1` (covers DE `2×BSF` 4.71× & FE `BPFI` 4.95×)
- `order_env_band_ratio_5p1_6p2` (covers DE `BPFI` 5.42×)
- `order_env_band_ratio_6p2_12p0` (2× defect harmonics)
- `order_env_band_ratio_12p0_40p0` (higher harmonics & sidebands)

---

## 5. Robust & Dimensionless Time Features (`src/bearing_fault_detection/robust_features.py`)

All normalized internally by `max(|x|)` to prevent overflow/underflow on extreme `float64` magnitudes (`1e200`, `1e-310`):

| Feature Name | Scale-Invariant? | Formula |
|---|:---:|---|
| `mad` | No (`g`) | `median(|x - median(x)|)` |
| `iqr` | No (`g`) | `Q75(x) - Q25(x)` |
| `mad_to_iqr_ratio` | Yes | `mad / iqr` (`≈ 0.500` for Gaussian; `0.0` if `iqr == 0`) |
| `robust_crest_factor` | Yes | `Q99(|x - median(x)|) / (1.4826 · mad)` |
| `impulse_factor` | Yes | `max(|x|) / mean(|x|)` (`π/2 ≈ 1.571` for pure sine) |
| `shape_factor` | Yes | `RMS / mean(|x|)` (`π/(2√2) ≈ 1.111` for pure sine) |
| `clearance_factor` | Yes | `max(|x|) / (mean(sqrt(|x|)))^2` |
| `zero_crossing_rate` | Yes | fraction of sign changes around mean between consecutive samples |

---

## 6. Inference Contract (`schema_version: 2`)

Backward compatibility: existing `schema_version: 1` (v1 22-feature) bundles load and predict identically without requiring RPM or bearing geometry.

For `schema_version: 2` physics-informed bundles (`artifacts/phase6/models/<feature_set>/*.joblib` + `.meta.json`):
- The exact `envelope_band_hz`, `envelope_filter_order`, `order_bands`, `slip_fraction`, `min_tol_bins`, `feature_set_name`, `requires_rpm`, and `requires_bearing_geometry` are stored inside `.meta.json` and enforced on inference.
- When `requires_rpm = true`: `predict_recording` uses explicit `--rpm` if supplied, else an embedded `.mat` `RPM` key (`rpm_source == "mat_file"`). Otherwise it **raises `ValueError`** and refuses to guess RPM.
- When `requires_bearing_geometry = true`: `predict_recording` requires explicit `--bearing-model` (`SKF_6205_2RS_DE` or `SKF_6203_2RS_FE`) or `--geometry-json`. Otherwise it **raises `ValueError`** and refuses to assume SKF 6205 geometry.
