# 07 — 11 Practical Hands-On Exercises (With Separate Solutions)

**Rule:** Attempt **every** exercise yourself in **Part A** before scrolling down to **Part B (Solutions)**. Use `.venv\Scripts\python.exe` from `bearing-fault-detection/` where code runs are needed.

---

## Part A — Tasks (Try Without Peeking!)

### Exercise 1 — Manual RMS & Crest Factor Calculation
Given one tiny vibration slice `x = [0, 3, 0, -3]` (units: `g`):
1. Compute the **mean** and remove DC offset.
2. Compute **RMS** by hand (no calculator needed!).
3. Compute **peak** and **crest factor**.
4. Predict what happens to RMS and crest factor if you multiply `x` by `5`.

### Exercise 2 — Interpret Real Vibration Summary Numbers
Without looking at the file names, match these four real recordings (from `data/processed/features.csv`, post `5 kHz` LP) to **`Normal_0`**, **`OR007@6_3`**, **`OR014@6_3`**, and **`B021_3`**:

| Mystery Recording | Mean RMS (`g`) | Mean Excess Kurtosis | Dominant Freq (`Hz`) |
|---|---:|---:|---:|
| **M1** | `0.5769` | `4.9888` | `3314` |
| **M2** | `0.0703` | `-0.2275` | `4143` |
| **M3** | `0.1171` | `0.0996` | `2020` |
| **M4** | `0.0925` | `0.4564` | `1817` |

Explain *which pair* confuses the baseline classifier and why.

### Exercise 3 — Calculate Bearing Defect Frequencies & FFT Resolution
For `108.mat` (`SKF 6205-2RS`, `Z=9`, `d=0.3126 in`, `D=1.537 in`, `θ=0°`, `RPM=1721`, `fs=12000`, `N=2048`):
1. Calculate `f_r` (shaft frequency in Hz).
2. Calculate `BPFO`, `BPFI`, `FTF`, and `2×BSF` (use multipliers `3.5848`, `5.4152`, `0.39828`, `4.7135`).
3. Calculate `Δf` (FFT bin spacing) and the project's tolerance `tol = max(1.5·Δf, 0.03·f_t)` at `BPFI`.
4. What sidebands surround `BPFI`? Check `reports/phase6/figures/envelope_spectrum_comparison.png` to spot them visually!

### Exercise 4 — Decode a Real Confusion Matrix
Here is the exact **Protocol A (`3 HP`) v1 Random Forest** window confusion matrix (`classes = ['Normal', 'InnerRace', 'Ball', 'OuterRace']`, rows = true, cols = predicted):

```text
[[117,   0,   0,   0],
 [  0, 266,  88,   0],
 [  0,   0, 353,   0],
 [  0,   1,  53, 300]]
```

1. Compute **recall** for each of the 4 classes.
2. Compute **precision** for `Ball`.
3. Compute **balanced accuracy**.
4. Which single error pattern accounts for almost all mistakes?
5. Why is **recording-level** accuracy still `10/10` (`1.0000`)?

### Exercise 5 — Modify a Preprocessing Parameter Safely
Copy `configs/baseline_v1.yaml` to a temporary scratch file (e.g. `configs/_try_win.yaml`), change `window_length` from `2048` to `4096` and `overlap` to `0.0` (do **not** overwrite `baseline_v1.yaml`!).
- Predict **before running**: how will `Δf`, total windows per `~122,000`-sample recording, and `Normal_0` window count change?
- Run a quick Python snippet calling `load_config` + `segment_recording` to verify. Delete `_try_win.yaml` afterward.

### Exercise 6 — Design & Test a Simple New Feature
Think of adding **`p95_abs`** (95th percentile of `|x|`) or **`rms_to_mad_ratio`** (`rms / mad`, handling `mad == 0`) inside a quick scratch test function (no need to break `baseline_v1` schema!).
- Answer: Is it **scale-invariant**? What should it return for an **all-zero** array and a **constant** array `[5, 5, 5, 5]`?

### Exercise 7 — Write a Real `pytest` Unit Test
Write a standalone `pytest` test verifying **`compute_kurtosis`** (from `bearing_fault_detection.features`) on:
1. A constant signal `[4.2] * 500` → expects `0.0`.
2. A pure sinusoid `sin(2π · 100 · t)` over an exact integer number of cycles → expects `≈ -1.5` (within `0.05`).
3. A very impulsive signal (zeros with one spike) → expects `> 10.0`.

### Exercise 8 — Hunt 3 Planted Data Leakage Bugs!
Inspect this intentionally buggy snippet — find **all three** distinct data-leakage bugs:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[feature_cols])  # Bug?
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, df["fault_type"], test_size=0.25, stratify=df["fault_type"], random_state=42
)
cols_with_meta = feature_cols + ["fault_diameter_in"]
model = RandomForestClassifier(random_state=42).fit(df.loc[idx_train, cols_with_meta], y_train)
```

### Exercise 9 — Run Live CLI Predictions & Test Guardrails
Execute these three commands from `bearing-fault-detection/`:
1. Predict `100.mat` (`Normal_3`, **`48 kHz`**) with the v1 RF model — **without** `--sampling-rate` first (observe what happens!), then **with** `--sampling-rate 48000`.
2. Predict `108.mat` (`IR007_3`, **`12 kHz`**) with Phase 6 `E` RF (`--bearing-model SKF_6205_2RS_DE`).
3. Record `predicted_label`, `window_vote_counts`, and `mean_probabilities` for both.

### Exercise 10 — Reproduce the v1 Baseline Safely
Check how to re-run `configs/baseline_v1.yaml` into a *separate* output folder (without overwriting `baselines/v1_baseline/` or `reports/`). Verify which manifest confirms zero leakage and how `baselines/v1_baseline/` checks SHA-256 integrity.

### Exercise 11 — Explain Two Real Misclassifications
Using verified logs from this repo:
1. **`OR014@6_3` on v1 Protocol A SVM** (`69` windows `Ball`, `49` windows `OuterRace`).
2. **`278.mat` (`FE SKF 6203-2RS`, true `InnerRace 0.007"`, `0 HP`) on Phase 6 `C` SVM** (`116/117` windows **`Ball`**, `mean_prob = 0.9880`!) vs **`F` RF** (`64` `InnerRace`, `47` `Ball`, `6` `OuterRace`, `mean_prob = 0.3940`).

Explain **why** the SVM was *dangerously overconfident* on `278.mat` while RF signaled genuine uncertainty.

---

---

## Part B — Complete Solutions (Spoiler Zone!)

### Solution 1 — Manual RMS & Crest Factor
1. `mean = (0 + 3 + 0 - 3) / 4 = 0`. Centered signal = `[0, 3, 0, -3]`.
2. `mean(x^2) = (0 + 9 + 0 + 9) / 4 = 4.5` → **`RMS = sqrt(4.5) ≈ 2.1213 g`**.
3. `peak = 3.0 g` → **`crest_factor = 3.0 / 2.1213 = sqrt(2) ≈ 1.4142`**.
4. Multiply by `5`: `RMS → 5 × 2.1213 = 10.6066 g` (scales linearly!), `crest_factor → 15 / 10.6066 = 1.4142` (**unchanged — scale-invariant!**).

### Solution 2 — Match Mystery Recordings
- **M1 = `OR007@6_3`** (loud `0.5769 g`, impulsive `4.99`, `3314 Hz`).
- **M2 = `Normal_0`** (quiet `0.0703 g`, negative kurtosis `-0.23`, `4143 Hz`).
- **M3 = `B021_3`** (`0.1171 g`, low kurtosis `0.10`, `2020 Hz`).
- **M4 = `OR014@6_3`** (`0.0925 g`, low kurtosis `0.46`, `1817 Hz`).
- **Confusing pair:** **`M3` (`B021_3`) and `M4` (`OR014@6_3`)** — nearly identical RMS (`~0.10–0.12 g`), kurtosis (`0.10–0.46`), and dominant frequency (`1817–2020 Hz`)! `OR014@6` is **6× quieter** than `OR007@6`!

### Solution 3 — Bearing Frequencies for `108.mat` (`1721 RPM`)
1. `f_r = 1721 / 60 = 28.6833 Hz`.
2. `BPFO = 3.5848 × 28.6833 = 102.82 Hz`; **`BPFI = 5.4152 × 28.6833 = 155.33 Hz`**; `FTF = 0.39828 × 28.6833 = 11.42 Hz`; `2×BSF = 4.7135 × 28.6833 = 135.20 Hz`.
3. `Δf = 12000 / 2048 = 5.8594 Hz`. `1.5 × Δf = 8.79 Hz`; `0.03 × 155.33 = 4.66 Hz` → **`tol = max(8.79, 4.66) = 8.79 Hz`** (resolution-limited!).
4. Sidebands around `BPFI`: **`BPFI - f_r = 126.6 Hz`** and **`BPFI + f_r = 184.0 Hz`**.

### Solution 4 — Confusion Matrix Math
1. Recalls: `Normal = 117/117 = 1.000`, `InnerRace = 266/354 = 0.7514`, `Ball = 353/353 = 1.000`, `OuterRace = 300/354 = 0.8475`.
2. `Ball` precision: `353 / (0 + 88 + 353 + 53) = 353 / 494 = 0.7146`.
3. Balanced accuracy: `(1.000 + 0.7514 + 1.000 + 0.8475) / 4 = 0.8997` (exact match to `reports/experiment_summary.json`!).
4. Main error: `InnerRace` (`88`) and `OuterRace` (`53`) windows misclassified as `Ball` (`141` of `142` errors!).
5. Recording majority vote stays `10/10`: `IR` has `266` right vs `88` wrong across its 3 files, and `OR` has `300` right vs `53` wrong (every individual `3 HP` file keeps a majority of correct windows!).

### Solution 5 — Window Length `4096`, Overlap `0.0`
- `Δf` halves: `12000 / 4096 = 2.93 Hz` (finer frequency bins, *but* `0.341 s` windows capture slower transients!).
- `~122,000`-sample recording drops from `~118` windows to `floor(122000 / 4096) = 29` windows (`4×` fewer training rows!).
- `Normal_0` (`~60,984` samples at `12 kHz`) drops from `58` windows to **`14`** windows! (Harder CV stratification!)

### Solution 6 — `rms_to_mad_ratio` Design
- **Scale-invariant?** **Yes!** `(k·rms) / (k·mad) = rms / mad`.
- **All-zero or constant `[5,5,5,5]`:** After DC removal, signal is all zeros → `mad = 0.0` → guard against `0/0` and return **`0.0`** (finite, zero warnings!). (For Gaussian noise, `rms / mad ≈ 1.4826`; impulsive spikes make it larger than `1.4826`.)

### Solution 7 — Sample `pytest` Unit Test
```python
import numpy as np
import pytest
from bearing_fault_detection.features import compute_kurtosis

def test_compute_kurtosis_reference_signals():
    assert compute_kurtosis(np.full(500, 4.2)) == 0.0
    t = np.arange(2048) / 12000.0
    # Integer cycles: 100 * 2048 / 12000 not exact; choose f = 60 * 12000 / 2048
    f_exact = 60.0 * 12000.0 / 2048.0
    sine = np.sin(2.0 * np.pi * f_exact * t)
    assert compute_kurtosis(sine) == pytest.approx(-1.5, abs=0.05)
    spiky = np.zeros(500)
    spiky[250] = 10.0
    assert compute_kurtosis(spiky) > 10.0
```

### Solution 8 — Three Leakage Bugs Caught
1. **Global scaling before splitting:** `scaler.fit_transform(df[feature_cols])` learns test-set mean and std! Move `StandardScaler` inside a `Pipeline` fitted only on `train_df`.
2. **Random window splitting:** `train_test_split` puts overlapping windows from the same recording in both train and test. Use `StratifiedGroupKFold` / `recording_id` splitting.
3. **Target-revealing metadata feature:** `fault_diameter_in` is `NaN` for `Normal` and directly encodes fault condition (and shouldn't exist at inference time!). `assert_features_are_clean` blocks this in our repo.

### Solution 9 — Live CLI Commands & Expected Verified Outputs
```powershell
# 1a. Refuses silently guessing fs:
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib
# -> fails with clear ValueError requiring --sampling-rate

# 1b. With --sampling-rate 48000:
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib --sampling-rate 48000
# -> Normal (117/117 votes, mean_prob = 0.9935)

# 2. Phase 6 E RF on 108.mat (reads X108RPM=1721 directly from .mat):
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/E_scale_invariant_robust/random_forest_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE
# -> InnerRace (119/119 votes, mean_prob = 0.9182)
```

### Solution 10 — Safe Reproduction
Copy `configs/baseline_v1.yaml` changing `paths.reports_dir` and `paths.artifacts_dir` to a scratch directory (e.g., `scratch_repro/`), then run:
```powershell
bearing-fd --config configs/scratch_repro.yaml evaluate
```
Check `data/manifests/split_audit.json` (`all_non_diagnostic_splits_clean: true`), and compare deterministic metrics (excluding wall-clock timing) against `baselines/v1_baseline/reports/experiment_summary.json`. Verify `baselines/v1_baseline/` hashes match via `test_baseline_v1_checkpoint_preserved_intact`.

### Solution 11 — Explaining Two Real Misclassifications
1. **`OR014@6_3` on v1 SVM:** At `0.014"`, outer-race RMS drops to **`0.0925 g`** (`6×` quieter than `0.007"` and `0.021"`), kurtosis drops to `0.456`, and dominant frequency falls to `1817 Hz` — landing right inside the `Ball` cluster (`B021_3` RMS `0.1171 g`, `2020 Hz`). Hence `69` windows voted `Ball` vs `49` `OuterRace`.
2. **`278.mat` (`FE SKF 6203-2RS`, `IR007_0`) on `C` SVM vs `F` RF:**
   - **`C` SVM** predicted **`Ball`** (`116/117` windows, **`mean_prob = 0.9880`**!) — classic **Platt-calibrated RBF SVM overconfidence under distribution shift**! Even though `FE` bearing geometry (`Z=8`) differs from DE (`Z=9`) and housing transmissibility changes the spectrum, RBF margin scaling mapped the shifted point to `0.988`.
   - **`F` RF** got **`InnerRace`** right (`64/117` votes, `47 Ball`, `6 OuterRace`), with **`mean_prob = 0.3940` vs `0.3788` `Ball`** — low tree agreement honestly warns a human operator that this recording is ambiguous / out-of-domain!

*(Next: [08_quick_revision.md](08_quick_revision.md))*
