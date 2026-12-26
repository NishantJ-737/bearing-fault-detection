# 05 — Experimental Results, Graphs & Scientific Interpretation

Every number, confusion matrix, and image linked in this chapter comes **directly** from actual runs stored in `reports/` and `reports/phase6/`. Nothing is fabricated or rounded upward.

> **Remember the Benchmark Status Rule:** Protocol A (`3 HP` load) and 12-fold Protocol B (`3 fault sizes × 4 Normal loads`) were inspected during Phases 1–6 development. Treat them as **development benchmarks**, *not* untouched independent confirmation. Only `CWRU 12k Fan-End SKF 6203-2RS` (`34` recordings, `3,919` windows) remained untouched during tuning — and it still sits on the **same CWRU test rig**.

---

## 1. Visual Gallery of Verified Figures

Open these PNGs side-by-side while reading this chapter:

### Baseline v1 (`reports/figures/`)
- ![Protocol Comparison](../../reports/figures/protocol_comparison.png) — *Protocol C (leaky `~1.0`) vs Protocol A (`0.90–0.92`) vs Protocol B (`0.47–0.49`).*
- ![Class Distribution](../../reports/figures/class_distribution.png) — *Primary 40-recording dataset balance (`4` Normal vs `12` per fault class).*
- ![Example Waveforms](../../reports/figures/example_waveforms.png) — *Time-domain vibration across Normal, IR, Ball, and OR.*
- ![Example FFT Spectra](../../reports/figures/example_fft_spectra.png) — *Single-sided Hann-windowed spectra after matched `5 kHz` LP.*
- ![Protocol A Window CMs](../../reports/figures/confusion_matrices_protocol_a_window.png) — *Window-level confusion matrices on unseen `3 HP` load.*
- ![Protocol A Recording CMs](../../reports/figures/confusion_matrices_protocol_a_recording.png) — *Recording-level majority/probability-averaged CMs on `3 HP`.*
- ![Protocol B Window CMs](../../reports/figures/confusion_matrices_protocol_b_window.png) — *Aggregated unseen-fault-size confusion matrices.*
- ![RF Feature Importance](../../reports/figures/rf_feature_importance.png) — *Top v1 Random Forest features (amplitude & `1.5–3 kHz` energy).*

### Phase 6 Physics-Informed Improvements (`reports/phase6/figures/`)
- ![SK Profile](../../reports/phase6/figures/sk_profile_training.png) — *Training-only STFT Spectral Kurtosis picking `[3500, 4500] Hz`.*
- ![Envelope Spectra](../../reports/phase6/figures/envelope_spectrum_comparison.png) — *Hilbert envelope spectra showing `BPFO`, `BPFI ± f_r`, `2×BSF` peaks.*
- ![Protocol B Ablation](../../reports/phase6/figures/ablation_protocol_b_comparison.png) — *12-fold LOFSO across `A–F` (SK vs fixed `1.5–4.5k`).*
- ![Shift Tests](../../reports/phase6/figures/ablation_protocol_a_lolo_normal0.png) — *Protocol A `3 HP`, LOLO `0 HP`, `Normal_0`, `@12:00`, and FE `6203`.*
- ![Robustness Variants](../../reports/phase6/figures/robustness_scaler_weights_fs.png) — *`RobustScaler`, recording weights, and `SelectKBest(20)` effects.*
- ![Perturbation Sensitivity](../../reports/phase6/figures/perturbation_sensitivity.png) — *`0.5×–5×` gain scaling and `±5%` RPM error tests.*
- ![Calibration and Abstention](../../reports/phase6/figures/calibration_and_abstention.png) — *Reliability diagrams, Brier/ECE, and OOD abstention curves.*

---

## 2. Why Random Window Splitting (`Protocol C`) Produces Misleadingly High Scores

| Model (v1 `22` features) | `cv_f1` | Window Macro-F1 | Window Bal. Acc | Rec Macro-F1 | Overlap = `0.0` F1 |
|---|---:|---:|---:|---:|---:|
| `random_forest` (Protocol C, **LEAKY**) | `0.9979` | **`0.9986`** | `0.9986` | `1.0000` | **`0.9970`** |
| `svm_rbf` (Protocol C, **LEAKY**) | `0.9995` | **`1.0000`** | `1.0000` | `1.0000` | **`1.0000`** |

Look at `cm_win` for Protocol C (row/column order = `['Normal', 'InnerRace', 'Ball', 'OuterRace']`):
- **RF:** `[[102, 0, 0, 0], [0, 353, 0, 0], [0, 0, 352, 1], [0, 0, 1, 352]]` (only 2 mistakes out of 1,161 windows!)
- **SVM:** `[[102, 0, 0, 0], [0, 353, 0, 0], [0, 0, 353, 0], [0, 0, 0, 353]]` (0 mistakes!)

**Why is this fake generalization?**
1. At `overlap = 0.5`, adjacent windows share **1,024 identical samples** (half a window). The test set literally contains copies of training data.
2. **Crucial deeper proof:** Even when we set `overlap = 0.0` (zero shared samples!), Protocol C still scores **`0.9970` (RF) / `1.0000` (SVM)**! Why? Because every recording (`IR014_2.mat`, `OR014@6_1.mat`, etc.) has a unique **recording fingerprint** — sensor mounting stiffness, exact pit amplitude, room background noise, and load. The model simply memorizes the 40 recordings instead of learning fault physics.

> **Never report Protocol C as genuine test accuracy.** It exists strictly as a controlled demonstration of *how badly* random splitting breaks vibration ML.

---

## 3. Recording-Aware Splitting (`Protocol A` & `LOLO`)

In **Protocol A**, **all 10 recordings from `3 HP` motor load** are held out (`1,178` windows total: `117 Normal`, `354 InnerRace`, `353 Ball`, `354 OuterRace`). Zero windows from `3 HP` touch training, scaling, tuning, or calibration.

| Model (v1 `22` features, `3 HP` test) | `cv_f1` | Win Macro-F1 | Win Bal. Acc | Rec Acc (Approx. Wilson 95% CI) | Rec Macro-F1 | Best Params |
|---|---:|---:|---:|---:|---:|---|
| `dummy_most_frequent` | — | `0.1155` | `0.2500` | `0.3000` `[0.108, 0.603]` | `0.1154` | `most_frequent` |
| `random_forest` | `0.9168` | **`0.9019`** | `0.8997` | `1.0000` `[0.723, 1.000]` | **`1.0000`** | `n=200, depth=None, leaf=1` |
| `svm_rbf` | `0.9094` | **`0.9199`** | `0.9181` | `0.9000` `[0.596, 0.982]` | **`0.9143`** | `C=1.0, gamma='scale'` |

**Protocol A window confusion matrices** (`['Normal', 'InnerRace', 'Ball', 'OuterRace']`):
- **Dummy:** `[[0, 0, 0, 117], [0, 0, 0, 354], [0, 0, 0, 353], [0, 0, 0, 354]]` — predicts `OuterRace` every time (`354/1178 = 30.05%` window accuracy, and `3/10 = 30.0%` recording accuracy because `3` of the `10` test files are `OuterRace`).
- **RF:** `[[117, 0, 0, 0], [0, 266, 88, 0], [0, 0, 353, 0], [0, 1, 53, 300]]` — `Normal` & `Ball` `100%`, but `88` `IR` windows & `53` `OR` windows confused with `Ball` (yet recording majority vote rescues all `10/10` files!).
- **SVM:** `[[117, 0, 0, 0], [0, 307, 47, 0], [0, 0, 353, 0], [0, 0, 69, 285]]` — **`OR014@6_3` (`118` windows) splits `69 Ball` vs `49 OuterRace`**, causing the 1 recording-level miss!

**Top 5 v1 RF importances (`3 HP`):** `fft_band_energy_1500_3000_hz` (`0.1237`), `peak_to_peak` (`0.0950`), `signal_energy` (`0.0915`), `var` (`0.0908`), `peak` (`0.0871`) — mostly **raw amplitude & band power**, which explains why amplitude changes hurt v1!

**Leave-One-Load-Out (`LOLO`, v1 across `0–3 HP`):**
- `0 HP`: RF **`0.8669`** (`Normal=1.0`) vs SVM **`0.7268`** (`Normal=0.0`!)
- `1 HP`: RF `0.9993` vs SVM `1.0000`
- `2 HP`: RF `0.9965` vs SVM `1.0000`
- `3 HP`: RF `0.9019` vs SVM `0.9199`

Notice why `1 HP` and `2 HP` are near-perfect (interpolating *between* `0 HP` and `3 HP`), while `0 HP` and `3 HP` are harder (extrapolating to boundary loads!).

---

## 4. Why `Normal_0` Fails Under Baseline SVM

Look at the actual `data/processed/features.csv` statistics for the 4 Normal recordings (post `5 kHz` LP):

| Recording | Windows | Mean RMS (`g`) | Mean Excess Kurtosis |
|---|---:|---:|---:|
| **`Normal_0` (`97.mat`, 0 HP)** | **`58`** *(half length!)* | **`0.0703`** *(highest!)* | **`-0.2275`** |
| `Normal_1` (`98.mat`, 1 HP) | `117` | `0.0597` | `-0.0349` |
| `Normal_2` (`99.mat`, 2 HP) | `117` | `0.0552` | `-0.0420` |
| `Normal_3` (`100.mat`, 3 HP) | `117` | `0.0553` | `0.0413` |

When `Normal_0` is held out:
- Training only sees `Normal_1–3` (RMS `0.055–0.060 g`), tightly clustered.
- `Normal_0` is **27% louder** (`0.0703 g`, unloaded shaft rattle + shorter `243,938`-sample file) and has negative kurtosis (`-0.2275`), pushing it outside the scaled RBF SVM's tight `Normal` boundary → **`0/58` windows recalled as Normal (`0.0`)** under `A`, `B`, and `C`!
- Once Phase 6 introduces **order-normalized & dimensionless robust features** (`D`, `E`, `F`), SVM recalls **`1.0` (`100%`)** of `Normal_0`!

---

## 5. Why Unseen Fault Sizes (`Protocol B`) — Especially `0.014"` — Are So Hard

Look at mean RMS (`g`) by class and fault diameter in `data/processed/features.csv` (post `5 kHz` LP):

| Class | `0.007"` | **`0.014"`** | `0.021"` | Physical Surprise |
|---|---:|---:|---:|---|
| **`Normal`** | — | `0.0587` (mean) | — | Quiet baseline |
| **`Ball`** | `0.1445` | `0.1382` | **`0.1189`** | *Decreases* as pit grows! |
| **`InnerRace`** | `0.2990` | **`0.1754`** | `0.4754` | Non-monotonic dip at `0.014"`! |
| **`OuterRace`** | `0.5995` | **`0.0939`** | `0.5656` | **6× quieter** at `0.014"`! |

Because **vibration amplitude is NOT proportional to fault diameter**, any amplitude-heavy model (`v1`!) fails catastrophically when `0.014"` is held out:
- **`OR014@6_3` vs neighbors:** `OR014@6_3` has RMS `0.0925 g`, kurtosis `0.4564`, dominant freq `1817 Hz` — almost identical to **`B021_3`** (`0.1171 g`, `0.0996`, `2020 Hz`) and **`B014_3`** (`0.1297 g`, `1927 Hz`), and nothing like `OR007@6_3` (`0.5769 g`, `3314 Hz`) or `OR021@6_3` (`0.5549 g`, `18.30`, `3399 Hz`)!
- **Per-diameter Protocol B v1 results:**
  - `0.007"`: RF `0.5411` / SVM `0.8018`
  - **`0.014"`:** RF **`0.3481`** / SVM **`0.2594`**
  - `0.021"`: RF `0.5921` / SVM `0.3387`
- **Overall 12-fold Protocol B v1:** Dummy `0.1186 ± 0.0016`, RF **`0.4938 ± 0.1187`** (`12/12` Normal), SVM **`0.4667 ± 0.2628`** (`9/12` Normal).

**Important `FIN-01` caveat inside Protocol B:** Look at the CV score gap! In holdout `0.014"`, `recording_id`-grouped CV reported `0.9575` (RF) and `0.9215` (SVM) because **all 3 CV folds share the exact same 7 physical bearings across different loads**. A diagnostic 2-fold physical-fault-bearing CV dropped to **`0.5371` (RF, test `0.3445`)** and **`0.3510` (SVM, test `0.3065`)** — honestly reflecting unseen-diameter difficulty!

---

## 6. Why Different Bearing Hardware & Load Zones Cause Failure

| Transfer Test | v1 `A` (RF / SVM) | Phase 6 `E` (RF / SVM) | Phase 6 `F` (RF / SVM) | Why It Fails or Improves |
|---|---:|---:|---:|---|
| **Off-center OR `@3:00`** (`941` win) | `0.000` / **`0.993`** | `0.528` / **`0.000`** | `0.430` / **`0.000`** | Pit sits outside main load zone (6:00); SVM shifted boundary completely |
| **Off-center OR `@12:00`** (`942` win) | `0.233` / `0.309` | **`0.857`** / **`0.800`** | `0.844` / `0.541` | Scale-invariant envelope features (`E`) beat amplitude shift! |
| **NTN `0.028"`** (`934` win, IR & Ball) | **`0.000` / `0.000`** | N/A *(no geometry)* | N/A *(no geometry)* | All `934` win predicted `OuterRace`! Depth `0.050"` vs `0.011"`, diff manufacturer, unpublished geometry |
| **Untouched FE `SKF 6203-2RS`** (`3,919` win) | `0.541` / `0.462` | `0.714` / `0.251` *(Norm `0.0`)* | **`0.745`** / `0.261` *(Norm `0.0`)* | Same rig, diff bearing (`Z=8` vs `9`) + FE housing transmissibility. RF gained `+0.20` (`OR=0.987, Norm=0.983, IR=0.586, B=0.571`), while SVM collapsed `Normal=0.0`! |

**Lesson:** Cross-hardware failures are **real distribution shift**, not software bugs. A classifier trained on one EDM pit depth (`0.011"`) and one bearing housing transfer path cannot magically generalize to a `4.5×` deeper NTN pit (`0.050"`) or an uncalibrated Fan-End sensor path.

---

## 7. Complete Phase 6 Ablation Summary (`A–F`, SK `[3500, 4500] Hz`)

| Config (# Feats) | Proto B RF ± SD (Norm) | Proto B SVM ± SD (Norm) | `0.014"` (RF / SVM) | Proto A `3 HP` (RF / SVM) | `0 HP` Norm | Gain `0.5×–5×` |
|---|---:|---:|---:|---:|---:|---|
| **A (`22`)** | `0.4938 ± 0.1187` (12/12) | `0.4667 ± 0.2628` (9/12) | `0.348 / 0.259` | `0.902 / 0.920` | `1.0 / 0.0` | **Collapses** (`0.22–0.25`) |
| **B (`31`, `+env`)** | `0.5755 ± 0.2600` (12/12) | `0.5009 ± 0.2320` (10/12) | `0.348 / 0.340` | `0.988 / 0.975` | `1.0 / 0.0` | Partial |
| **C (`41`, `+phys`)** | `0.7425 ± 0.2941` (12/12) | `0.5714 ± 0.2970` (11/12) | `0.349 / 0.313` | `0.968 / 0.977` | `1.0 / 0.0` | Degrades (`22` abs kept) |
| **D (`33`, `+order`)** | **`0.7567 ± 0.2960`** (12/12) | `0.5883 ± 0.2340` *(K20: `0.736`)* | `0.359 / 0.495` | `0.992 / 0.996` | `1.0 / 1.0` | Degrades (`0.5×` RF `0.392`) |
| **E (`53`, `scale_inv`)** | `0.7132 ± 0.1758` (**min `0.549`**) | `0.6330 ± 0.1158` *(K20: **`0.773`**)* | **`0.554`** / `0.492` | `0.993 / 0.994` | `1.0 / 1.0` | **Exact invariance!** (`0.993 / 0.994`) |
| **F (`69`, `combined`)** | `0.6831 ± 0.2368` (12/12) | **`0.6656 ± 0.1666`** *(K20: `0.751`)* | `0.431 / 0.519` | **`0.995` / `0.995`** | `1.0 / 1.0` | Degrades (`5×` SVM `0.115`) |

*(SK `[3500, 4500] Hz` also beat the fixed `[1500, 4500] Hz` band — most dramatically on `E` SVM: `0.6330` vs `0.4076`, **+0.2254**!)*

**What Phase 6 genuinely achieved:**
- Solved `0.007"` (`0.541 → 0.986` RF) and `0.021"` (`0.592 → 0.931` RF) unseen fault diameters.
- Cured `Normal_0` under SVM (`0.0 → 1.0` in `D–F`).
- Delivered **exact `0.5×–5×` gain invariance**, worst-fold stability (`0.344 → 0.549`), lower log-loss (`4.917 → 2.069`), `@12:00` transfer (`0.233 → 0.857`), and useful RF abstention (`τ=0.9`: `cov=0.836`, `selF1=1.000`, `@12:00 FAR=0.002`, `FE FAR=0.033`) with **`E`**.
- Improved untouched `FE SKF 6203-2RS` RF from `0.541 → 0.745` (`F`).

**What Phase 6 failed to solve:**
- `0.014"` still tops out at **`0.554` RF** (`0.519` SVM).
- `@3:00` OR drops to **`0.000`** under SVM `C–F`.
- `FE 6203` SVM collapses to **`Normal=0.0` (`0.239–0.261`)** whenever geometry-parameterized `phys_*` features shift.
- **Note the `FIN-02` audit finding:** Archived Phase 6 used `pooling="pooled"` SK (`[3500, 4500] Hz`), which has cross-class mixture bias (`3.57` on stationary Gaussian mix). `envelope.py` now defaults to `"per_window_mean"` (picks `[2500, 3500] Hz` on Protocol A); re-running the full 30–40 min ablation on the new default remains documented future work.

---

## 8. How to Explain Negative Results Confidently & Accurately

Interviewers **love** candidates who don't hide failed experiments. Use this pattern: **What we tried → What actually happened → Why physically/mathematically → What we chose instead.**

| Negative Result | Exact Numbers | Confident, Honest Explanation |
|---|---|---|
| **`RobustScaler` hurt SVM** | `D: 0.588→0.476`, `E: 0.633→0.606`, `F: 0.666→0.574` | Envelope harmonic ratios are sparse/impulsive — most windows sit near `0`, making `IQR` tiny. Dividing by tiny `IQR` blew up true fault spikes into huge coordinates that warped the RBF kernel. We kept `StandardScaler`. |
| **Recording-balanced weights did almost nothing** | `±0.001–0.008` on `A, D, E, F` | Hypothesis: `Normal_0` (`58` windows) was drowned out by `117`-window recordings. Disproved: the root cause was amplitude shift, not window-count imbalance. |
| **`SelectKBest(20)` hurt RF on `D`** | RF `0.757→0.650`, Normal `12/12→11/12` | Univariate ANOVA `f_classif` discards subtle interaction features that RF trees combine via embedded subsampling. It *helped* RBF SVM massively (`E: 0.633→0.773`) because RBF treats all noisy dimensions equally in Euclidean distance! |
| **Platt-calibrated SVM is useless for OOD abstention** | `errFAR=1.000`, `@12:00 FAR=97–100%`, `FE FAR=90–100%` | Sigmoid scaling fitted on reused `recording_id` folds maps large RBF decision values to `p ≈ 0.99` even far outside the training manifold. Only RF tree-vote variance (`E` RF at `τ=0.9`) rejected OOD reliably. |
| **Off-center `@3:00` OR & `FE` SVM collapse** | `@3:00 SVM=0.000`, `FE SVM=0.239–0.261` | Geometry ratios calibrate cleanly to the DE load zone (`@6:00`) but shift under different sensor transmissibility paths (`FE` housing) and out-of-load-zone impacts (`@3:00`), flipping RBF SVM hyperplanes. |
| **NTN `0.028"` `0%` accuracy** | RF `0.000`, SVM `0.000` (all `934` predicted `OR`) | Depth `0.050"` (`4.5×` deeper than SKF `0.011"`), different manufacturer, and unpublished internal geometry. We refused to fabricate NTN constants or tune on it. |

---

## 9. Why High Test Coverage ≠ High ML Accuracy

- **`111/111` tests pass (`91–100%` core coverage, `80%` total across `23` modules).**
- **What that proves:** Our RMS, kurtosis, FFT, Hilbert envelope, bearing-frequency math, leakage guards, CLI checks, and persistence code do **exactly what their specs say** with no crashes or silent schema bugs.
- **What it does NOT prove:** That a `53`-feature classifier can distinguish a `0.014"` pit from a `Ball` pit when both vibrate at `~0.1 g`! Software correctness guarantees *you are measuring the true scientific answer* — even when that true answer is `0.49` or `0.55`!

---

## 10. Why Lab CWRU Results Do NOT Prove Industrial Readiness

1. **Clean lab rig:** Fixed shaft speed (`1721–1797 RPM`), minimal background machinery vibration, controlled radial load. Real factories have variable VFDs, gears, pumps, misalignment, and temperature drift.
2. **EDM single-point defects:** Real bearings spall gradually with distributed wear, debris, and lubrication starvation — not crisp laser/EDM slots.
3. **Tiny sample count:** Only **4** Normal files (`2` lacking embedded RPM), and `IR007_0..3` are 4 loads of **1** physical bearing — not 4 independent defective bearings.
4. **No external rig validation:** `NASA IMS`, `Paderborn KAt`, and `Zenodo PU` could not be fetched directly (`HTTP 403` / self-signed TLS / timeout), so cross-rig generalization remains **unverified**.
5. **Known failure modes remain:** `0.014"` (`0.554` RF), `@3:00` OR, `FE` SVM `Normal=0.0`, NTN `0.0%`, and uncalibrated SVM OOD probabilities.

*(Next: [06_interview_questions.md](06_interview_questions.md))*
