# 03 — Machine Learning, Statistics & Data Leakage

This guide teaches every ML concept used in `splitting.py`, `models.py`, `evaluation.py`, `persistence.py`, and `ablation.py`.

---

## 1. The Three Models We Compare

### A. `DummyClassifier(strategy="most_frequent")` — The Sanity Floor
Always guesses whichever class has the most training windows (here `OuterRace` or `Ball` / `InnerRace`, ~`30%` of windows!).
- **Why include it?** To prove our real models genuinely beat blind guessing (`0.30` accuracy, **`0.115–0.119`** macro-F1!).

### B. Random Forest (`RandomForestClassifier`) — Ensemble of Decision Trees
A single decision tree asks simple threshold questions: *"Is `env_kurtosis > 3.2`? If yes, go right; is `order_env_band_ratio_5p1_6p2 > 0.15`? Predict `InnerRace`!"*
A **Random Forest** grows `100` or `200` slightly different trees (each trained on a random bootstrapped sample and considering a random subset of features at each split) and lets them **vote**.
- **Strengths here:** Needs **no feature scaling** (order-invariant splits), captures nonlinear rules, handles small tabular data cleanly, outputs interpretable feature importances, and gave much better OOD abstention than SVM.
- **Weakness:** Cannot **extrapolate** beyond training ranges (e.g., NTN `0.028"` amplitudes tower above SKF `OuterRace`, so trees dump all `934` NTN windows into the `OuterRace` leaf!).

### C. Support Vector Machine with RBF Kernel (`SVC(kernel="rbf")`)
Draws smooth curved boundaries by measuring Euclidean similarity between feature vectors:

$$K(u, v) = \exp\!\left(-\gamma \|u - v\|^2\right)$$

- **Hyperparameters tuned:**
  - `C ∈ {0.5, 1.0, 10.0, 50.0}`: low `C` = smoother margin (less overfitting); high `C` = tries harder to classify every training window perfectly.
  - `gamma ∈ {"scale", "auto"}`: controls how tightly each training point's influence hugs around it.
- **Why SVM STRICTLY needs Feature Scaling (while RF does NOT):**
  Imagine Window A vs Window B: `fft_spectral_centroid_hz` differs by `500 Hz`, while `rms` differs by `0.2 g`. Without scaling, `500² = 250,000` completely crushes `0.2² = 0.04` in the Euclidean distance `||u - v||²`!
  - `StandardScaler` transforms every feature to `mean = 0, std = 1` using **`(x - mean_train) / std_train`**.
  - **Why inside a `Pipeline`?** So `mean_train` and `std_train` are computed **strictly inside each training fold** — never touching validation or test data!
  - *Surprise Phase 6 finding:* `RobustScaler` (dividing by IQR) **hurt** SVM on `D/E/F` because sparse impulsive ratios have tiny IQRs, blowing up rare spike outliers!

### D. Platt Calibration (`CalibratedClassifierCV(..., ensemble=False)`)
Raw `SVC` outputs signed distances from the boundary, not probabilities. In `scikit-learn 1.10`, `SVC(probability=True)` is deprecated, so we wrap the tuned pipeline in `CalibratedClassifierCV(..., cv=sgkf_splits, ensemble=False)` (Platt logistic scaling fitted on out-of-fold validation scores).
- **Important limitation:** Our calibration folds reuse the same 3-fold `StratifiedGroupKFold` split as HPO (only 3 Normal training files exist!). Under distribution shift, **calibrated SVM became massively overconfident (`97–100%` false acceptance on `@12:00` and `FE 6203`)**!

---

## 2. Class Imbalance & Weighting

Primary CWRU subset has **`4` Normal recordings (`409` windows)** vs **`12` each for IR/Ball/OR (`~1,410` windows each)** — a `3.45:1` window imbalance.
- We set **`class_weight="balanced"`** so rare `Normal` errors cost ~`3.4×` more during training.
- In Phase 6, we also tested **recording-balanced weights** (so half-length `Normal_0` with `58` windows gets the same total weight as `Normal_1..3` with `117` windows) via `_WeightedSVMPipeline` — result: negligible impact (`±0.001–0.008`), proving imbalance wasn't the main bottleneck.

---

## 3. Data Leakage — The #1 Trap in Bearing ML

**Data leakage** means information from the test set accidentally sneaks into training, preprocessing, or model selection — producing fake `99.9%` accuracy that collapses on real new bearings.

### 5 Ways Leakage Happens (and How We Block Them)
1. **Overlapping windows split randomly (Protocol C):** Window 0 (`[0:2048]`) in train and Window 1 (`[1024:3072]`) in test share `50%` of the exact same samples! *Even with `overlap = 0.0`, random splitting still scores `0.997–1.000` because windows from the same `.mat` file share background noise and sensor fingerprints!*
2. **Duplicate recordings under different filenames:** Blocked by SHA-256 hashing contiguous signal bytes (`data_loader.py:48`).
3. **Target-revealing metadata used as features:** `assert_features_are_clean()` (`splitting.py:50`) rejects `recording_id`, `fault_diameter_in`, `motor_load_hp`, `rpm`, `fault_type`, `source_hash`, etc. (case- & whitespace-insensitive!).
4. **Scaler / Feature selector / Resonance band fit on full data:** `StandardScaler` and `SelectKBest(20)` live inside `Pipeline`; Spectral Kurtosis band selection runs strictly on `train_df` windows only!
5. **Unseen fault sizes appearing in training or CV:** Blocked by `verify_split_leakage()` (`splitting.py:65`).

---

## 4. Our 3 Evaluation Protocols (+ Critical CV Caveat!)

```mermaid
flowchart TB
    D["40 Primary SKF Recordings (4,643 windows)"]
    D --> PA["Protocol A: Unseen Motor Load<br/>Train: 0, 1, 2 HP (30 recs)<br/>Test: 3 HP (10 recs)<br/>(Note: same 9 fault bearings across loads!)"]
    D --> PB["Protocol B: 12-Fold Unseen Fault Size (LOFSO)<br/>Hold out 1 diameter (0.007, 0.014, or 0.021 in)<br/>× 1 rotated Normal load (0, 1, 2, or 3 HP)<br/>Tests: genuinely unseen faulty bearings!"]
    D --> PC["Protocol C: Naive Random Windows (DIAGNOSTIC ONLY)<br/>Random 75/25 window split<br/>Exposes leakage inflation (~0.999-1.000)!"]
```

### Principal-Audit Catch (FIN-01): Recording-ID CV vs Physical-Bearing CV
Inside Protocol B training (e.g., holding out `0.014"`), `train_df` contains `IR007_0..3` and `IR021_0..3`. Because `StratifiedGroupKFold(n_splits=3)` groups by **`recording_id`** (not physical bearing!), `IR007_0` lands in validation while `IR007_1..3` stay in training!
- That is **why** `cv_f1_macro` (`0.920–0.994`) was way higher than actual unseen-diameter test F1 (`0.467–0.757`).
- Diagnostic 2-fold physical-fault-bearing CV on `0.014"` dropped RF CV from `0.958 → 0.537` (`test=0.345`) and SVM CV from `0.922 → 0.351` (`test=0.307`, picking strongest regularization `C=0.5`)!

---

## 5. Metrics & Approximate Wilson 95% CIs

Suppose we have a **3-class confusion matrix** (hand-verified in `tests/test_adversarial_qa.py:290`):

| True \ Pred | A | B | C | Recall |
|---|---:|---:|---:|---:|
| **A** | `1` | `1` | `0` | `1/2 = 0.50` |
| **B** | `0` | `2` | `0` | `2/2 = 1.00` |
| **C** | `1` | `0` | `1` | `1/2 = 0.50` |

- **Accuracy** = `(1+2+1) / 6 = 0.667` (misleading when classes are imbalanced!)
- **Precision** (of things predicted X, how many were truly X?): `A=1/2=0.50`, `B=2/3=0.667`, `C=1/1=1.00`
- **Recall** (of true X, how many did we catch?): `A=0.50`, `B=1.00`, `C=0.50`
- **F1** = harmonic mean `2 · P · R / (P + R)`: `A=0.50`, `B=0.80`, `C=0.667`
- **Macro F1** = unweighted average across classes = `(0.50 + 0.80 + 0.667) / 3 = 0.656` (treats rare `Normal` equally to `InnerRace`!)
- **Balanced Accuracy** = unweighted average of recalls = `(0.50 + 1.00 + 0.50) / 3 = 0.667`.
- **Window-level vs Recording-level:** Window metrics grade every `0.17 s` slice. Recording metrics average window probabilities across one `.mat` file to make **one** diagnostic decision per bearing run!
- **Approximate Wilson Score Binomial 95% CI (`evaluation.py:75`):** Shows how uncertain small recording counts are! `10/10` (`100%` RF Protocol A) still has an approx. 95% CI of **`[0.7225, 1.0000]`**; `1/1` Normal recall has **`[0.2065, 1.0000]`**! *(Note: Wilson is **approximate**, not exact Clopper–Pearson, and assumes independent trials — our loads & folds are dependent.)*

---

## 6. Calibration, Distribution Shift & Abstention

- **Distribution shift:** Test data comes from a different regime than training — unseen fault diameter (`0.014"`), off-center load zone (`@12:00`, `@3:00`), different bearing model (`SKF 6203-2RS` FE), or different manufacturer/depth (`NTN 0.028"`).
- **Brier score / Log-loss / ECE (10-bin):** Measure whether predicted probabilities match actual accuracy (lower = better). On Protocol B, baseline RF Brier was `0.711` (log-loss `4.917`), improved by `E` to `0.438` (log-loss **`2.069`**).
- **Abstention ("I'm not sure — escalate to a human!"):** Reject predictions with `max_prob < τ`. At `τ = 0.9`, `E_scale_invariant_robust` RF achieved **`1.000` selective F1** on `83.6%` of Protocol A windows while falsely accepting only **`0.2%`** of `@12:00` OOD windows (whereas Platt-calibrated SVM falsely accepted `97–100%`!).

*(Next: [04_code_walkthrough.md](04_code_walkthrough.md))*
