# Deployment Verification Report — `v0.2.0` (Streamlit Community Cloud)

**Date:** 2026-12-27  
**Target repository:** `https://github.com/NishantJ-737/bearing-fault-detection` (`main`)  
**Target host:** Streamlit Community Cloud (`app.py`, Python `3.12`, `requirements.txt`)  
**Deployment status:** **NOT YET DEPLOYED** (prepared and verified locally; GitHub push & Streamlit Cloud creation require manual user authorization).

---

## Release Verdict

## **VERDICT: `READY FOR PUBLICATION`** *(with disclosed Linux/Python `3.12` remote-CI & unpatched-transitive-`Pillow` caveats)*

All local code, packaging, integrity-pinning, upload-hardening, clean-checkout installation (`pip install -r requirements.txt`), `AppTest`, and live browser smoke checks passed. Nothing is deployed publicly yet; **Linux / Python `3.12` execution on Streamlit Community Cloud itself remains unverified until you push and deploy.**

---

## 1. Files Changed / Added (`v0.2.0` vs `e019af3`)

| Category | File(s) | Purpose |
|---|---|---|
| **Pinned Models** | `deploy/models/**` (10 files), `deploy/model_manifest.json` | 5 verified existing bundles (`1.19 MB` total) + full SHA-256 & byte-length manifest |
| **Cloud Config** | `.python-version`, `.streamlit/config.toml`, `requirements.txt` | Targets Python `3.12`, `maxUploadSize = 25`, XSRF enabled, `scikit-learn==1.10.0`, `joblib==1.6.0`, `streamlit>=1.40,<2.0`, `-e .` |
| **Synthetic Demo** | `src/bearing_fault_detection/synthetic_demo.py` | 4 pure-NumPy physics-simulated waveforms explicitly marked `NOT real CWRU` |
| **App & Security** | `src/bearing_fault_detection/demo_service.py`, `app.py` | Manifest-pinned verification, MAT v5 `zlib` bomb guard (`128 MB`), HDF5 rejection, header-only `.npy` check, `1,000,000`-sample & `50`-CSV-column caps, OO Matplotlib `Figure`, stale-result clearing |
| **Packaging & CI** | `pyproject.toml`, `src/bearing_fault_detection/__init__.py`, `.github/workflows/ci.yml` | Version bump `0.1.0 → 0.2.0`; CI installs `.[dev,demo]`, lints/type-checks `app.py`, runs `AppTest` + hardening tests |
| **Tests** | `tests/test_deployment_hardening.py` | 8 new tests covering manifest pinning, dual-file tamper rejection, path traversal, MAT bomb, `.npy`/CSV caps, synthetic demos, concurrency isolation, stale-result clearing |
| **Documentation** | `docs/deployment.md`, `docs/deployment_verification_report.md`, `CHANGELOG.md`, `README.md` | Exact cloud setup, troubleshooting, rollback, changelog, and release notes |

---

## 2. Selected Model Artifacts & Sizes (`1.19 MB` Total, Zero Retraining)

Copied verbatim from existing verified training runs (no retraining performed). Binary `.joblib` preserved via `.gitattributes` (`*.joblib binary`); `.meta.json` normalized to LF (`*.json text eol=lf`) so hashes match identically across Windows and Linux.

| Manifest ID | Repository Path | Model | Feature Set | Schema | `.joblib` Bytes | `.meta.json` Bytes | Trained `scikit-learn` |
|---|---|---|---|---:|---:|---:|---|
| `v1_baseline_rf` | `deploy/models/v1_baseline/random_forest_protocol_a.joblib` | `random_forest` | `A_baseline_22` (22) | 1 | `310,554` | `1,933` | `1.10.0` |
| `v1_baseline_svm` | `deploy/models/v1_baseline/svm_rbf_protocol_a.joblib` | `svm_rbf` | `A_baseline_22` (22) | 1 | `100,528` | `1,918` | `1.10.0` |
| `phase6_d_rf` | `deploy/models/phase6_d_order_norm/random_forest_protocol_a.joblib` | `random_forest` | `D_baseline_plus_order_norm` (33) | 2 | `230,941` | `2,998` | `1.10.0` |
| `phase6_e_rf` | `deploy/models/phase6_e_scale_inv/random_forest_protocol_a.joblib` | `random_forest` | `E_scale_invariant_robust` (53) | 2 | `326,694` | `3,648` | `1.10.0` |
| `phase6_e_svm` | `deploy/models/phase6_e_scale_inv/svm_rbf_protocol_a.joblib` | `svm_rbf` | `E_scale_invariant_robust` (53) | 2 | `263,687` | `3,633` | `1.10.0` |

**Total:** `1,246,534` bytes (**`1.19 MB`**). Original `artifacts/` remains gitignored.

---

## 3. Artifact Integrity Verification

Full SHA-256 digests are pinned in tracked repository config [../deploy/model_manifest.json](../deploy/model_manifest.json):
- `v1_baseline_rf`: `model=fbea4ee938990c97...` (`meta=1a11ee29183a7032...`)
- `v1_baseline_svm`: `model=891060e1a403c0f9...` (`meta=28dbe031c879105e...`)
- `phase6_d_rf`: `model=e0044994c1966639...` (`meta=1daf641e8c9a0868...`)
- `phase6_e_rf`: `model=366fcca68e03c335...` (`meta=13c786b65dbfc857...`)
- `phase6_e_svm`: `model=21dfae7078c72340...` (`meta=91a319aff3b56561...`)

Verified guarantees (`tests/test_deployment_hardening.py`):
- **Dual-file tamper test:** Modifying *both* `.joblib` AND updating `.meta.json`'s `model_sha256` consistently is **blocked** before `joblib.load()`.
- **Unpinned/rogue file test:** Dropping an unlisted `.joblib` inside `deploy/models/` is ignored by `app.py` (`load_deployment_models`).
- **Path traversal & missing file tests:** `../outside.joblib` rejected; deleting one artifact skips only that bundle with a visible integrity warning while the remaining 4 stay functional.
- **No user model uploads:** `.pkl`, `.pickle`, `.joblib`, `.pt`, `.pth`, `.h5`, and `.onnx` are unconditionally rejected.

---

## 4. Dependency Configuration & Live PyPI Verification

- **`requirements.txt`** (Streamlit Cloud root file; `requirements-lock.txt` remains strictly the Windows / Python `3.14.4` local dev snapshot):
  `numpy>=2.0,<3.0`, `scipy>=1.14,<2.0`, `scikit-learn==1.10.0`, `pandas>=2.2,<4.0`, `matplotlib>=3.9,<4.0`, `PyYAML>=6.0,<7.0`, `requests>=2.31,<3.0`, `joblib==1.6.0`, `streamlit>=1.40,<2.0`, `-e .`.
- **Live PyPI check (`2026-12-27`):**
  - `scikit-learn==1.10.0` requires **`Python >= 3.12`** and publishes both `cp312-manylinux_2_27_x86_64` and `aarch64` wheels.
  - `numpy 2.5.5` and `scipy 1.18.1` also declare `requires_python >= 3.12`.
  - **`Pillow` advisory discrepancy verified live:** Web advisory search cites `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`, CWE-190 integer overflow in `PIL.ImageMath` on crafted mode-`I` TIFFs) fixed in `Pillow 13.1.0`, **but live PyPI JSON still served `13.0.0` as the latest release** (no `13.1.0` wheel available via `pip` yet). We deliberately did *not* pin `pillow>=13.1.0` (which would break cloud installation). Reachability: `PIL.ImageMath` is never called by this repository.

---

## 5. Exact Automated Check & Test Results (`.venv`, Windows 11, Python `3.14.4`)

- `python -m pip check` → **`No broken requirements found.`** (`PIP_CHECK=0`)
- `ruff check app.py src tests scripts` → **`All checks passed!`** (`RUFF=0`)
- `mypy --no-incremental src app.py` → **`Success: no issues found in 25 source files`** (`MYPY=0`)
- `pytest --cov=bearing_fault_detection --cov-report=term-missing -q` → **`119 passed, 0 failed, 3 expected sklearn f_classif warnings`** (`78.07s`, `PYTEST=0`)
  - Total coverage: **`80%`** (`3,819` statements); `synthetic_demo.py` **`96%`**; `demo_service.py` **`83%`**; core deterministic modules **`91–100%`** (`ablation.py` `24%`, real-data orchestration script).
- Privacy/secret scan: zero credentials/tokens and zero local filesystem paths (`NishantJ-737` appears solely as the intended public GitHub handle).

---

## 6. Clean-Checkout Cloud Simulation (`git archive` Zip → Brand-New Venv)

Exported commit `3f93cb1` via `git archive --format=zip` into an isolated scratch directory (**`0` raw `.mat` files**, **`artifacts/` absent**, **`10` files in `deploy/models/`**), created a brand-new venv, and ran `pip install -r requirements.txt`:
- `INSTALL_EXIT=0`, `PIP_CHECK_EXIT=0` (`No broken requirements found.`).
- Imported `bearing_fault_detection 0.2.0` directly from clean-checkout `src/` (`sklearn 1.10.0`, `joblib 1.6.0`, `streamlit 1.69.0`).
- `load_deployment_models`: **`5` pinned bundles, `0` errors**.
- `discover_example_recordings`: **`[]`** (no raw CWRU required).
- `run_synthetic_demo_analysis("synthetic_inner_race_bpfi", phase6_e_rf)`: **`InnerRace` (`45` windows), envelope peak `158.2 Hz` vs theoretical `BPFI = 157.9 Hz`**, JSON `is_synthetic_input: true`, Markdown includes `SYNTHETIC DEMONSTRATION SIGNAL`.
- `run_demo_analysis_from_bytes("cloud_test.csv", ...)`: **`Normal` (`0.840`), `source: "user_upload"`**.
- `load_experiment_comparison_tables`: `v1_comparison (42, 23)`, `phase6_ablation_b (33, 17)`.
- `AppTest` against clean checkout: default source **`Synthetic Demo`**, `v1 RF` ran (`45` windows, `2` `SYNTHETIC` warnings), switching model cleared stale metrics (`stale_clear_ok: True`), `phase6_e_rf` ran cleanly (`0` exceptions).
- **Live browser visual check (`http://localhost:8502`, temporary daemon subsequently stopped):** Confirmed all 5 `[pinned]` options, zero integrity warnings, `Synthetic Demo` default (no `Local CWRU Example`), `SYNTHETIC DEMONSTRATION SIGNAL` banner, Tab 1 metrics (`InnerRace`, `0.699`, `45/45`), and Tab 2 Hilbert envelope peak aligned at **`BPFI = 157.9 Hz`** with zero browser console errors.

*(Minor non-blocking UI polish noted during live verification: (1) `0.699` formats as `"Low mean window confidence (0.70 < 0.70)"` at 2 decimals, and (2) Streamlit `1.69.0` logs `use_container_width` deprecation warnings on server stdout — replace with `width="stretch"` in a future cleanup.)*

---

## 7. Remaining Security, Operational & Scientific Limitations

1. **Unverified remote/platform items:** Linux (`ubuntu-latest`), macOS, **Python `3.12` runtime execution**, remote GitHub Actions CI, and actual **Streamlit Community Cloud** hosting/memory/latency have **not** been executed yet (local host only provides Python `3.14.4` and unsupported `3.8`).
2. **Transitive dependency advisory:** `Pillow 13.0.0` `CVE-2026-137940` remains unpatched on PyPI as of `2026-12-27` (`PIL.ImageMath` unreachable).
3. **Inherent pickle trust model:** `.joblib` uses Python pickle; security relies strictly on maintainer control of `deploy/model_manifest.json` + GitHub repository write protection.
4. **Scientific caveats unchanged:** Single CWRU lab rig, `4` Normal baseline recordings, `FIN-01` `recording_id` vs physical-bearing CV gap, `FIN-02` pooled SK note for archived Phase 6 outputs, `0.014"` non-monotonic amplitudes, NTN `0.028"` `0%`, `@3:00` SVM `0.000`, `FE 6203` SVM `Normal=0.0`, Platt-calibrated SVM OOD overconfidence, and approximate Wilson 95% CIs.
5. **Synthetic demos:** Pure mathematical simulations — **never** present synthetic dashboard outputs as real CWRU performance.

---

## 8. Exact Publication & Deployment Steps (Manual Actions Required)

1. Create GitHub repository **`https://github.com/NishantJ-737/bearing-fault-detection`** (empty, no initial README/license).
2. From `bearing-fault-detection/`, push preserved history and both tags (**`v0.1.0` remains untouched**):
   ```powershell
   git remote add origin https://github.com/NishantJ-737/bearing-fault-detection.git
   git push -u origin main
   git push origin v0.1.0 v0.2.0
   ```
3. Verify GitHub Actions CI passes on **`ubuntu-latest` + `windows-latest` Python `3.12`**.
4. Open `https://share.streamlit.io` → **Create app** → Repository `NishantJ-737/bearing-fault-detection`, Branch `main`, Main file path `app.py`, **Advanced settings → Python version `3.12`**, leave Secrets empty, click **Deploy!**.
5. Execute the 6 post-deploy smoke checks in [deployment.md](deployment.md).
6. Enable GitHub branch protection / 2FA on `NishantJ-737` so `deploy/model_manifest.json` and `deploy/models/` remain maintainer-controlled.

---

## 9. `v0.2.1` Pre-Publication Addendum (2026-12-27)

- Fixed confidence-threshold rounding in `demo_service.py` (`0.699` now formats as `0.699 < 0.70`, never `0.70 < 0.70`).
- Replaced all 7 deprecated `use_container_width=True` calls in `app.py` with `width="stretch"` and raised minimum Streamlit bound to `streamlit>=1.50,<2.0` in `pyproject.toml` and `requirements.txt`.
- Rechecked `Pillow 13.0.0` `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) against authoritative sources: OSV (`modified 2026-12-22`, `last_affected: 13.0.0`, no `fixed` version published), NVD (`CVSS 4.0 = 5.7 MEDIUM`, local vector `AV:L`, `Awaiting Analysis`), and live PyPI JSON (`13.0.0` latest; `13.1.0` not yet published). Confirmed non-exploitable via `.mat/.csv/.npy` uploads (`PIL.ImageMath` unused) — **not a deployment blocker**.
- Full Git history scan: `0` forbidden files, `0` secret hits, `0` local path hits; largest blob `326,694 B`; `5/5` pinned manifest SHA-256 & byte lengths verified.
- Post-edit checks: `pip check` clean, `ruff` clean, `mypy --no-incremental src app.py` clean (`25` files), `pytest tests/test_deployment_hardening.py tests/test_demo_app.py`: **`21 passed in 13.87s`**.

---

## 10. Remote GitHub Actions CI & `pip-audit` Verification (`2026-12-27`)

- **Published repository:** `https://github.com/NishantJ-737/bearing-fault-detection`
- **Latest release:** `https://github.com/NishantJ-737/bearing-fault-detection/releases/tag/v0.2.1` (`0849040`)
- **Inspected run:** `https://github.com/NishantJ-737/bearing-fault-detection/actions/runs/52035062950` (`0849040c322804b1e9edde49c68af8d98edc41eb`, workflow conclusion `success` due to pre-existing `continue-on-error: true` on `dependency-audit`).

### Job Results (`run 52035062950`)
| Job | Environment | Duration | Status | Details |
|---|---|---:|---|---|
| `checks (ubuntu-latest, 3.12)` | Ubuntu `26.04.1 LTS`, Python `3.12.16` | `1m40s` | **`success`** | `pip check`, `ruff`, `mypy` (`25` files), `pytest`: **`118 passed, 1 skipped, 1 deselected, 3 warnings` (`79%` coverage)** |
| `checks (windows-latest, 3.12)` | Windows, Python `3.12.10` | `3m07s` | **`success`** | `pip check`, `ruff`, `mypy` (`25` files), `pytest`: **`118 passed, 1 skipped, 1 deselected, 3 warnings` (`79%` coverage)** |
| `dependency-audit` | Ubuntu `26.04.1 LTS`, Python `3.12.16` | `39s` | **`failure`** | `pip-audit --desc on` exited **`1`** on **1 known vulnerability** (`pillow 13.0.0`, `CVE-2026-137940`, no fix published) |

*(The single skipped test in `run 52035062950` was `test_streamlit_apptest_renders_and_exercises_workflows`, which checked `artifacts/models/` instead of `deploy/model_manifest.json`; fixed on `main` so both Ubuntu & Windows CI execute all `119` non-`real_data` tests.)*

### Exact `dependency-audit` Failure Analysis
- **Failing command:** `pip-audit --desc on` (`pip-audit 2.10.1`), exit code **`1`**.
- **Vulnerability DB status:** No network/API failures; local editable `bearing-fault-detection 0.2.1` skipped (not on PyPI).
- **Finding (`1` package, `1` vulnerability; all `62` other installed runtime + Streamlit + transitive dependencies clean):**
  - **Package / Version:** `pillow 13.0.0` (direct requirement of **both** `matplotlib 3.11.2` and `streamlit 1.69.0`).
  - **ID / Alias:** `CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9` (OSV `last_affected: 13.0.0`, modified `2026-12-22`; NVD `CVSS 4.0 = 5.7 MEDIUM`, `AV:L`, `Awaiting Analysis`).
  - **Fix versions available:** **None** — verified live `2026-12-27` that **`13.0.0`** (published `2026-10-16`) is the latest release on **both** PyPI and `python-pillow/Pillow/releases`.
  - **Cause:** `DIV_I` (`src/_imagingmath.c:86`) and `MOD_I` (`src/_imagingmath.c:89`) check only `v2 != 0`, allowing `INT32_MIN / -1` or `% -1` to raise `SIGFPE` if `PIL.ImageMath` runs on a crafted mode-`I` TIFF.
- **Why not removed, downgraded, or suppressed:**
  - Cannot remove `pillow` without removing both Matplotlib plots and Streamlit itself.
  - Downgrading does not fix it (OSV lists `0` through `13.0.0` affected).
  - Did **not** add `--ignore-vuln` or remove the audit job; the red cross on `dependency-audit` remains intentionally visible until `Pillow 13.1.0` publishes to PyPI.
- **Exposure & mitigation for public upload-enabled dashboard:**
  - **Non-exploitable via uploads:** `0` references to `PIL`, `ImageMath`, `.tif`, or `.tiff` exist in `app.py` or `src/`. `validate_upload_bytes()` unconditionally rejects image/TIFF extensions (allowing only `.mat`, `.csv`, `.npy`).
  - **Action when upstream ships:** Upgrade `pillow` once `13.1.0` appears on PyPI (re-run `pip-audit` — CI will turn green automatically).
- **Model parity verified (`108.mat`, `119` windows, all 5 pinned SHA-256 matched `artifacts/` verbatim):**
  `v1_baseline_rf` `InnerRace (0.4990)`, `v1_baseline_svm` `InnerRace (0.9883)`, `phase6_d_rf` `InnerRace (0.8838)`, `phase6_e_rf` `InnerRace (0.9182)`, `phase6_e_svm` `InnerRace (0.9993)`.

### Verdict (After Remote CI Verification)
**`READY FOR PUBLIC DEPLOYMENT`** — Ubuntu `3.12` and Windows `3.12` CI checks pass, pinned artifact integrity and upload hardening pass, and the sole `dependency-audit` finding (`pillow 13.0.0`, `CVE-2026-137940`) is upstream-unpatched and unreachable through this application's upload path.

---

## 11. Independent Reviewer Investigation & `v0.2.2` Improvements (`2026-12-27`)

### 11.1 Scientific Root Cause of `8/20` Synthetic Demo Matches
- **Implementation / parity defect check:** Exported all 4 synthetic waveforms to `.npy` and ran CLI `predict_recording()` alongside `demo_service.run_synthetic_demo_analysis()` across all 5 pinned models (**20 combinations**): **`0` parity mismatches** (every label and probability matched identically).
- **Exact matches reproduced:** **`8/20`** (`v1_baseline_rf`: `Normal`; `v1_baseline_svm`: `OuterRace`; `phase6_d_rf`: `Normal`, `InnerRace`; `phase6_e_rf`: `OuterRace`, `InnerRace`, `Ball`; `phase6_e_svm`: `Ball`).
- **Why `Phase 6E SVM` predicted `Ball` at `0.9753–0.9755` on all 4 signals (RBF intercept collapse):**
  Under `E SVM`'s fitted `StandardScaler`, the synthetic signals produced massive out-of-distribution `|z|` shifts:
  - `healthy_1750rpm`: `phys_raw_bpfo_h1_ratio` **`z = +97.45`** (`0.0032` vs train mean `0.0000`), `fft_spectral_entropy` `z = +4.19`.
  - `outer_race_bpfo`: `phys_raw_bpfo_h1_ratio` **`z = +47.86`**, `phys_env_bpfo_h1_snr` `z = +10.76`.
  - `inner_race_bpfi`: `phys_env_bpfi_h1_snr` **`z = +17.59`**, `phys_env_two_bsf_h1_snr` `z = +13.12`.
  - `ball_2xbsf`: `phys_raw_bpfo_h1_ratio` **`z = +27.44`**, `phys_env_two_bsf_h123_ratio` `z = +16.19`.
  Because `exp(-γ‖x − x_sv‖²) → 0` for every support vector, the RBF decision function collapses to its constant bias intercepts — producing the **same** Platt-scaled vector (`Ball: 0.9755, InnerRace: 0.0000, Normal: 0.0234, OuterRace: 0.0011`) regardless of input.
- **Why `Phase 6E RF` identified all 3 fault types (`OR: 0.771`, `IR: 0.699`, `Ball: 0.562`) yet missed `healthy_1750rpm` (`Ball: 0.617`):**
  Tree axis-aligned thresholds saturate gracefully rather than collapsing when `z` is large, preserving the simulated envelope peaks (`BPFO`, `BPFI`, `2×BSF`). On `healthy_1750rpm`, white Gaussian noise yields `fft_spectral_entropy = 0.882` (vs real CWRU `Normal` median `0.654`) and broadband energy at raw `BPFO = 104.6 Hz` (`z = +97.45`), shifting it out of the real `Normal` leaf.
- **Integrity choice:** Synthetic waveforms were **NOT** altered or tuned to game classifiers, and no scientific benchmark result was modified.

### 11.2 Engineering & UX Improvements (`v0.2.2`)
1. **Intermittent PNG 404 fix:** Replaced `st.pyplot(fig)` and string-path `st.image(str(path))` with immutable PNG `bytes` rendered via `io.BytesIO` (`dpi=130`, explicit `fig.clear()`) and `@st.cache_data`-cached static PNG bytes.
2. **Real CWRU Official Fetch:** Added allowlisted `Real CWRU (Official Fetch)` input mode (`8` recordings from `https://engineering.case.edu/sites/default/files/*.mat`, explicit click only, `12 MB` cap, pinned SHA-256 verified into temp cache outside Git — zero unauthorized redistribution). Live `HEAD 108.mat` returned `HTTP 200` (`2,950,416` bytes).
3. **Readable labels & dynamic disagreement explainer:** Short non-truncating sidebar labels (`len ≤ 48`), `Intended Synthetic Pattern` vs `Predicted Condition` card, dynamic `max |z|` + CWRU-median disagreement expander (also exported in JSON/Markdown reports), clear Synthetic vs Real Benchmark separation, responsive `@media (max-width: 768px)` mobile CSS, and clean Session State widget initialization.
