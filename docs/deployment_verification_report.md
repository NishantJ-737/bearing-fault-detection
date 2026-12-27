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
