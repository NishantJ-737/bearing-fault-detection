# Streamlit Community Cloud Deployment Guide

Deployment target: **`https://github.com/NishantJ-737/bearing-fault-detection`** (branch `main`, entry point **`app.py`**, release **`v0.2.2`**).

> **Experimental Prototype Notice:** This dashboard is a laboratory research demonstration trained on single-rig CWRU data. It is **NOT an industrial safety or condition-monitoring system**.

---

## 1. Prerequisites & Runtime Contract

| Setting | Required Value | Why |
|---|---|---|
| **Python version** | **`3.12`** (`.python-version` committed; **must also select `3.12` in Streamlit Cloud Advanced Settings**) | `scikit-learn==1.10.0`, `numpy>=2.0`, and `scipy>=1.14` wheels on PyPI declare `requires_python >= 3.12`. |
| **Main file path** | `app.py` | Root entrypoint using OO Matplotlib `Figure` (thread-safe) and `load_deployment_models(require_manifest=True)`. |
| **Dependency file** | `requirements.txt` | Installs cloud runtime deps + `scikit-learn==1.10.0` + `joblib==1.6.0` + **`-e .`** (registers `src/` layout). |
| **Server config** | `.streamlit/config.toml` | `headless = true`, `maxUploadSize = 25` MB, `enableXsrfProtection = true`, `gatherUsageStats = false`. |
| **Model artifacts** | `deploy/models/` + `deploy/model_manifest.json` | 5 verified bundles (`1.19 MB` total), pinned by full SHA-256 + byte sizes (no external download dependency). |
| **Raw CWRU `.mat` data** | **Excluded from Git** | CWRU publishes no formal redistribution license; cloud uses clearly labeled **Synthetic Demo** signals + user uploads. |

---

## 2. Exact Pinned Model Collection (`deploy/model_manifest.json`)

| Manifest ID | Feature Set | Schema | Model | Size (`.joblib` + `.meta.json`) | Extra Inputs Required |
|---|---|---:|---|---:|---|
| `v1_baseline_rf` | `A_baseline_22` (22) | v1 | `random_forest` | `310,554 B` + `1,933 B` | None |
| `v1_baseline_svm` | `A_baseline_22` (22) | v1 | `svm_rbf` | `100,528 B` + `1,918 B` | None |
| `phase6_d_rf` | `D_baseline_plus_order_norm` (33) | v2 | `random_forest` | `230,941 B` + `2,998 B` | RPM |
| `phase6_e_rf` | `E_scale_invariant_robust` (53) | v2 | `random_forest` | `326,694 B` + `3,648 B` | RPM + Geometry |
| `phase6_e_svm` | `E_scale_invariant_robust` (53) | v2 | `svm_rbf` | `263,687 B` + `3,633 B` | RPM + Geometry |

- **Total size:** `1,246,534` bytes (**`1.19 MB`**).
- **Zero retraining:** Copied verbatim from existing verified training runs; `.meta.json` normalized to LF per `.gitattributes`.
- **Integrity model:** `demo_service.load_deployment_models()` and `_run_analysis_on_recording()` verify **both** `.joblib` and `.meta.json` SHA-256 digests and byte lengths against `deploy/model_manifest.json` immediately before `joblib.load()`. Replacing *both* `.joblib` and `.meta.json` is still blocked; unpinned files dropped into `deploy/models/` are ignored; user-uploaded model/pickle binaries are rejected unconditionally.

---

## 3. Step-by-Step Deployment to Streamlit Community Cloud

### Step 1 — Create GitHub Repository & Push (Manual User Step)
Create an empty public (or private) repository named **`bearing-fault-detection`** under **`https://github.com/NishantJ-737`**, then push `main` and the new `v0.2.0` tag (**do not force-push or move `v0.1.0`**):

```powershell
git remote add origin https://github.com/NishantJ-737/bearing-fault-detection.git
git push -u origin main
git push origin v0.1.0 v0.2.0 v0.2.1 v0.2.2
```

### Step 2 — Deploy on Streamlit Community Cloud
1. Go to `https://share.streamlit.io` and sign in with GitHub (`NishantJ-737`).
2. Click **Create app** → **Yup, I have an app**.
3. Fill in:
   - **Repository:** `NishantJ-737/bearing-fault-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings…**:
   - **Python version:** Select **`3.12`** (critical for `scikit-learn==1.10.0`!).
   - **Secrets:** Leave empty (this app requires **zero** API keys or credentials).
5. Click **Deploy!** and wait for `uv pip install -r requirements.txt` to complete.

### Step 3 — Post-Deploy Smoke Checks
1. Confirm the disclaimer banner and **all 5 `[pinned]` model bundles** appear in the sidebar (zero integrity warnings).
2. Confirm **`Synthetic Demo`** appears by default with explicit **`NOT real CWRU`** warning banners.
3. Run `synthetic_inner_race_bpfi` with **`phase6_e_rf`** and check Tab 1 metrics, Tab 2 Hilbert envelope peak (`BPFI ≈ 157.9 Hz`), and JSON/Markdown downloads (`"is_synthetic_input": true`).
4. Confirm Tab 3 displays both committed benchmark CSV tables and all 4 comparison PNGs.
5. Change the selected model and verify stale predictions clear immediately (`"Inputs or model changed"`).
6. Test uploading a valid `.csv` (`signal` column, `≥ 2048` samples) and confirm `.pkl` upload is blocked cleanly by extension filtering.

---

## 4. Security & Resource Guardrails

- **Artifact pinning:** Only bundles matching `deploy/model_manifest.json` (`model_sha256`, `meta_sha256`, `model_bytes`, `meta_bytes`, and strict `deploy/models/` containment) are deserialized.
- **Upload restrictions:** `.mat`, `.csv`, `.npy` only; max **`25 MB`**; `.pkl/.pickle/.joblib/.pt/.pth/.h5/.onnx` unconditionally rejected.
- **Decompression / memory caps:**
  - `.mat` v5 `miCOMPRESSED` streams bounded to **`128 MB`** expanded bytes (`zlib.decompressobj`) before `scipy.io.loadmat()`.
  - MAT v7.3 (HDF5) rejected with clear format message.
  - `.npy` header inspected without allocation; object-dtype `.npy` refused.
  - Max **`1,000,000` samples** and **`50` CSV columns** per upload.
- **Privacy & concurrency:** Uploaded files run inside isolated `tempfile.TemporaryDirectory()` blocks, are never logged or saved to persistent storage, and are never used for training. Plots use Matplotlib's OO `Figure` API (no global `pyplot` state).
- **Known dependency advisory:** `Pillow 13.0.0` (transitive dependency of `matplotlib`) carries `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`; OSV `modified 2026-12-22`, `last_affected: 13.0.0`; NVD CVSS 4.0 `5.7 MEDIUM`, local vector `AV:L`, `Awaiting Analysis`). Fix target `13.1.0` was not yet published on PyPI as of `2026-12-27`. Not exploitable via the `.mat/.csv/.npy` upload path (`PIL.ImageMath` unused).

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: bearing_fault_detection` | `-e .` missing or custom requirements override | Ensure root `requirements.txt` includes `-e .` and redeploy/reboot app. |
| `scikit-learn==1.10.0` / `numpy` install fails | Wrong Python version (e.g., `3.10` or `3.11`) | Recreate app with **Advanced settings → Python version `3.12`**. |
| `Pinned SHA-256 mismatch` | Line-ending mangling or modified artifact | Check `.gitattributes` keeps `*.joblib binary` and `*.json text eol=lf`; restore files from Git commit. |
| App stuck on old model outputs | Browser/Streamlit Cloud cached old revision | Click **Manage app → Reboot app** or verify GitHub branch points to `main`. |
| `MATLAB v7.3 (HDF5) .mat files are not supported` | Uploaded `.mat` saved with `-v7.3` | Re-export as MATLAB v5 (`save(..., '-v6')`), CSV, or `.npy`. |
| Local dev wants all 14 `artifacts/` models | Public `app.py` enforces `deploy/model_manifest.json` | Use CLI (`bearing-fd predict`) for unpinned local models, or update `deploy/model_manifest.json` deliberately. |

---

## 6. Updating Models or Rolling Back

- **Rollback on Streamlit Cloud:**
  1. In GitHub / local Git, revert to the previous known-good commit (e.g., `git checkout <commit> -- .` or deploy tag `v0.1.0` if reverting to CLI-only release — note `v0.1.0` precedes `app.py`).
  2. Push the rollback branch/commit (never force-push `v0.1.0`!) and click **Reboot app** in Streamlit Cloud.
- **Replacing pinned models intentionally:**
  1. Train and verify under new artifacts, checking `scikit-learn` & `joblib` compatibility with `requirements.txt`.
  2. Copy `.joblib` + LF-normalized `.meta.json` into `deploy/models/`.
  3. Recompute exact `model_sha256`, `meta_sha256`, `model_bytes`, and `meta_bytes` in `deploy/model_manifest.json`.
  4. Run `pytest tests/test_deployment_hardening.py` and clean-checkout verification before pushing.
