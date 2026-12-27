# Reproducibility Guide

Step-by-step instructions to verify, smoke-test, and reproduce both the v1 baseline and Phase 6 physics-informed experiments from a clean source checkout.

---

## 1. Supported Environments & Dependency Notes

- **Declared Python requirement:** `>=3.10` (`pyproject.toml`, `ruff target-version = "py310"`).
- **Mypy target:** `python_version = "3.12"` (required because `numpy 2.5` `.pyi` stubs use 3.12+ syntax under `mypy 1.x`).
- **Historical local verification (`v0.1.0` baseline snapshot):** Windows 11 (`win32`), **Python `3.14.4`** (see [../requirements-lock.txt](../requirements-lock.txt); `99 passed`, `94.0%` core coverage, `42/42` raw-data v1 reproduction match).
- **Current remote GitHub Actions CI ([run `52067457997`](https://github.com/NishantJ-737/bearing-fault-detection/actions/runs/52067457997), commit `9ac4b2d`):**
  - `checks (ubuntu-latest, Python 3.12.16)`: **`success`** (`121 passed, 1 deselected, 3 warnings` in `49.15s`, `80%` coverage across `3,943` statements).
  - `checks (windows-latest, Python 3.12.10)`: **`success`** (`121 passed, 1 deselected, 3 warnings` in `70.72s`, `80%` coverage across `3,943` statements).
  - `dependency-audit` (`ubuntu-latest`, Python `3.12.16`, advisory): **`failure`** (exit `1`) — sole finding is unpatched transitive `pillow 13.0.0` `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`).
- **Not executed (locally or in CI):** macOS and Python `3.10`, `3.11`, `3.13` (plus Linux and Python `3.12` locally).

---

## 2. Clean-Checkout Installation

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m pip check
```

### Linux / macOS (Bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m pip check
```

To mirror exact verified package versions on Windows / Python 3.14.4:
```powershell
pip install -r requirements-lock.txt
pip install --no-deps -e .
```
*(Security note: `pillow==13.0.0` carries transitive advisory `CVE-2026-137940` with `fix_versions: []`; `PIL.ImageMath` is never called by this project. See [final_verification_report.md](final_verification_report.md).)*

---

## 3. Fast Smoke-Test Workflow (No Dataset Download Required)

Verifies package installation, CLI entry point, math correctness, leakage prevention, audit regressions, and artifact contracts using synthetic analytical signals:

```powershell
bearing-fd --help
ruff check src tests scripts
mypy src
pytest -m "not real_data" --cov=bearing_fault_detection --cov-report=term-missing
```

---

## 4. Dataset Download & Integrity Verification

Raw CWRU `.mat` files are excluded from Git and downloaded directly from `https://engineering.case.edu/bearingdatacenter`:

```powershell
bearing-fd download   # Downloads 64 official Drive-End .mat files into data/raw/ with SHA-256 manifest
bearing-fd validate   # Checks integrity, duplicates, NaN/Inf, labels, and writes data/manifests/
```

Expected counts for the Drive-End catalog:
- `64` requested / downloaded `.mat` files (`data/manifests/download_manifest.json`)
- `40` included primary SKF recordings (`4 Normal`, `12 InnerRace`, `12 Ball`, `12 OuterRace @6:00`)
- `24` excluded recordings (`16` off-center OR + `8` NTN `0.028"`)

*(Optional Phase 6 untouched Fan-End evaluation: `30` `SKF 6203-2RS` `.mat` files `270–297, 313, 315.mat` go into `data/raw_fe/`, documented in `data/manifests/fe_download_manifest.json`.)*

Once downloaded, run the real-data smoke test:
```powershell
pytest -m real_data
```

---

## 5. Full Experiment Reproduction

### A. Reproduce the Preserved v1 Baseline (Matched `5 kHz` LP, 22 Features)
```powershell
bearing-fd --config configs/baseline_v1.yaml evaluate
```
Compare output metrics in `reports/experiment_summary.json` (ignoring naturally variable timing fields like `train_time_sec`, `infer_time_sec`, and `generated_at_utc`) against [../baselines/v1_baseline/reports/experiment_summary.json](../baselines/v1_baseline/reports/experiment_summary.json). Expected: `42/42` split-model records identical (`metric_mismatches = 0`).

### B. Reproduce Phase 6 Physics-Informed Ablations (`A–F` + Robustness Suite)
```powershell
python scripts/run_phase6_ablation.py --config configs/phase6_ablation.yaml --workers 6
```
Outputs are written strictly to `reports/phase6/` and `artifacts/phase6/` so `baselines/v1_baseline/` and `reports/` remain untouched.
*(Note on Spectral Kurtosis default: archived `reports/phase6/` used `pooling="pooled"`, selecting `[3500, 4500] Hz`. Following the final audit, `envelope.py` defaults to `pooling="per_window_mean"` to avoid cross-class stationary mixture bias; pass `pooling="pooled"` explicitly to reproduce the exact archived band selection.)*

### C. Verify Saved Model Inference Contract
```powershell
bearing-fd predict --input data/raw/108.mat --model artifacts/models/svm_rbf_protocol_a.joblib --sampling-rate 12000
bearing-fd predict --input data/raw/100.mat --model artifacts/models/random_forest_protocol_a.joblib --sampling-rate 48000
bearing-fd predict --input data/raw/108.mat --model artifacts/phase6/models/C_baseline_plus_physics_freq/svm_rbf_protocol_a.joblib --sampling-rate 12000 --bearing-model SKF_6205_2RS_DE
```
