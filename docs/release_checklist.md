# Release Checklist & GitHub Metadata (`v0.1.0`)

## Suggested GitHub Repository Metadata
- **Repository name:** `bearing-fault-detection`
- **Concise description:** `Leakage-audited classical ML benchmark for bearing fault detection on the CWRU vibration dataset, with Hilbert envelope, Spectral Kurtosis, and physics-informed ablations.`
- **Recommended topics:** `bearing-fault-detection`, `vibration-analysis`, `signal-processing`, `cwru`, `predictive-maintenance`, `scikit-learn`, `random-forest`, `svm`, `hilbert-transform`, `spectral-kurtosis`, `data-leakage`, `reproducible-research`
- **Initial release tag:** `v0.1.0`

---

## Pre-Publication Checklist

- [x] Real official CWRU data used; raw `.mat` files and pickled model binaries excluded via `.gitignore`.
- [x] Preserved v1 baseline snapshot intact under `baselines/v1_baseline/` (`configs/baseline_v1.yaml`).
- [x] Phase 6 ablation outputs, CSVs, JSON, and 7 figures stored under `reports/phase6/`.
- [x] Privacy/secrets/path scan passed on tracked files (`0` secrets, `0` resume references, local editable/absolute paths removed).
- [x] All relative Markdown links verified (`0` broken links, `0` `file://` links).
- [x] `LICENSE` (`MIT` for original code; explicit CWRU dataset exclusion & third-party notice).
- [x] `CHANGELOG.md` created for truthful initial release `0.1.0`.
- [x] `requirements-lock.txt` snapshot generated (Windows / Python 3.14.4).
- [x] `.github/workflows/ci.yml` configured (Ubuntu + Windows Python `3.12`, `pip check`, `ruff`, `mypy`, `pytest -m "not real_data"`, advisory `pip-audit` job).
- [x] `pip check`, `ruff`, `mypy`, and `99` pytest tests passed locally (`94.0%` core coverage excluding `ablation.py`, `79%` total).
- [x] Fresh-venv raw-data v1 reproduction verified (`42/42` split-model records exact match).
- [ ] **Manual / post-publish:** Push to GitHub remote only after explicit user authorization; verify remote GitHub Actions CI passes on both `ubuntu-latest` and `windows-latest` once pushed.
- [ ] **Monitor upstream:** Track `pillow` release fixing `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`).
- [ ] **Future scientific work:** Validate on an independent external multi-rig dataset (e.g., Paderborn University or NASA IMS) and evaluate physical-bearing-grouped internal CV.

---

## Exact Commands to Publish (Run Only After Reviewing & Creating GitHub Repo)

```powershell
# 1. Create an empty GitHub repository named bearing-fault-detection (no README/license)
# 2. Add the remote (replace <OWNER> with your GitHub username)
git remote add origin https://github.com/<OWNER>/bearing-fault-detection.git

# 3. Push main branch and v0.1.0 tag
git push -u origin main
git push origin v0.1.0
```
