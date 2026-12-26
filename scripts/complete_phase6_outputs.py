"""Fast parallel completion of Phase 6 transfers, robustness variants, perturbations, abstention & figures.

Reuses the verified, already-written reports/phase6/ablation_all_results.csv,
ablation_protocol_b_summary.csv, sk_band_selections.json, and saved Protocol A bundles
in artifacts/phase6/models/{A..F}/ (recomputing only what was not yet flushed to disk).
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from bearing_fault_detection.ablation import (
    _build_base_feature_cfg,
    _evaluate_transfer_df,
    _plot_phase6_figures,
    _segment_recordings_list,
    build_cwru_fe_catalog,
    evaluate_abstention_curve,
    train_variant_models,
)
from bearing_fault_detection.config import ProjectConfig, load_config
from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.envelope import EnvelopeConfig, compute_spectral_kurtosis_profile
from bearing_fault_detection.evaluation import evaluate_trained_model
from bearing_fault_detection.logging_utils import setup_logging
from bearing_fault_detection.models import TrainedModel
from bearing_fault_detection.persistence import load_model_bundle
from bearing_fault_detection.phase6_features import (
    extract_phase6_features_table,
    feature_set_requirements,
    get_phase6_feature_columns,
)
from bearing_fault_detection.physics_features import resolve_bearing_geometry
from bearing_fault_detection.preprocessing import SignalWindow
from bearing_fault_detection.splitting import make_protocol_a_split, make_protocol_b_splits
from bearing_fault_detection.validation import validate_dataset

logger = logging.getLogger(__name__)


def _robustness_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    fset: str = payload["feature_set"]
    vname: str = payload["variant"]
    skind: str = payload["scaler_kind"]
    wkind: str = payload["weighting_kind"]
    kbest: int | None = payload["select_k_best"]
    base_cfg: ProjectConfig = payload["base_cfg"]
    p6_cfg: dict[str, Any] = payload["p6_cfg"]
    primary_windows: list[SignalWindow] = payload["primary_windows"]
    primary_rpm: dict[str, float] = payload["primary_rpm"]
    split_band_map: dict[str, tuple[float, float]] = payload["split_band_map"]

    fcfg = _build_base_feature_cfg(base_cfg)
    reqs = feature_set_requirements(fset)
    geom_de = resolve_bearing_geometry(p6_cfg["physics"]["primary_bearing_model"])
    order_bands = tuple((float(lo), float(hi)) for lo, hi in p6_cfg["physics"]["order_bands"])
    slip_frac = float(p6_cfg["physics"]["slip_fraction"])
    min_bins = float(p6_cfg["physics"]["min_tol_bins"])
    filter_order = int(p6_cfg["envelope"]["filter_order"])
    low_band = (float(p6_cfg["envelope"]["low_band_hz"][0]), float(p6_cfg["envelope"]["low_band_hz"][1]))
    use_sq = bool(p6_cfg["envelope"]["use_squared_envelope"])
    cols = get_phase6_feature_columns(fset, base_cfg=fcfg, order_bands=order_bands)
    classes = base_cfg.models.classes

    band_a = split_band_map["protocol_a_test_load_3hp"] if reqs["requires_envelope"] else (1500.0, 4500.0)
    ecfg = EnvelopeConfig(
        band_low_hz=band_a[0],
        band_high_hz=band_a[1],
        filter_order=filter_order,
        fft_window=fcfg.fft_window,
        low_band_hz=low_band,
        use_squared_envelope=use_sq,
    )
    # Note: SK selected [3500, 4500] for every split; extract per distinct band if any differs
    df_cache: dict[tuple[float, float], pd.DataFrame] = {}

    def _get_df(b: tuple[float, float]) -> pd.DataFrame:
        key = (float(b[0]), float(b[1]))
        if key not in df_cache:
            ec = EnvelopeConfig(
                band_low_hz=key[0],
                band_high_hz=key[1],
                filter_order=filter_order,
                fft_window=fcfg.fft_window,
                low_band_hz=low_band,
                use_squared_envelope=use_sq,
            )
            df_cache[key] = extract_phase6_features_table(
                primary_windows,
                feature_set=fset,
                base_cfg=fcfg,
                envelope_cfg=ec,
                rpm_by_recording=primary_rpm if reqs["requires_rpm"] else None,
                default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                slip_fraction=slip_frac,
                min_tol_bins=min_bins,
                order_bands=order_bands,
            )
        return df_cache[key]

    _ = ecfg
    df_a = _get_df(band_a)
    split_a = make_protocol_a_split(df_a, cols, test_loads_hp=(3,))
    rows: list[dict[str, Any]] = []

    tm_a = train_variant_models(
        split_a.train_df,
        cols,
        classes=classes,
        rf_param_grid=base_cfg.models.rf_param_grid,
        svm_param_grid=base_cfg.models.svm_param_grid,
        cv_folds=base_cfg.splitting.cv_folds,
        random_seed=base_cfg.project.random_seed,
        scaler_kind=skind,
        weighting_kind=wkind,
        select_k_best=kbest,
    )
    for mname in ("random_forest", "svm_rbf"):
        ev_a = evaluate_trained_model(
            tm_a[mname], split_a.train_df, split_a.test_df, split_name=split_a.name, protocol="A_recording_level", classes=classes
        )
        rows.append(
            {
                "feature_set": fset,
                "variant": vname,
                "protocol": "A_recording_level",
                "split_name": split_a.name,
                "model_name": mname,
                "win_f1_macro": ev_a.window_metrics["f1_macro"],
                "rec_f1_macro": ev_a.recording_metrics["f1_macro"],
                "normal_rec_recall": ev_a.recording_metrics["per_class"]["Normal"]["recall"],
            }
        )

    proto_b_names = [
        sp.name
        for sp in make_protocol_b_splits(
            df_a,
            cols,
            fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
            normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
            rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
        )
    ]
    for sname in proto_b_names:
        b = split_band_map[sname] if reqs["requires_envelope"] else (1500.0, 4500.0)
        df_b = _get_df(b)
        sp_b = {
            s.name: s
            for s in make_protocol_b_splits(
                df_b,
                cols,
                fault_sizes_in=base_cfg.splitting.protocol_b_fault_sizes,
                normal_test_loads_hp=base_cfg.splitting.protocol_b_normal_test_loads,
                rotate_normal_loads=base_cfg.splitting.protocol_b_rotate_normal_loads,
            )
        }[sname]
        tm_b = train_variant_models(
            sp_b.train_df,
            cols,
            classes=classes,
            rf_param_grid=base_cfg.models.rf_param_grid,
            svm_param_grid=base_cfg.models.svm_param_grid,
            cv_folds=base_cfg.splitting.cv_folds,
            random_seed=base_cfg.project.random_seed,
            scaler_kind=skind,
            weighting_kind=wkind,
            select_k_best=kbest,
        )
        for mname in ("random_forest", "svm_rbf"):
            ev_b = evaluate_trained_model(
                tm_b[mname],
                sp_b.train_df,
                sp_b.test_df,
                split_name=sp_b.name,
                protocol="B_unseen_fault_size_lofso",
                classes=classes,
                held_out_fault_diameter_in=sp_b.held_out_fault_diameter_in,
            )
            rows.append(
                {
                    "feature_set": fset,
                    "variant": vname,
                    "protocol": "B_unseen_fault_size_lofso",
                    "split_name": sp_b.name,
                    "model_name": mname,
                    "win_f1_macro": ev_b.window_metrics["f1_macro"],
                    "rec_f1_macro": ev_b.recording_metrics["f1_macro"],
                    "normal_rec_recall": ev_b.recording_metrics["per_class"]["Normal"]["recall"],
                }
            )
    return rows


def main() -> int:
    t0 = time.perf_counter()
    setup_logging(level="INFO")
    p6_cfg = yaml.safe_load(Path("configs/phase6_ablation.yaml").read_text(encoding="utf-8"))
    base_cfg = load_config(p6_cfg["base_config"])
    reports_dir = base_cfg.resolve_path(p6_cfg["paths"]["reports_dir"])
    figs_dir = reports_dir / "figures"
    art_root = base_cfg.resolve_path(p6_cfg["paths"]["artifacts_dir"]) / "models"

    comp_df = pd.read_csv(reports_dir / "ablation_all_results.csv")
    summary_b = pd.read_csv(reports_dir / "ablation_protocol_b_summary.csv")
    sk_audit = json.loads((reports_dir / "sk_band_selections.json").read_text(encoding="utf-8"))
    split_band_map = {k: (float(v["selected_band_hz"][0]), float(v["selected_band_hz"][1])) for k, v in sk_audit.items()}

    raw_dir = base_cfg.resolve_path(p6_cfg["paths"]["raw_data_dir"])
    fe_dir = base_cfg.resolve_path(p6_cfg["paths"]["fe_data_dir"])
    prim_cat = build_cwru_catalog(
        normal_fs_hz=base_cfg.dataset.normal_source_sampling_rate_hz,
        fault_fs_hz=base_cfg.dataset.fault_source_sampling_rate_hz,
        include_off_center_outer_race=False,
        include_ntn_028=True,
    )
    val_prim = validate_dataset(prim_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=True, manifests_dir=None)
    primary_windows, primary_rpm = _segment_recordings_list(val_prim.valid_recordings, base_cfg)
    rpm_approx_files = [r.recording_id for r in val_prim.valid_recordings if r.rpm_source != "mat_file"]

    off_cat = [e for e in build_cwru_catalog(include_off_center_outer_race=True, include_ntn_028=False) if e.outer_race_pos in {"@3:00", "@12:00"}]
    val_off = validate_dataset(off_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None)
    off_windows, off_rpm = _segment_recordings_list(val_off.valid_recordings, base_cfg)

    ntn_cat = [e for e in prim_cat if e.bearing_make == "NTN"]
    val_ntn = validate_dataset(ntn_cat, raw_dir, sensor_channel="DE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None)
    ntn_windows, _ = _segment_recordings_list(val_ntn.valid_recordings, base_cfg)

    fe_norm_cat, fe_fault_cat = build_cwru_fe_catalog(
        normal_fs_hz=base_cfg.dataset.normal_source_sampling_rate_hz,
        fault_fs_hz=base_cfg.dataset.fault_source_sampling_rate_hz,
    )
    val_fe_norm = validate_dataset(fe_norm_cat, raw_dir, sensor_channel="FE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None)
    val_fe_fault = validate_dataset(fe_fault_cat, fe_dir, sensor_channel="FE", target_sampling_rate_hz=12000, allow_resampling=True, require_primary_only=False, manifests_dir=None)
    fe_windows, fe_rpm = _segment_recordings_list([*val_fe_norm.valid_recordings, *val_fe_fault.valid_recordings], base_cfg)

    fcfg = _build_base_feature_cfg(base_cfg)
    geom_de = resolve_bearing_geometry(p6_cfg["physics"]["primary_bearing_model"])
    geom_fe = resolve_bearing_geometry(p6_cfg["physics"]["fan_end_bearing_model"])
    order_bands = tuple((float(lo), float(hi)) for lo, hi in p6_cfg["physics"]["order_bands"])
    slip_frac = float(p6_cfg["physics"]["slip_fraction"])
    min_bins = float(p6_cfg["physics"]["min_tol_bins"])
    filter_order = int(p6_cfg["envelope"]["filter_order"])
    low_band = (float(p6_cfg["envelope"]["low_band_hz"][0]), float(p6_cfg["envelope"]["low_band_hz"][1]))
    use_sq = bool(p6_cfg["envelope"]["use_squared_envelope"])
    classes = list(base_cfg.models.classes)
    band_a = split_band_map["protocol_a_test_load_3hp"]
    ecfg_a = EnvelopeConfig(
        band_low_hz=band_a[0], band_high_hz=band_a[1], filter_order=filter_order, fft_window=fcfg.fft_window, low_band_hz=low_band, use_squared_envelope=use_sq
    )

    # 1. Recompute transfers AND Protocol A abstention curves directly from saved verified bundles!
    transfers_map: dict[str, Any] = {}
    abstention_map: dict[str, Any] = {}
    feature_cols_map: dict[str, list[str]] = {}
    test_3hp_wins = [w for w in primary_windows if w.motor_load_hp == 3]
    thresholds = [float(t) for t in p6_cfg["ablation"]["abstention_thresholds"]]

    for fset in p6_cfg["ablation"]["feature_sets"]:
        reqs = feature_set_requirements(fset)
        cols = get_phase6_feature_columns(fset, base_cfg=fcfg, order_bands=order_bands)
        feature_cols_map[fset] = cols
        bundle_rf = load_model_bundle(art_root / fset / "random_forest_protocol_a.joblib")
        bundle_svm = load_model_bundle(art_root / fset / "svm_rbf_protocol_a.joblib")
        models = {
            "random_forest": TrainedModel("random_forest", bundle_rf.estimator, tuple(classes), tuple(cols), bundle_rf.metadata["best_params"], bundle_rf.metadata["cv_score_f1_macro"], bundle_rf.metadata["cv_folds_used"], 0.0, bundle_rf.metadata["train_samples"], bundle_rf.metadata["train_recordings"]),
            "svm_rbf": TrainedModel("svm_rbf", bundle_svm.estimator, tuple(classes), tuple(cols), bundle_svm.metadata["best_params"], bundle_svm.metadata["cv_score_f1_macro"], bundle_svm.metadata["cv_folds_used"], 0.0, bundle_svm.metadata["train_samples"], bundle_svm.metadata["train_recordings"]),
        }
        tr: dict[str, Any] = {}
        ood_probs: dict[str, dict[str, np.ndarray]] = {"random_forest": {}, "svm_rbf": {}}

        off_df = extract_phase6_features_table(
            off_windows, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a,
            rpm_by_recording=off_rpm if reqs["requires_rpm"] else None,
            default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
            slip_fraction=slip_frac, min_tol_bins=min_bins, order_bands=order_bands,
        )
        tr["off_center_outer_race"] = {}
        mask12 = off_df["outer_race_pos"].astype(str).to_numpy() == "@12:00"
        for mname, tm in models.items():
            res = _evaluate_transfer_df(tm, off_df, classes, subset_col="outer_race_pos")
            res.pop("_max_probs", None)
            tr["off_center_outer_race"][mname] = res
            ood_probs[mname]["off_center_12"] = np.asarray(tm.estimator.predict_proba(off_df.loc[mask12, cols].to_numpy(dtype=np.float64)), dtype=np.float64)

        if reqs["requires_bearing_geometry"]:
            tr["ntn_028_cross_hardware"] = {"status": "N/A_geometry_unpublished", "reason": "CWRU does not publish NTN internal bearing geometry (Z, d, D); refusing to substitute SKF 6205 multipliers."}
        elif reqs["requires_rpm"]:
            tr["ntn_028_cross_hardware"] = {"status": "N/A_rpm_missing_in_mat", "reason": "NTN .mat files (3001-3008.mat) lack embedded RPM keys; refusing to assume catalog RPM without explicit input."}
        else:
            ntn_df = extract_phase6_features_table(ntn_windows, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a)
            tr["ntn_028_cross_hardware"] = {}
            for mname, tm in models.items():
                res = _evaluate_transfer_df(tm, ntn_df, classes)
                res.pop("_max_probs", None)
                tr["ntn_028_cross_hardware"][mname] = res
                ood_probs[mname]["ntn_028"] = np.asarray(tm.estimator.predict_proba(ntn_df.loc[:, cols].to_numpy(dtype=np.float64)), dtype=np.float64)

        fe_df = extract_phase6_features_table(
            fe_windows, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a,
            rpm_by_recording=fe_rpm if reqs["requires_rpm"] else None,
            default_geometry=geom_fe if reqs["requires_bearing_geometry"] else None,
            slip_fraction=slip_frac, min_tol_bins=min_bins, order_bands=order_bands,
        )
        tr["cwru_fe_skf_6203_same_rig"] = {"note": "Same CWRU test stand, different bearing model (SKF 6203-2RS JEM, Z=8, d=0.2656, D=1.122). Untouched during tuning/selection.", "models": {}}
        for mname, tm in models.items():
            res = _evaluate_transfer_df(tm, fe_df, classes)
            res.pop("_max_probs", None)
            tr["cwru_fe_skf_6203_same_rig"]["models"][mname] = res
            ood_probs[mname]["fe_6203"] = np.asarray(tm.estimator.predict_proba(fe_df.loc[:, cols].to_numpy(dtype=np.float64)), dtype=np.float64)
        transfers_map[fset] = tr

        # Abstention evaluated on Protocol A (3 HP) ID test vs shifted/OOD sets (note: clearly labeled Protocol A ID)
        id_df = extract_phase6_features_table(
            test_3hp_wins, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a,
            rpm_by_recording=primary_rpm if reqs["requires_rpm"] else None,
            default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
            slip_fraction=slip_frac, min_tol_bins=min_bins, order_bands=order_bands,
        )
        y_id = id_df["fault_type"].astype(str).to_numpy()
        X_id = id_df.loc[:, cols].to_numpy(dtype=np.float64)
        abstention_map[fset] = {}
        for mname, tm in models.items():
            est_classes = [str(c) for c in tm.estimator.classes_]
            p_id = np.asarray(tm.estimator.predict_proba(X_id), dtype=np.float64)
            abstention_map[fset][mname] = evaluate_abstention_curve(
                y_id, p_id, est_classes, thresholds, ood_probs_map=ood_probs[mname]
            )

    logger.info("Transfers and abstention curves computed in %.1fs.", time.perf_counter() - t0)

    # 2. Amplitude & RPM perturbations across A, D, E, F (uses saved Protocol A bundles - fast ~10s!)
    amp_rows: list[dict[str, Any]] = []
    rpm_rows: list[dict[str, Any]] = []
    for fset in ("A_baseline_22", "D_baseline_plus_order_norm", "E_scale_invariant_robust", "F_combined_physics_robust"):
        reqs = feature_set_requirements(fset)
        cols = feature_cols_map[fset]
        models_p = {
            "random_forest": load_model_bundle(art_root / fset / "random_forest_protocol_a.joblib").estimator,
            "svm_rbf": load_model_bundle(art_root / fset / "svm_rbf_protocol_a.joblib").estimator,
        }
        for scale in [float(s) for s in p6_cfg["ablation"]["amplitude_scales"]]:
            swins = [
                SignalWindow(
                    recording_id=w.recording_id, filename=w.filename, source_hash=w.source_hash, window_index=w.window_index,
                    start_sample=w.start_sample, end_sample=w.end_sample, sampling_rate_hz=w.sampling_rate_hz,
                    signal=w.signal * scale, fault_type=w.fault_type, condition=w.condition,
                    fault_diameter_in=w.fault_diameter_in, motor_load_hp=w.motor_load_hp, outer_race_pos=w.outer_race_pos,
                    bearing_make=w.bearing_make, resampled_from_hz=w.resampled_from_hz,
                )
                for w in test_3hp_wins
            ]
            tdf = extract_phase6_features_table(
                swins, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a,
                rpm_by_recording=primary_rpm if reqs["requires_rpm"] else None,
                default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                slip_fraction=slip_frac, min_tol_bins=min_bins, order_bands=order_bands,
            )
            X_s = tdf.loc[:, cols].to_numpy(dtype=np.float64)
            y_s = tdf["fault_type"].astype(str).to_numpy()
            for mname, est in models_p.items():
                preds = np.asarray(est.predict(X_s), dtype=str)
                amp_rows.append({"feature_set": fset, "amplitude_scale": scale, "model_name": mname, "win_f1_macro": round(float(f1_score(y_s, preds, labels=classes, average="macro", zero_division=0)), 4)})

        if reqs["requires_rpm"]:
            for pct in [float(p) for p in p6_cfg["ablation"]["rpm_perturbations_pct"]]:
                prpm = {k: v * (1.0 + pct / 100.0) for k, v in primary_rpm.items()}
                tdf_r = extract_phase6_features_table(
                    test_3hp_wins, feature_set=fset, base_cfg=fcfg, envelope_cfg=ecfg_a,
                    rpm_by_recording=prpm, default_geometry=geom_de if reqs["requires_bearing_geometry"] else None,
                    slip_fraction=slip_frac, min_tol_bins=min_bins, order_bands=order_bands,
                )
                X_r = tdf_r.loc[:, cols].to_numpy(dtype=np.float64)
                y_r = tdf_r["fault_type"].astype(str).to_numpy()
                for mname, est in models_p.items():
                    preds = np.asarray(est.predict(X_r), dtype=str)
                    rpm_rows.append({"feature_set": fset, "rpm_perturbation_pct": pct, "model_name": mname, "win_f1_macro": round(float(f1_score(y_r, preds, labels=classes, average="macro", zero_division=0)), 4)})

    logger.info("Amplitude & RPM perturbations done at %.1fs.", time.perf_counter() - t0)

    # 3. Parallel robustness variants across A, D, E, F (reuse standard__class_bal from ablation_all_results.csv!)
    target_sets = ["A_baseline_22", "D_baseline_plus_order_norm", "E_scale_invariant_robust", "F_combined_physics_robust"]
    variant_rows: list[dict[str, Any]] = []
    for fset in target_sets:
        sub = comp_df[(comp_df["run_label"] == fset) & (comp_df["protocol"].isin(["A_recording_level", "B_unseen_fault_size_lofso"])) & (comp_df["model_name"].isin(["random_forest", "svm_rbf"]))]
        for _, r in sub.iterrows():
            variant_rows.append(
                {
                    "feature_set": fset,
                    "variant": "standard__class_bal",
                    "protocol": str(r["protocol"]),
                    "split_name": str(r["split_name"]),
                    "model_name": str(r["model_name"]),
                    "win_f1_macro": float(r["win_f1_macro"]),
                    "rec_f1_macro": float(r["rec_f1_macro"]),
                    "normal_rec_recall": float(r["normal_rec_recall"]),
                }
            )

    new_variants = [
        ("robust__class_bal", "robust", "class_balanced", None),
        ("standard__rec_bal", "standard", "recording_balanced", None),
        ("standard__select_k20", "standard", "class_balanced", 20),
    ]
    jobs = [
        {
            "feature_set": fset,
            "variant": vname,
            "scaler_kind": skind,
            "weighting_kind": wkind,
            "select_k_best": kbest,
            "base_cfg": base_cfg,
            "p6_cfg": p6_cfg,
            "primary_windows": primary_windows,
            "primary_rpm": primary_rpm,
            "split_band_map": split_band_map,
        }
        for fset in target_sets
        for vname, skind, wkind, kbest in new_variants
    ]
    logger.info("Running %d parallel robustness variant jobs across 6 workers...", len(jobs))
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_robustness_worker, j): f"{j['feature_set']}__{j['variant']}" for j in jobs}
        for fut in as_completed(futs):
            label = futs[fut]
            variant_rows.extend(fut.result())
            logger.info("Finished robustness job %s", label)

    rob_results = {
        "variant_rows": variant_rows,
        "amplitude_sensitivity": amp_rows,
        "rpm_sensitivity": rpm_rows,
    }
    pd.DataFrame(variant_rows).to_csv(reports_dir / "robustness_variants.csv", index=False)
    pd.DataFrame(amp_rows).to_csv(reports_dir / "amplitude_sensitivity.csv", index=False)
    pd.DataFrame(rpm_rows).to_csv(reports_dir / "rpm_sensitivity.csv", index=False)

    # 4. SK profile & figures
    wins_by_rec: dict[str, list[np.ndarray]] = {}
    for w in primary_windows:
        wins_by_rec.setdefault(w.recording_id, []).append(w.signal)
    train_3hp_sigs = [s for rid, lst in sorted(wins_by_rec.items()) if not rid.endswith("_3") for s in lst]
    sk_freqs_a, sk_vals_a = compute_spectral_kurtosis_profile(train_3hp_sigs, 12000, nperseg=int(p6_cfg["envelope"]["nperseg_sk"]))

    fig_paths = _plot_phase6_figures(
        figs_dir, comp_df, summary_b, transfers_map, rob_results, abstention_map,
        sk_freqs_a, sk_vals_a, band_a, val_prim.valid_recordings,
        base_cfg.dataset.target_sampling_rate_hz, base_cfg.preprocessing.window_length,
    )

    cand_b = summary_b[(summary_b["mode"] == "sk_train_only") & (summary_b["feature_set"] != "A_baseline_22") & (summary_b["model_name"].isin(["random_forest", "svm_rbf"]))]
    best_by_set = cand_b.groupby("feature_set")["win_f1_mean"].mean().sort_values(ascending=False)
    best_phys_set = str(best_by_set.index[0])

    payload_out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completion_elapsed_sec": round(time.perf_counter() - t0, 2),
        "benchmark_status": "Protocol A and B are development benchmarks (already observed in v1). CWRU 12k Fan-End SKF 6203-2RS is held out untouched during tuning/selection (same test rig, different bearing model). External rigs (NASA IMS, Paderborn) were unreachable in this environment.",
        "abstention_note": "Abstention curves in phase6_summary.json use Protocol A (3 HP) held-out windows as ID set versus shifted @12:00, NTN 0.028\" (geometry-free configs), and untouched Fan-End SKF 6203-2RS.",
        "rpm_catalog_approx_recordings_de": rpm_approx_files,
        "sk_band_selections": sk_audit,
        "feature_set_columns": feature_cols_map,
        "best_physics_set_on_protocol_b_dev_mean_rf_svm": best_phys_set,
        "protocol_b_summary": summary_b.to_dict(orient="records"),
        "transfers": transfers_map,
        "abstention_protocol_a_id_vs_ood": abstention_map,
        "robustness_summary": {
            "variant_means": pd.DataFrame(variant_rows)
            .groupby(["feature_set", "protocol", "variant", "model_name"], as_index=False)["win_f1_macro"]
            .mean()
            .round(4)
            .to_dict(orient="records"),
            "amplitude_sensitivity": amp_rows,
            "rpm_sensitivity": rpm_rows,
        },
        "figures": fig_paths,
    }
    (reports_dir / "phase6_summary.json").write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
    logger.info("Phase 6 completion finished in %.1fs -> %s", time.perf_counter() - t0, reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
