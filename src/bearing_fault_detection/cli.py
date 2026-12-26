"""Command-line interface for the bearing fault detection pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from bearing_fault_detection.acquisition import download_catalog
from bearing_fault_detection.config import ProjectConfig, load_config
from bearing_fault_detection.cwru_catalog import build_cwru_catalog
from bearing_fault_detection.evaluation import EvaluationResult, evaluate_trained_model
from bearing_fault_detection.features import (
    FeatureConfig,
    extract_features_table,
    get_feature_columns,
)
from bearing_fault_detection.logging_utils import setup_logging
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.persistence import save_model_bundle
from bearing_fault_detection.predict import predict_recording
from bearing_fault_detection.preprocessing import segment_recording
from bearing_fault_detection.reporting import write_experiment_reports
from bearing_fault_detection.splitting import (
    DataSplit,
    make_protocol_a_split,
    make_protocol_b_splits,
    make_protocol_c_leaky_split,
    write_split_audit_manifest,
)
from bearing_fault_detection.validation import ValidationResult, validate_dataset
from bearing_fault_detection.visualization import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_example_fft_spectra,
    plot_example_waveforms,
    plot_protocol_comparison,
    plot_rf_feature_importance,
)

logger = logging.getLogger(__name__)


def _feature_config_from_project(cfg: ProjectConfig) -> FeatureConfig:
    return FeatureConfig(
        fft_window=cfg.features.fft_window,
        kurtosis_fisher=cfg.features.kurtosis_fisher,
        kurtosis_bias=cfg.features.kurtosis_bias,
        include_mean=cfg.features.include_mean,
        frequency_bands_hz=cfg.features.frequency_bands_hz,
    )


def _catalog_from_project(cfg: ProjectConfig) -> list[Any]:
    return build_cwru_catalog(
        normal_fs_hz=cfg.dataset.normal_source_sampling_rate_hz,
        fault_fs_hz=cfg.dataset.fault_source_sampling_rate_hz,
        include_off_center_outer_race=cfg.dataset.include_off_center_outer_race,
        include_ntn_028=cfg.dataset.include_ntn_028_transfer,
    )


def _extract_all_features(
    val_result: ValidationResult,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, int]:
    all_windows = []
    total_rejected = 0
    for rec in val_result.valid_recordings:
        wins, rej = segment_recording(
            rec,
            window_length=cfg.preprocessing.window_length,
            overlap=cfg.preprocessing.overlap,
            target_sampling_rate_hz=cfg.dataset.target_sampling_rate_hz,
            allow_resampling=cfg.preprocessing.allow_resampling,
            nan_policy=cfg.preprocessing.nan_policy,
            drop_dc_offset=cfg.preprocessing.drop_dc_offset,
            lowpass_cutoff_hz=cfg.preprocessing.lowpass_cutoff_hz,
        )
        all_windows.extend(wins)
        total_rejected += rej
    fcfg = _feature_config_from_project(cfg)
    feat_df = extract_features_table(all_windows, cfg=fcfg)
    return feat_df, total_rejected


def run_download(cfg: ProjectConfig, *, force: bool = False, include_non_primary: bool = True) -> dict[str, Any]:
    catalog = _catalog_from_project(cfg)
    summary = download_catalog(
        catalog,
        cfg.resolve_path(cfg.paths.raw_data_dir),
        cfg.resolve_path(cfg.paths.manifests_dir),
        timeout_sec=cfg.dataset.download_timeout_sec,
        retries=cfg.dataset.download_retries,
        force=force,
        include_non_primary=include_non_primary,
    )
    logger.info(
        "Download complete: %d/%d succeeded, %d failed.",
        summary["succeeded_count"],
        summary["requested_count"],
        summary["failed_count"],
    )
    return summary


def run_validate(cfg: ProjectConfig, *, require_primary_only: bool = True) -> ValidationResult:
    catalog = _catalog_from_project(cfg)
    result = validate_dataset(
        catalog,
        cfg.resolve_path(cfg.paths.raw_data_dir),
        sensor_channel=cfg.dataset.sensor_channel,
        target_sampling_rate_hz=cfg.dataset.target_sampling_rate_hz,
        allow_resampling=cfg.preprocessing.allow_resampling,
        require_primary_only=require_primary_only,
        manifests_dir=cfg.resolve_path(cfg.paths.manifests_dir),
    )
    logger.info(
        "Validation complete: included=%d, excluded=%d, warnings=%d",
        result.summary["included_count"],
        result.summary["excluded_count"],
        result.summary["warning_count"],
    )
    return result


def run_extract_features(cfg: ProjectConfig) -> tuple[ValidationResult, pd.DataFrame, Path]:
    val_result = run_validate(cfg, require_primary_only=True)
    if not val_result.valid_recordings:
        raise RuntimeError("No valid recordings found. Run 'download' first.")
    feat_df, total_rejected = _extract_all_features(val_result, cfg)
    proc_dir = cfg.resolve_path(cfg.paths.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_csv = proc_dir / "features.csv"
    feat_df.to_csv(out_csv, index=False)
    logger.info(
        "Extracted %d windows (%d rejected) across %d recordings → %s",
        len(feat_df),
        total_rejected,
        feat_df["recording_id"].nunique(),
        out_csv,
    )
    return val_result, feat_df, out_csv


def _evaluate_ntn_028_transfer(
    cfg: ProjectConfig,
    trained_rf: Any,
    trained_svm: Any,
    feature_cols: list[str],
) -> dict[str, Any] | None:
    """Optional cross-hardware transfer diagnostic on NTN 0.028\" (IR & Ball only)."""
    if not cfg.dataset.include_ntn_028_transfer:
        return None
    catalog = [e for e in _catalog_from_project(cfg) if e.bearing_make == "NTN"]
    if not catalog:
        return None
    val_ntn = validate_dataset(
        catalog,
        cfg.resolve_path(cfg.paths.raw_data_dir),
        sensor_channel=cfg.dataset.sensor_channel,
        target_sampling_rate_hz=cfg.dataset.target_sampling_rate_hz,
        allow_resampling=cfg.preprocessing.allow_resampling,
        require_primary_only=False,
        manifests_dir=None,
    )
    if not val_ntn.valid_recordings:
        return None
    ntn_df, _ = _extract_all_features(val_ntn, cfg)
    X_ntn = ntn_df.loc[:, feature_cols].to_numpy(dtype=float)
    y_ntn = ntn_df["fault_type"].astype(str).to_numpy()
    out: dict[str, Any] = {
        "note": "Cross-hardware transfer test: trained on SKF 0.007\"–0.021\" (depth 0.011\"), tested on NTN 0.028\" (depth 0.050\", IR & Ball only; no OR exists).",
        "recordings": sorted(ntn_df["recording_id"].unique().tolist()),
        "windows": int(len(ntn_df)),
        "models": {},
    }
    for name, trained in [("random_forest", trained_rf), ("svm_rbf", trained_svm)]:
        preds = [str(p) for p in trained.estimator.predict(X_ntn)]
        correct = sum(1 for yt, yp in zip(y_ntn, preds, strict=True) if yt == yp)
        per_class: dict[str, dict[str, Any]] = {}
        for cls in sorted(set(y_ntn.tolist())):
            idxs = [i for i, yt in enumerate(y_ntn) if yt == cls]
            c_ok = sum(1 for i in idxs if preds[i] == cls)
            vote_dist: dict[str, int] = {}
            for i in idxs:
                vote_dist[preds[i]] = vote_dist.get(preds[i], 0) + 1
            per_class[cls] = {
                "accuracy": round(c_ok / len(idxs), 4),
                "correct_windows": c_ok,
                "total_windows": len(idxs),
                "predicted_distribution": dict(sorted(vote_dist.items())),
            }
        out["models"][name] = {
            "window_accuracy": round(correct / len(y_ntn), 4),
            "per_class": per_class,
        }
    return out


def run_experiments(cfg: ProjectConfig, *, save_models: bool = True) -> dict[str, Any]:
    val_result, feat_df, _ = run_extract_features(cfg)
    fcfg = _feature_config_from_project(cfg)
    feature_cols = get_feature_columns(fcfg)

    split_a = make_protocol_a_split(
        feat_df,
        feature_cols,
        test_loads_hp=cfg.splitting.protocol_a_test_loads,
    )
    splits_b = make_protocol_b_splits(
        feat_df,
        feature_cols,
        fault_sizes_in=cfg.splitting.protocol_b_fault_sizes,
        normal_test_loads_hp=cfg.splitting.protocol_b_normal_test_loads,
        rotate_normal_loads=cfg.splitting.protocol_b_rotate_normal_loads,
    )
    split_c = make_protocol_c_leaky_split(
        feat_df,
        feature_cols,
        test_size=cfg.splitting.protocol_c_test_size,
        random_seed=cfg.project.random_seed,
    )
    all_splits: list[DataSplit] = [split_a, *splits_b, split_c]
    leakage_audit = write_split_audit_manifest(
        all_splits,
        cfg.resolve_path(cfg.paths.manifests_dir) / "split_audit.json",
    )

    all_results: list[EvaluationResult] = []
    proto_a_models = None
    models_dir = cfg.resolve_path(cfg.paths.artifacts_dir) / "models"

    for split in all_splits:
        use_group_cv = not split.leaky_diagnostic
        logger.info(
            "Training models on %s (%s) — train=%d win / %d rec, test=%d win / %d rec, group_cv=%s",
            split.name,
            split.protocol,
            len(split.train_df),
            split.train_df["recording_id"].nunique(),
            len(split.test_df),
            split.test_df["recording_id"].nunique(),
            use_group_cv,
        )
        trained_map = train_models_on_split(
            split.train_df,
            feature_cols,
            classes=cfg.models.classes,
            rf_param_grid=cfg.models.rf_param_grid,
            svm_param_grid=cfg.models.svm_param_grid,
            cv_folds=cfg.splitting.cv_folds,
            random_seed=cfg.project.random_seed,
            use_group_cv=use_group_cv,
        )
        if split.protocol == "A_recording_level":
            proto_a_models = trained_map
            if save_models:
                for mname, tmodel in trained_map.items():
                    if mname == "dummy_most_frequent":
                        continue
                    save_model_bundle(
                        tmodel,
                        cfg,
                        models_dir,
                        artifact_stem=f"{mname}_protocol_a",
                        protocol_name=split.name,
                    )

        for tmodel in trained_map.values():
            ev = evaluate_trained_model(
                tmodel,
                split.train_df,
                split.test_df,
                split_name=split.name,
                protocol=split.protocol,
                classes=cfg.models.classes,
                leaky_diagnostic=split.leaky_diagnostic,
                held_out_fault_diameter_in=split.held_out_fault_diameter_in,
            )
            all_results.append(ev)

    # Also train deployable inference models on all primary SKF recordings?
    # Keep Protocol A models as the primary audited artifacts; optionally note NTN transfer
    # using Protocol A models (strictly unseen hardware + unseen size + unseen load on 3 HP).
    extra: dict[str, Any] = {}
    if proto_a_models is not None:
        ntn_eval = _evaluate_ntn_028_transfer(
            cfg, proto_a_models["random_forest"], proto_a_models["svm_rbf"], feature_cols
        )
        if ntn_eval is not None:
            extra["ntn_028_cross_hardware_transfer"] = ntn_eval

        # Off-center Outer Race (@3:00 and @12:00) transfer diagnostic
        off_cat = [
            e
            for e in build_cwru_catalog(
                normal_fs_hz=cfg.dataset.normal_source_sampling_rate_hz,
                fault_fs_hz=cfg.dataset.fault_source_sampling_rate_hz,
                include_off_center_outer_race=True,
                include_ntn_028=False,
            )
            if e.outer_race_pos in {"@3:00", "@12:00"}
        ]
        val_off = validate_dataset(
            off_cat,
            cfg.resolve_path(cfg.paths.raw_data_dir),
            sensor_channel=cfg.dataset.sensor_channel,
            target_sampling_rate_hz=cfg.dataset.target_sampling_rate_hz,
            allow_resampling=cfg.preprocessing.allow_resampling,
            require_primary_only=False,
            manifests_dir=None,
        )
        if val_off.valid_recordings:
            off_df, _ = _extract_all_features(val_off, cfg)
            X_off = off_df.loc[:, feature_cols].to_numpy(dtype=float)
            off_summary: dict[str, Any] = {}
            for mname in ("random_forest", "svm_rbf"):
                preds_off = [str(p) for p in proto_a_models[mname].estimator.predict(X_off)]
                pos_stats: dict[str, Any] = {}
                for pos in ("@3:00", "@12:00"):
                    idxs = [i for i, pv in enumerate(off_df["outer_race_pos"].tolist()) if pv == pos]
                    if not idxs:
                        continue
                    sub_preds = [preds_off[i] for i in idxs]
                    dist: dict[str, int] = {}
                    for sp in sub_preds:
                        dist[sp] = dist.get(sp, 0) + 1
                    pos_stats[pos] = {
                        "windows": len(idxs),
                        "outer_race_recall": round(dist.get("OuterRace", 0) / len(idxs), 4),
                        "predicted_distribution": dict(sorted(dist.items())),
                    }
                off_summary[mname] = pos_stats
            extra["off_center_outer_race_transfer"] = off_summary

    # Leave-One-Load-Out sensitivity diagnostic across all 4 motor loads (0-3 HP)
    lolo_summary: list[dict[str, Any]] = []
    for load_hp in (0, 1, 2, 3):
        sp_load = make_protocol_a_split(feat_df, feature_cols, test_loads_hp=(load_hp,))
        tm_load = train_models_on_split(
            sp_load.train_df,
            feature_cols,
            classes=cfg.models.classes,
            rf_param_grid=cfg.models.rf_param_grid,
            svm_param_grid=cfg.models.svm_param_grid,
            cv_folds=cfg.splitting.cv_folds,
            random_seed=cfg.project.random_seed,
            use_group_cv=True,
        )
        row_entry: dict[str, Any] = {"held_out_load_hp": load_hp}
        for mname in ("random_forest", "svm_rbf"):
            ev_load = evaluate_trained_model(
                tm_load[mname],
                sp_load.train_df,
                sp_load.test_df,
                split_name=sp_load.name,
                protocol="A_lolo_sensitivity",
                classes=cfg.models.classes,
            )
            row_entry[mname] = {
                "win_f1_macro": ev_load.window_metrics["f1_macro"],
                "rec_f1_macro": ev_load.recording_metrics["f1_macro"],
                "normal_rec_recall": ev_load.recording_metrics["per_class"]["Normal"]["recall"],
            }
        lolo_summary.append(row_entry)
    extra["protocol_a_leave_one_load_out_sensitivity"] = lolo_summary

    reports_dir = cfg.resolve_path(cfg.paths.reports_dir)
    figs_dir = reports_dir / "figures"

    plot_class_distribution(feat_df, figs_dir / "class_distribution.png")
    plot_example_waveforms(
        val_result.valid_recordings,
        figs_dir / "example_waveforms.png",
        target_fs=cfg.dataset.target_sampling_rate_hz,
        num_samples=cfg.preprocessing.window_length,
    )
    plot_example_fft_spectra(
        val_result.valid_recordings,
        figs_dir / "example_fft_spectra.png",
        target_fs=cfg.dataset.target_sampling_rate_hz,
        window_length=cfg.preprocessing.window_length,
        fft_window=cfg.features.fft_window,
    )
    proto_a_results = [r for r in all_results if r.protocol == "A_recording_level"]
    plot_confusion_matrices(
        proto_a_results,
        figs_dir / "confusion_matrices_protocol_a_window.png",
        title="Protocol A (Recording-Level, Test Load 3 HP) — Window-Level Confusion Matrices",
        level="window",
    )
    plot_confusion_matrices(
        proto_a_results,
        figs_dir / "confusion_matrices_protocol_a_recording.png",
        title="Protocol A (Recording-Level, Test Load 3 HP) — Recording-Level Confusion Matrices",
        level="recording",
    )
    proto_b_results = [
        r
        for r in all_results
        if r.protocol == "B_unseen_fault_size_lofso" and r.model_name in {"random_forest", "svm_rbf"}
    ]
    # When Normal loads are rotated across 12 folds, plot the 3 held-out-size CMs for Normal_3
    # (labeled explicitly) while protocol_comparison.png summarizes all 12 folds with +-1 SD bars.
    proto_b_plot = [r for r in proto_b_results if r.split_name.endswith("_n3")] or proto_b_results[:6]
    plot_confusion_matrices(
        proto_b_plot,
        figs_dir / "confusion_matrices_protocol_b_window.png",
        title="Protocol B (Unseen Fault-Size LOFSO, Normal_3 fold) — Window-Level Confusion Matrices",
        level="window",
    )
    rf_a = next(
        (r for r in proto_a_results if r.model_name == "random_forest"),
        None,
    )
    if rf_a is not None:
        plot_rf_feature_importance(rf_a, figs_dir / "rf_feature_importance.png")

    plot_protocol_comparison(all_results, figs_dir / "protocol_comparison.png")

    report_paths = write_experiment_reports(
        all_results,
        reports_dir,
        dataset_summary=val_result.summary,
        leakage_audit=leakage_audit,
        config_dict=cfg.to_dict(),
        extra_experiments=extra,
    )
    logger.info("Reports written to %s", reports_dir)
    return {
        "results_count": len(all_results),
        "leakage_clean": leakage_audit["all_non_diagnostic_splits_clean"],
        "report_paths": {k: str(v) for k, v in report_paths.items()},
        "models_dir": str(models_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bearing-fd",
        description="CWRU Bearing Fault Detection pipeline CLI.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download official CWRU .mat files.")
    p_dl.add_argument("--force", action="store_true", help="Re-download existing files.")
    p_dl.add_argument(
        "--primary-only",
        action="store_true",
        help="Download only the 40 primary balanced SKF recordings.",
    )

    sub.add_parser("validate", help="Validate raw CWRU files and write manifest/report.")
    sub.add_parser("extract-features", help="Preprocess signals and export features.csv.")
    sub.add_parser("train", help="Train models on Protocol A and save verified model bundles.")
    sub.add_parser("evaluate", help="Run Protocols A, B, and C, save models, plots, and reports.")
    sub.add_parser("report", help="Alias for evaluate to regenerate full reports and figures.")
    sub.add_parser("run-all", help="Download (cached), validate, extract, train, evaluate, and report.")

    p_pred = sub.add_parser("predict", help="Predict bearing condition on a new recording.")
    p_pred.add_argument("--input", required=True, help="Path to .mat, .csv, or .npy signal file.")
    p_pred.add_argument(
        "--model",
        default="artifacts/models/random_forest_protocol_a.joblib",
        help="Path to saved model .joblib bundle.",
    )
    p_pred.add_argument(
        "--sampling-rate",
        type=int,
        default=None,
        help="Input signal sampling rate in Hz (defaults to model target_sampling_rate_hz).",
    )
    p_pred.add_argument("--sensor", default="DE", choices=["DE", "FE", "BA"], help="Sensor key for .mat files.")
    p_pred.add_argument("--csv-column", default=None, help="Column name if CSV has multiple columns.")
    p_pred.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Explicit shaft speed in RPM (required by physics/order schema_version=2 models when input lacks RPM).",
    )
    p_pred.add_argument(
        "--bearing-model",
        default=None,
        help="Verified bearing preset (e.g., SKF_6205_2RS_DE, SKF_6203_2RS_FE) for physics models.",
    )
    p_pred.add_argument(
        "--geometry-json",
        default=None,
        help="Path to JSON file containing verified bearing geometry for physics models.",
    )
    p_pred.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip SHA-256 verification (not recommended).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=args.log_level)

    try:
        cfg = load_config(args.config)
        if args.command == "download":
            summary = run_download(
                cfg,
                force=bool(args.force),
                include_non_primary=not bool(args.primary_only),
            )
            return 0 if summary["failed_count"] == 0 else 1

        if args.command == "validate":
            result = run_validate(cfg, require_primary_only=True)
            print(json.dumps(result.summary, indent=2))
            return 0

        if args.command == "extract-features":
            _, _, out_csv = run_extract_features(cfg)
            print(str(out_csv))
            return 0

        if args.command == "train":
            _, feat_df, _ = run_extract_features(cfg)
            fcfg = _feature_config_from_project(cfg)
            feature_cols = get_feature_columns(fcfg)
            split_a = make_protocol_a_split(
                feat_df, feature_cols, test_loads_hp=cfg.splitting.protocol_a_test_loads
            )
            trained = train_models_on_split(
                split_a.train_df,
                feature_cols,
                classes=cfg.models.classes,
                rf_param_grid=cfg.models.rf_param_grid,
                svm_param_grid=cfg.models.svm_param_grid,
                cv_folds=cfg.splitting.cv_folds,
                random_seed=cfg.project.random_seed,
                use_group_cv=True,
            )
            models_dir = cfg.resolve_path(cfg.paths.artifacts_dir) / "models"
            saved = []
            for mname, tmodel in trained.items():
                if mname == "dummy_most_frequent":
                    continue
                mpath, _ = save_model_bundle(
                    tmodel, cfg, models_dir, artifact_stem=f"{mname}_protocol_a", protocol_name=split_a.name
                )
                saved.append(str(mpath))
            print(json.dumps({"saved_models": saved}, indent=2))
            return 0

        if args.command in {"evaluate", "report"}:
            out = run_experiments(cfg, save_models=True)
            print(json.dumps(out, indent=2))
            return 0

        if args.command == "run-all":
            dl = run_download(cfg, force=False, include_non_primary=True)
            if dl["succeeded_count"] == 0:
                logger.error("No dataset files could be acquired.")
                return 1
            out = run_experiments(cfg, save_models=True)
            print(json.dumps(out, indent=2))
            return 0

        if args.command == "predict":
            if bool(args.skip_checksum):
                logger.warning(
                    "SHA-256 verification skipped (--skip-checksum). Only load trusted model artifacts."
                )
            pred = predict_recording(
                args.input,
                args.model,
                sampling_rate_hz=args.sampling_rate,
                sensor_channel=args.sensor,
                csv_column=args.csv_column,
                rpm=args.rpm,
                bearing_model=args.bearing_model,
                geometry_json=args.geometry_json,
                verify_checksum=not bool(args.skip_checksum),
            )
            print(json.dumps(pred.to_dict(), indent=2))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        logger.error("Command '%s' failed: %s", args.command, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
