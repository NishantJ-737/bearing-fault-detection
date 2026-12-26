"""Tests for evaluation metrics (including non-zero-based indices), plots, and reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bearing_fault_detection.evaluation import evaluate_trained_model
from bearing_fault_detection.features import get_feature_columns
from bearing_fault_detection.models import train_models_on_split
from bearing_fault_detection.reporting import write_experiment_reports
from bearing_fault_detection.splitting import make_protocol_a_split, make_protocol_b_splits
from bearing_fault_detection.visualization import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_example_fft_spectra,
    plot_example_waveforms,
    plot_protocol_comparison,
    plot_rf_feature_importance,
)
from tests.conftest import make_recording


def test_evaluation_handles_non_contiguous_test_index_and_reports(
    synthetic_feature_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cols = get_feature_columns()
    split_a = make_protocol_a_split(synthetic_feature_df, cols, test_loads_hp=(3,))
    splits_b = make_protocol_b_splits(synthetic_feature_df, cols, normal_test_loads_hp=(3,))

    trained_a = train_models_on_split(
        split_a.train_df,
        cols,
        rf_param_grid={"n_estimators": [20]},
        svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
        cv_folds=2,
        random_seed=42,
    )

    # Regression check: non-0..N-1 DataFrame index must not crash or mis-index y_pred
    shifted_test = split_a.test_df.copy()
    shifted_test.index = shifted_test.index + 5000

    results = []
    for tm in trained_a.values():
        results.append(
            evaluate_trained_model(
                tm,
                split_a.train_df,
                shifted_test,
                split_name=split_a.name,
                protocol=split_a.protocol,
            )
        )
    for sb in splits_b:
        tm_b = train_models_on_split(
            sb.train_df,
            cols,
            rf_param_grid={"n_estimators": [15]},
            svm_param_grid={"C": [1.0], "gamma": ["scale"], "kernel": ["rbf"]},
            cv_folds=2,
            random_seed=42,
        )
        for tm in tm_b.values():
            results.append(
                evaluate_trained_model(
                    tm,
                    sb.train_df,
                    sb.test_df,
                    split_name=sb.name,
                    protocol=sb.protocol,
                    held_out_fault_diameter_in=sb.held_out_fault_diameter_in,
                )
            )

    rf_res = next(r for r in results if r.protocol == "A_recording_level" and r.model_name == "random_forest")
    assert rf_res.feature_importances is not None
    assert rf_res.recording_majority_vote_metrics is not None
    assert "recording_majority_vote_metrics" in rf_res.to_dict()
    assert 0.0 <= rf_res.window_metrics["f1_macro"] <= 1.0
    assert rf_res.recording_metrics["support"] == shifted_test["recording_id"].nunique()

    reports = write_experiment_reports(
        results,
        tmp_path / "reports",
        dataset_summary={"included_count": 40, "excluded_count": 0},
        leakage_audit={"split_count": 4, "all_non_diagnostic_splits_clean": True},
    )
    for path in reports.values():
        assert path.exists() and path.stat().st_size > 0

    recs = [
        make_recording("Normal_0", "Normal", fault_diameter_in=None, motor_load_hp=0, seed=1),
        make_recording("IR007_0", "InnerRace", fault_diameter_in=0.007, motor_load_hp=0, seed=2),
        make_recording("B007_0", "Ball", fault_diameter_in=0.007, motor_load_hp=0, seed=3),
        make_recording("OR007@6_0", "OuterRace", fault_diameter_in=0.007, motor_load_hp=0, seed=4),
    ]
    figs = tmp_path / "figs"
    assert plot_class_distribution(synthetic_feature_df, figs / "dist.png").exists()
    assert plot_example_waveforms(recs, figs / "wave.png", num_samples=1024).exists()
    assert plot_example_fft_spectra(recs, figs / "fft.png", window_length=1024).exists()
    assert plot_confusion_matrices(results[:3], figs / "cm.png", title="CM").exists()
    assert plot_rf_feature_importance(rf_res, figs / "imp.png") is not None
    assert plot_protocol_comparison(results, figs / "comp.png").exists()
