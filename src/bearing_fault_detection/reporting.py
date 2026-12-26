"""Structured JSON, CSV, and Markdown experiment report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from bearing_fault_detection.evaluation import EvaluationResult


def build_comparison_dataframe(results: list[EvaluationResult]) -> pd.DataFrame:
    """Flatten EvaluationResult entries into a tidy comparison table."""
    rows: list[dict[str, Any]] = []
    for r in results:
        rows.append(
            {
                "protocol": r.protocol,
                "split_name": r.split_name,
                "leaky_diagnostic": r.leaky_diagnostic,
                "held_out_fault_diameter_in": r.held_out_fault_diameter_in,
                "model_name": r.model_name,
                "cv_f1_macro": round(r.cv_score_f1_macro, 4) if r.cv_score_f1_macro is not None else None,
                "train_acc": round(r.train_accuracy, 4),
                "train_f1_macro": round(r.train_macro_f1, 4),
                "win_acc": r.window_metrics["accuracy"],
                "win_bal_acc": r.window_metrics["balanced_accuracy"],
                "win_prec_macro": r.window_metrics["precision_macro"],
                "win_rec_macro": r.window_metrics["recall_macro"],
                "win_f1_macro": r.window_metrics["f1_macro"],
                "rec_acc": r.recording_metrics["accuracy"],
                "rec_acc_wilson_95_ci": str(r.recording_metrics.get("accuracy_wilson_95_ci", "")),
                "rec_bal_acc": r.recording_metrics["balanced_accuracy"],
                "rec_f1_macro": r.recording_metrics["f1_macro"],
                "normal_rec_recall": r.recording_metrics["per_class"].get("Normal", {}).get("recall"),
                "train_time_sec": round(r.train_time_sec, 4),
                "infer_time_sec": round(r.inference_time_sec, 4),
                "misclassified_rec_count": len(r.misclassified_recordings),
                "test_windows": r.window_metrics["support"],
                "test_recordings": r.recording_metrics["support"],
            }
        )
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-Flavored Markdown table without tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = ["—" if pd.isna(v) else str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_experiment_reports(
    results: list[EvaluationResult],
    reports_dir: Path,
    *,
    dataset_summary: dict[str, Any] | None = None,
    leakage_audit: dict[str, Any] | None = None,
    config_dict: dict[str, Any] | None = None,
    extra_experiments: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write JSON, CSV, and human-readable Markdown experimental reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    comp_df = build_comparison_dataframe(results)

    csv_path = reports_dir / "model_comparison.csv"
    comp_df.to_csv(csv_path, index=False)

    unseen_df = comp_df.loc[comp_df["protocol"] == "B_unseen_fault_size_lofso"].copy()
    unseen_csv = reports_dir / "unseen_fault_size_results.csv"
    unseen_df.to_csv(unseen_csv, index=False)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config_dict,
        "dataset_summary": dataset_summary,
        "leakage_audit_summary": (
            {
                "split_count": leakage_audit.get("split_count"),
                "all_non_diagnostic_splits_clean": leakage_audit.get("all_non_diagnostic_splits_clean"),
            }
            if leakage_audit
            else None
        ),
        "results": [r.to_dict() for r in results],
        "extra_experiments": extra_experiments or {},
    }
    json_path = reports_dir / "experiment_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build readable Markdown summary
    md_lines: list[str] = [
        "# Experimental Report — Bearing Fault Detection (CWRU)",
        "",
        f"Generated: `{payload['generated_at_utc']}`",
        "",
        "> **Methodological Notice:** Protocol C (`C_naive_random_leaky_contrast`) splits windows from the same recordings across train and test and is included **strictly as a diagnostic baseline** to measure leakage inflation. Do not cite Protocol C as evidence of generalization.",
        "",
    ]
    if dataset_summary:
        md_lines.extend(
            [
                "## 1. Dataset Summary",
                f"- Included recordings: **{dataset_summary.get('included_count')}**",
                f"- Excluded recordings: **{dataset_summary.get('excluded_count')}** (`{dataset_summary.get('exclusion_categories')}`)",
                f"- Class recording counts: `{dataset_summary.get('class_recording_counts')}`",
                f"- Recording imbalance ratio: `{dataset_summary.get('recording_imbalance_ratio')}:1`",
                "",
            ]
        )
    if leakage_audit:
        md_lines.extend(
            [
                "## 2. Leakage Verification",
                f"- Total splits audited: **{leakage_audit.get('split_count')}**",
                f"- All non-diagnostic splits clean (zero recording ID overlap, zero signal hash overlap, zero held-out diameter in train): **{leakage_audit.get('all_non_diagnostic_splits_clean')}**",
                "",
            ]
        )

    compact_cols = [
        "split_name",
        "model_name",
        "cv_f1_macro",
        "train_f1_macro",
        "win_acc",
        "win_bal_acc",
        "win_f1_macro",
        "rec_acc",
        "rec_acc_wilson_95_ci",
        "rec_f1_macro",
        "normal_rec_recall",
        "misclassified_rec_count",
        "train_time_sec",
    ]
    md_lines.extend(
        [
            "## 3. Model Comparison (All Protocols)",
            "",
            _df_to_markdown(comp_df.loc[:, compact_cols]),
            "",
        ]
    )

    if not unseen_df.empty:
        agg_b = (
            unseen_df.groupby("model_name")
            .agg(
                folds=("win_f1_macro", "count"),
                win_f1_mean=("win_f1_macro", "mean"),
                win_f1_std=("win_f1_macro", "std"),
                win_f1_min=("win_f1_macro", "min"),
                win_f1_max=("win_f1_macro", "max"),
                win_bal_mean=("win_bal_acc", "mean"),
                rec_f1_mean=("rec_f1_macro", "mean"),
                normal_rec_recall_mean=("normal_rec_recall", "mean"),
            )
            .round(4)
            .reset_index()
        )
        md_lines.extend(
            [
                "## 4. Unseen Fault-Size (Protocol B LOFSO) Summary Across All Folds",
                "",
                _df_to_markdown(agg_b),
                "",
            ]
        )

    if extra_experiments:
        md_lines.extend(["## 5. Additional Diagnostic Experiments", ""])
        for name, data in extra_experiments.items():
            md_lines.append(f"### {name}")
            md_lines.append("```json")
            md_lines.append(json.dumps(data, indent=2))
            md_lines.append("```")
            md_lines.append("")

    # Error analysis section
    md_lines.extend(["## 6. Misclassified Recordings (Protocols A & B)", ""])
    any_err = False
    for r in results:
        if r.leaky_diagnostic or r.model_name == "dummy_most_frequent":
            continue
        if r.misclassified_recordings:
            any_err = True
            md_lines.append(f"### `{r.split_name}` — `{r.model_name}`")
            for m in r.misclassified_recordings:
                md_lines.append(
                    f"- `{m['recording_id']}` (true=`{m['true_label']}`, pred=`{m['predicted_label']}`, "
                    f"diam=`{m['fault_diameter_in']}`, load=`{m['motor_load_hp']} HP`, "
                    f"votes=`{m['window_vote_counts']}`)"
                )
            md_lines.append("")
    if not any_err:
        md_lines.append("No recording-level misclassifications for RF or SVM across Protocols A & B.")
        md_lines.append("")

    md_lines.extend(
        [
            "## 7. Key Limitations",
            "- All recordings come from a single CWRU laboratory test rig; laboratory accuracy does not prove industrial deployment reliability.",
            "- Only 4 Normal baseline `.mat` files exist (one per load 0–3 HP), so each held-out Normal test set contains only 1 recording.",
            "- Outer-race off-center files (`@3:00`, `@12:00`) are absent for `0.014\"`, so the primary balanced subset uses centered `@6:00` outer-race recordings.",
            "- `0.028\"` recordings use NTN equivalent bearings (0.050\" depth) rather than SKF (0.011\" depth) and lack Outer Race faults.",
        ]
    )

    md_path = reports_dir / "experiment_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "model_comparison_csv": csv_path,
        "unseen_fault_size_csv": unseen_csv,
        "experiment_summary_json": json_path,
        "experiment_report_md": md_path,
    }
