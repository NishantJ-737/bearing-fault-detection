"""Matplotlib visualizations for signals, datasets, and evaluation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bearing_fault_detection.cwru_catalog import SKF_6205_DEFECT_MULTIPLIERS
from bearing_fault_detection.data_loader import RawRecording
from bearing_fault_detection.evaluation import EvaluationResult
from bearing_fault_detection.features import compute_single_sided_spectrum
from bearing_fault_detection.preprocessing import resample_signal

CLASS_ORDER = ["Normal", "InnerRace", "Ball", "OuterRace"]
CLASS_COLORS = {
    "Normal": "#2e7d32",
    "InnerRace": "#c62828",
    "Ball": "#1565c0",
    "OuterRace": "#ef6c00",
}


def plot_class_distribution(feature_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot recording-level and window-level counts per fault class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rec_counts = (
        feature_df.groupby("fault_type")["recording_id"].nunique().reindex(CLASS_ORDER, fill_value=0)
    )
    win_counts = feature_df["fault_type"].value_counts().reindex(CLASS_ORDER, fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = [CLASS_COLORS[c] for c in CLASS_ORDER]

    axes[0].bar(CLASS_ORDER, rec_counts.values, color=colors, edgecolor="#222", linewidth=0.7)
    axes[0].set_title("Recordings per Class (Primary SKF Subset)")
    axes[0].set_ylabel("Number of .mat Recordings")
    for idx, val in enumerate(rec_counts.values):
        axes[0].text(idx, val + 0.25, str(int(val)), ha="center", va="bottom", fontsize=9)

    axes[1].bar(CLASS_ORDER, win_counts.values, color=colors, edgecolor="#222", linewidth=0.7)
    axes[1].set_title("Extracted Windows per Class")
    axes[1].set_ylabel("Number of Windows")
    for idx, val in enumerate(win_counts.values):
        axes[1].text(idx, val + max(1, val * 0.02), str(int(val)), ha="center", va="bottom", fontsize=9)

    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _pick_representative_recordings(
    recordings: list[RawRecording],
    *,
    target_load_hp: int = 0,
    target_diameter_in: float = 0.007,
) -> dict[str, RawRecording]:
    chosen: dict[str, RawRecording] = {}
    for cls in CLASS_ORDER:
        matches = [
            r
            for r in recordings
            if r.fault_type == cls
            and r.motor_load_hp == target_load_hp
            and (cls == "Normal" or (r.fault_diameter_in is not None and abs(r.fault_diameter_in - target_diameter_in) < 1e-6))
        ]
        if not matches:
            matches = [r for r in recordings if r.fault_type == cls]
        if matches:
            chosen[cls] = matches[0]
    return chosen


def plot_example_waveforms(
    recordings: list[RawRecording],
    output_path: Path,
    *,
    target_fs: int = 12000,
    num_samples: int = 2048,
) -> Path:
    """Plot representative time-domain vibration waveforms for each class at target_fs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reps = _pick_representative_recordings(recordings)
    fig, axes = plt.subplots(len(reps), 1, figsize=(10.5, 2.2 * max(1, len(reps))), sharex=True)
    if len(reps) == 1:
        axes = [axes]

    for ax, cls in zip(axes, reps.keys(), strict=True):
        rec = reps[cls]
        sig = (
            resample_signal(rec.signal, rec.sampling_rate_hz, target_fs)
            if rec.sampling_rate_hz != target_fs
            else rec.signal
        )
        segment = sig[: min(num_samples, sig.size)]
        segment = segment - float(np.mean(segment))
        t_ms = (np.arange(segment.size) / float(target_fs)) * 1000.0
        ax.plot(t_ms, segment, linewidth=0.8, color=CLASS_COLORS.get(cls, "#333"))
        title = f"{cls} — {rec.recording_id} ({rec.filename}, {target_fs} Hz)"
        if rec.fault_diameter_in is not None:
            title += f", fault={rec.fault_diameter_in:.3f}\""
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Accel (g)")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Representative CWRU Drive-End Vibration Waveforms (DC-removed)", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_example_fft_spectra(
    recordings: list[RawRecording],
    output_path: Path,
    *,
    target_fs: int = 12000,
    window_length: int = 2048,
    fft_window: str = "hann",
) -> Path:
    """Plot Hann-windowed single-sided FFT amplitude spectra for each class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reps = _pick_representative_recordings(recordings)
    fig, axes = plt.subplots(len(reps), 1, figsize=(10.5, 2.3 * max(1, len(reps))), sharex=True)
    if len(reps) == 1:
        axes = [axes]

    for ax, cls in zip(axes, reps.keys(), strict=True):
        rec = reps[cls]
        sig = (
            resample_signal(rec.signal, rec.sampling_rate_hz, target_fs)
            if rec.sampling_rate_hz != target_fs
            else rec.signal
        )
        segment = sig[: min(window_length, sig.size)]
        freqs, amp, _ = compute_single_sided_spectrum(
            segment, target_fs, fft_window=fft_window, remove_mean=True
        )
        ax.plot(freqs[1:], amp[1:], linewidth=0.8, color=CLASS_COLORS.get(cls, "#333"))
        ax.set_ylabel("Amplitude (g)")
        ax.set_title(f"{cls} — {rec.recording_id} (Hann FFT, Δf={target_fs/len(segment):.2f} Hz)", fontsize=10)
        if rec.rpm is not None:
            fr = rec.rpm / 60.0
            if cls == "InnerRace":
                f_def = SKF_6205_DEFECT_MULTIPLIERS["BPFI"] * fr
                ax.axvline(f_def, color="black", linestyle="--", linewidth=0.9, label=f"BPFI ≈ {f_def:.1f} Hz")
                ax.legend(loc="upper right", fontsize=8)
            elif cls == "OuterRace":
                f_def = SKF_6205_DEFECT_MULTIPLIERS["BPFO"] * fr
                ax.axvline(f_def, color="black", linestyle="--", linewidth=0.9, label=f"BPFO ≈ {f_def:.1f} Hz")
                ax.legend(loc="upper right", fontsize=8)
            elif cls == "Ball":
                f_def = SKF_6205_DEFECT_MULTIPLIERS["2xBSF"] * fr
                ax.axvline(f_def, color="black", linestyle="--", linewidth=0.9, label=f"2×BSF ≈ {f_def:.1f} Hz")
                ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Frequency (Hz)")
    axes[-1].set_xlim(0, target_fs / 2.0)
    fig.suptitle("Representative Single-Sided FFT Spectra (0–Nyquist)", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _draw_cm(ax: plt.Axes, matrix: list[list[int]], classes: list[str], title: str) -> None:
    arr = np.asarray(matrix, dtype=int)
    im = ax.imshow(arr, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9.5)
    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_confusion_matrices(
    results: list[EvaluationResult],
    output_path: Path,
    *,
    title: str,
    level: str = "window",
) -> Path:
    """Render side-by-side confusion matrices for a list of EvaluationResult items."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(results)
    cols = min(3, max(1, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, res in zip(axes_flat, results, strict=False):
        mat = res.confusion_matrix_window if level == "window" else res.confusion_matrix_recording
        metric = res.window_metrics["f1_macro"] if level == "window" else res.recording_metrics["f1_macro"]
        sub_title = f"{res.split_name}\n{res.model_name} (F1={metric:.3f})"
        _draw_cm(ax, mat, res.classes, sub_title)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_rf_feature_importance(
    result: EvaluationResult,
    output_path: Path,
    *,
    top_n: int = 18,
) -> Path | None:
    """Render horizontal bar chart of Random Forest feature importances."""
    if not result.feature_importances:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(result.feature_importances.items())[:top_n][::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8.8, max(4.2, 0.32 * len(items))))
    ax.barh(names, vals, color="#37474f", edgecolor="#1c262b", linewidth=0.5)
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
    ax.set_title(f"Random Forest Feature Importances — {result.split_name}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_protocol_comparison(
    all_results: list[EvaluationResult],
    output_path: Path,
) -> Path:
    """Compare Protocol C (leaky), Protocol A (recording-level), and Protocol B (unseen sizes)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = ["dummy_most_frequent", "random_forest", "svm_rbf"]
    labels = ["Proto C\n(Leaky Random)", "Proto A\n(Rec-Level, 3 HP)"]

    # Include each Protocol B held-out size explicitly
    b_sizes = sorted(
        {
            r.held_out_fault_diameter_in
            for r in all_results
            if r.protocol == "B_unseen_fault_size_lofso" and r.held_out_fault_diameter_in is not None
        }
    )
    for d in b_sizes:
        labels.append(f"Proto B\n(Unseen {d:.3f}\")")

    x = np.arange(len(labels))
    width = 0.25
    palette = {"dummy_most_frequent": "#9e9e9e", "random_forest": "#2e7d32", "svm_rbf": "#1565c0"}

    fig, ax = plt.subplots(figsize=(max(9.0, 1.9 * len(labels)), 4.6))
    for i, model_name in enumerate(models):
        scores: list[float] = []
        errs: list[float] = []
        # Proto C
        c_res = [r for r in all_results if r.protocol.startswith("C_") and r.model_name == model_name]
        scores.append(c_res[0].window_metrics["f1_macro"] if c_res else 0.0)
        errs.append(0.0)
        # Proto A
        a_res = [r for r in all_results if r.protocol.startswith("A_") and r.model_name == model_name]
        scores.append(a_res[0].window_metrics["f1_macro"] if a_res else 0.0)
        errs.append(0.0)
        # Proto B folds (mean +- 1 SD across rotated Normal loads when >1 fold per size)
        for d in b_sizes:
            b_vals = [
                r.window_metrics["f1_macro"]
                for r in all_results
                if r.protocol.startswith("B_")
                and r.model_name == model_name
                and r.held_out_fault_diameter_in == d
            ]
            scores.append(float(np.mean(b_vals)) if b_vals else 0.0)
            errs.append(float(np.std(b_vals, ddof=1)) if len(b_vals) > 1 else 0.0)

        bars = ax.bar(
            x + (i - 1) * width,
            scores,
            width=width,
            yerr=errs if any(e > 0 for e in errs) else None,
            capsize=3,
            label=model_name,
            color=palette[model_name],
            edgecolor="#222",
            linewidth=0.5,
        )
        for bar, val, err in zip(bars, scores, errs, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Test Window-Level Macro F1 (mean ± SD where rotated)")
    ax.set_title("Generalization Comparison: Leaky Random vs Recording-Level vs Unseen Fault Sizes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
