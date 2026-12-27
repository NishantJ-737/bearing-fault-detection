"""Lightweight Streamlit research demonstration for Bearing Fault Detection (CWRU).

Launch:
    streamlit run app.py

Reuses the verified package pipeline exclusively (zero duplicated ML logic,
zero automatic training on uploads, zero arbitrary model uploads, and strict
SHA-256 pinning against deploy/model_manifest.json).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from bearing_fault_detection.data_loader import DataLoadError
from bearing_fault_detection.demo_service import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_RPM,
    MAX_SAMPLING_RATE_HZ,
    MAX_UPLOAD_BYTES,
    SYNTHETIC_DEMO_WARNING,
    DemoAnalysisResult,
    DemoValidationError,
    build_prediction_report_json,
    build_prediction_report_markdown,
    discover_example_recordings,
    discover_synthetic_demo_signals,
    list_verified_geometries,
    load_deployment_models,
    load_experiment_comparison_tables,
    run_demo_analysis,
    run_demo_analysis_from_bytes,
    run_synthetic_demo_analysis,
    validate_upload_bytes,
)
from bearing_fault_detection.persistence import ArtifactError
from bearing_fault_detection.physics_features import BearingGeometry

REPO_ROOT = Path(__file__).resolve().parent
CLASS_COLORS = {
    "Normal": "#2e7d32",
    "InnerRace": "#c62828",
    "Ball": "#1565c0",
    "OuterRace": "#ef6c00",
}


def _apply_research_style() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
        div[data-testid="stMetric"] {
            background-color: rgba(127, 127, 127, 0.08);
            border: 1px solid rgba(127, 127, 127, 0.28);
            border-radius: 6px;
            padding: 0.7rem 0.95rem;
        }
        .disclaimer-box {
            background-color: rgba(217, 119, 6, 0.14);
            border-left: 4px solid #d97706;
            padding: 0.6rem 0.9rem;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: inherit;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plot_waveform(sig: np.ndarray, fs: int, title: str, color: str) -> Figure:
    """Thread-safe OO Matplotlib figure (no global pyplot state)."""
    fig = Figure(figsize=(9.5, 2.5), facecolor="white")
    ax = fig.subplots()
    t_ms = (np.arange(sig.size) / float(fs)) * 1000.0
    ax.plot(t_ms, sig, linewidth=0.75, color=color)
    ax.set_title(title, fontsize=10, color="#111111")
    ax.set_xlabel("Time (ms)", color="#222222")
    ax.set_ylabel("Acceleration (g)", color="#222222")
    ax.tick_params(colors="#222222")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_spectrum(
    freqs: np.ndarray,
    amp: np.ndarray,
    title: str,
    *,
    x_max: float,
    color: str = "#1565c0",
    char_freqs: dict[str, float] | None = None,
    x_min: float = 0.0,
) -> Figure:
    fig = Figure(figsize=(9.5, 2.8), facecolor="white")
    ax = fig.subplots()
    mask = (freqs >= x_min) & (freqs <= x_max)
    ax.plot(freqs[mask], amp[mask], linewidth=0.85, color=color)
    if char_freqs is not None:
        markers = [
            ("BPFO", "#ef6c00", "--"),
            ("2xBSF", "#1565c0", ":"),
            ("BPFI", "#c62828", "-."),
        ]
        for key, col, ls in markers:
            f0 = char_freqs.get(key)
            if f0 is not None and x_min <= f0 <= x_max:
                ax.axvline(f0, color=col, linestyle=ls, linewidth=1.0, label=f"{key} = {f0:.1f} Hz")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, fontsize=10, color="#111111")
    ax.set_xlabel("Frequency (Hz)", color="#222222")
    ax.set_ylabel("Amplitude (g)", color="#222222")
    ax.set_xlim(x_min, x_max)
    ax.tick_params(colors="#222222")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_probabilities(mean_probs: dict[str, float]) -> Figure:
    classes = list(mean_probs.keys())
    vals = [mean_probs[c] for c in classes]
    colors = [CLASS_COLORS.get(c, "#455a64") for c in classes]
    fig = Figure(figsize=(6.4, 2.8), facecolor="white")
    ax = fig.subplots()
    bars = ax.bar(classes, vals, color=colors, edgecolor="#222222", linewidth=0.6)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean Probability", color="#222222")
    ax.set_title("Recording-Level Mean Class Probabilities", fontsize=10, color="#111111")
    ax.tick_params(colors="#222222")
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111111",
        )
    fig.tight_layout()
    return fig


def _plot_window_probs(windows_df: pd.DataFrame) -> Figure | None:
    prob_cols = [c for c in windows_df.columns if c.startswith("prob_")]
    if not prob_cols:
        return None
    fig = Figure(figsize=(9.5, 2.6), facecolor="white")
    ax = fig.subplots()
    x = windows_df["window_index"].to_numpy()
    for col in prob_cols:
        cls = col.replace("prob_", "", 1)
        ax.plot(x, windows_df[col].to_numpy(), linewidth=1.0, label=cls, color=CLASS_COLORS.get(cls, "#455a64"))
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Window Index", color="#222222")
    ax.set_ylabel("Class Probability", color="#222222")
    ax.set_title("Window-Level Class Probabilities Across Recording", fontsize=10, color="#111111")
    ax.tick_params(colors="#222222")
    ax.legend(loc="center right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


@st.cache_data(ttl=3600)
def _cached_benchmark_tables() -> dict[str, pd.DataFrame | None]:
    return load_experiment_comparison_tables(REPO_ROOT)


def _render_prediction_tab(res: DemoAnalysisResult) -> None:
    if res.input_source == "synthetic_demo":
        st.warning(SYNTHETIC_DEMO_WARNING)

    r1c1, r1c2 = st.columns(2)
    r1c1.metric("Predicted Condition", res.predicted_label)
    if res.mean_probabilities is not None:
        r1c2.metric("Mean Top Probability", f"{res.mean_probabilities[res.predicted_label]:.3f}")
    else:
        r1c2.metric("Mean Top Probability", "N/A")
    r2c1, r2c2 = st.columns(2)
    r2c1.metric("Windows Analyzed", f"{res.window_count} ({res.rejected_window_count} rej.)")
    r2c2.metric("Sampling Rate", f"{res.input_sampling_rate_hz} → {res.target_sampling_rate_hz} Hz")

    for msg in res.warnings:
        if msg != SYNTHETIC_DEMO_WARNING:
            st.warning(msg)

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        if res.mean_probabilities is not None:
            st.pyplot(_plot_probabilities(res.mean_probabilities))
        else:
            st.info("Selected model does not expose calibrated probabilities.")
    with col_right:
        st.markdown("**Run Provenance**")
        st.json(
            {
                "input_name": res.input_name,
                "source": res.input_source,
                "is_synthetic": res.input_source == "synthetic_demo",
                "sensor_channel": res.sensor_channel,
                "resampled": res.resampled,
                "rpm_used": res.rpm_used,
                "rpm_origin": res.rpm_origin,
                "bearing_geometry": res.geometry_used.name if res.geometry_used else None,
                "model_id": res.model_option.manifest_id,
                "model_name": res.model_option.model_name,
                "feature_set": res.model_option.feature_set_name,
                "schema_version": res.model_option.schema_version,
                "envelope_band_hz": list(res.envelope_band_hz) if res.envelope_band_hz else None,
                "window_vote_counts": res.window_vote_counts,
                "model_sha256_prefix": res.model_option.model_sha256_prefix,
            }
        )

    st.markdown("**Download Prediction Report**")
    dl1, dl2 = st.columns(2)
    stem = Path(res.recording_id).stem or "prediction"
    dl1.download_button(
        label="Download JSON",
        data=build_prediction_report_json(res),
        file_name=f"{stem}_prediction_report.json",
        mime="application/json",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download Markdown",
        data=build_prediction_report_markdown(res),
        file_name=f"{stem}_prediction_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    st.markdown("**Window-Level Predictions**")
    fig_w = _plot_window_probs(res.windows_df)
    if fig_w is not None:
        st.pyplot(fig_w)
    st.dataframe(res.windows_df, use_container_width=True, height=280)


def _render_signals_tab(res: DemoAnalysisResult) -> None:
    if res.input_source == "synthetic_demo":
        st.warning(SYNTHETIC_DEMO_WARNING)

    st.markdown("**Raw Vibration Waveform (Preview, Before Resampling / Filtering)**")
    st.pyplot(
        _plot_waveform(
            res.raw_signal_preview,
            res.input_sampling_rate_hz,
            f"Raw Signal — {res.input_name} ({res.raw_signal_preview.size} samples at {res.input_sampling_rate_hz} Hz)",
            "#37474f",
        )
    )

    st.markdown("**Processed First Window (Resampled / Matched Low-Pass / DC-Removed)**")
    st.pyplot(
        _plot_waveform(
            res.processed_window_signal,
            res.target_sampling_rate_hz,
            f"Processed Window 0 ({res.processed_window_signal.size} samples at {res.target_sampling_rate_hz} Hz)",
            CLASS_COLORS.get(res.predicted_label, "#1565c0"),
        )
    )

    st.markdown("**Single-Sided Hann FFT Spectrum (Processed Window 0)**")
    st.pyplot(
        _plot_spectrum(
            res.fft_freqs_hz[1:],
            res.fft_amp[1:],
            f"FFT Amplitude Spectrum (0–{res.target_sampling_rate_hz / 2:.0f} Hz, DC excluded)",
            x_max=float(res.target_sampling_rate_hz) / 2.0,
            color="#1565c0",
        )
    )

    if res.envelope_freqs_hz is not None and res.envelope_amp is not None and res.envelope_band_hz is not None:
        st.markdown(
            f"**Hilbert Envelope Spectrum (Bandpass {int(res.envelope_band_hz[0])}–{int(res.envelope_band_hz[1])} Hz)**"
        )
        st.pyplot(
            _plot_spectrum(
                res.envelope_freqs_hz[1:],
                res.envelope_amp[1:],
                "Demodulated Envelope Spectrum (5–400 Hz)",
                x_min=5.0,
                x_max=400.0,
                color="#ef6c00",
                char_freqs=res.characteristic_freqs_hz,
            )
        )
    else:
        st.info(
            "Envelope spectrum is computed for physics/envelope models (Phase 6 D–E in cloud deployment). "
            "Selected v1 baseline uses raw time + FFT features only."
        )

    st.markdown(f"**Extracted Feature Summary ({len(res.feature_summary_df)} features across {res.window_count} windows)**")
    st.dataframe(res.feature_summary_df, use_container_width=True, height=300)


def _render_benchmarks_tab() -> None:
    st.caption(
        "All tables and charts below are loaded directly from committed repository outputs (`reports/` and `reports/phase6/`). "
        "Protocol C is a deliberately leaky diagnostic contrast and must never be cited as genuine generalization accuracy."
    )
    tables = _cached_benchmark_tables()
    v1_df = tables["v1_comparison"]
    if v1_df is not None:
        st.subheader("v1 22-Feature Baseline (Matched 5 kHz LP)")
        compact_cols = [
            c
            for c in (
                "protocol",
                "split_name",
                "model_name",
                "win_bal_acc",
                "win_f1_macro",
                "rec_acc",
                "rec_f1_macro",
                "normal_rec_recall",
            )
            if c in v1_df.columns
        ]
        st.dataframe(v1_df.loc[:, compact_cols], use_container_width=True, height=260)
    else:
        st.info("`reports/model_comparison.csv` not found.")

    p6_df = tables["phase6_ablation_b"]
    if p6_df is not None:
        st.subheader("Phase 6 Controlled Ablations — 12-Fold Protocol B (Development Benchmark)")
        st.dataframe(p6_df, use_container_width=True, height=280)
    else:
        st.info("`reports/phase6/ablation_protocol_b_summary.csv` not found.")

    fig_cols = st.columns(2)
    p_comp = REPO_ROOT / "reports" / "figures" / "protocol_comparison.png"
    p_ab = REPO_ROOT / "reports" / "phase6" / "figures" / "ablation_protocol_b_comparison.png"
    if p_comp.exists():
        fig_cols[0].image(str(p_comp), caption="Baseline: Leaky Random (C) vs Unseen Load (A) vs Unseen Size (B)")
    if p_ab.exists():
        fig_cols[1].image(str(p_ab), caption="Phase 6 A–F Ablation on 12-Fold Protocol B")

    fig_cols2 = st.columns(2)
    p_env = REPO_ROOT / "reports" / "phase6" / "figures" / "envelope_spectrum_comparison.png"
    p_pert = REPO_ROOT / "reports" / "phase6" / "figures" / "perturbation_sensitivity.png"
    if p_env.exists():
        fig_cols2[0].image(str(p_env), caption="Representative CWRU Bandpass Hilbert Envelope Spectra")
    if p_pert.exists():
        fig_cols2[1].image(str(p_pert), caption="Amplitude Gain & RPM Error Sensitivity (Protocol A 3 HP)")


def main() -> None:
    st.set_page_config(
        page_title="Bearing Fault Detection — Research Demo",
        layout="wide",
    )
    _apply_research_style()

    st.title("Bearing Fault Detection — Research Demonstration")
    st.markdown(
        '<div class="disclaimer-box"><strong>Experimental Research Prototype:</strong> '
        "Trained on single-rig laboratory CWRU vibration recordings. This application is "
        "<strong>NOT an industrial safety or condition-monitoring system</strong>. "
        "Model predictions degrade under unseen fault geometries, off-center loads, and cross-hardware shifts.</div>",
        unsafe_allow_html=True,
    )

    models, model_errors = load_deployment_models(REPO_ROOT)
    examples = discover_example_recordings(REPO_ROOT)
    synth_demos = discover_synthetic_demo_signals()

    with st.sidebar:
        st.header("1. Pinned Repository Model")
        if model_errors:
            for err in model_errors:
                st.warning(f"Integrity check skipped artifact — {err}")
        if not models:
            st.error(
                "No SHA-256-verified deployment models are available under `deploy/models/` "
                "matching `deploy/model_manifest.json`. Deserialization of unpinned models is disabled."
            )
            st.stop()

        st.caption(
            "Only maintainer-controlled bundles matching pinned SHA-256 digests in `deploy/model_manifest.json` "
            "are loaded. Model uploads are disabled for security."
        )
        model_idx = st.selectbox(
            "Select Model Bundle",
            options=list(range(len(models))),
            format_func=lambda i: models[i].label,
            key="selected_model_idx",
        )
        selected_model = models[model_idx]
        st.caption(
            f"Schema `v{selected_model.schema_version}` · `{selected_model.n_features}` features · "
            f"target `{selected_model.target_sampling_rate_hz} Hz` · SHA `{selected_model.model_sha256_prefix}…`"
        )
        if selected_model.envelope_band_hz is not None:
            st.caption(
                f"Envelope bandpass: `{int(selected_model.envelope_band_hz[0])}–{int(selected_model.envelope_band_hz[1])} Hz`"
            )

        st.divider()
        st.header("2. Vibration Recording")
        source_options: list[str] = []
        if examples:
            source_options.append("Local CWRU Example")
        source_options.extend(["Synthetic Demo", "Upload Recording"])
        if not examples:
            st.caption(
                "Raw CWRU `.mat` files are not redistributed in this repository. Use a clearly labeled "
                "**Synthetic Demo** signal or upload your own file (run `bearing-fd download` locally for real CWRU)."
            )
        source_mode = st.radio("Input Source", options=source_options, key="input_source_mode")

        selected_example = None
        selected_synth = None
        uploaded_file = None
        upload_token = "none"
        default_fs = selected_model.target_sampling_rate_hz
        default_sensor = "DE"
        default_rpm = 0.0
        default_geom_name = "SKF_6205_2RS_DE"

        if source_mode == "Local CWRU Example":
            ex_idx = st.selectbox(
                "Example Recording",
                options=list(range(len(examples))),
                format_func=lambda i: examples[i].label,
                key="selected_example_idx",
            )
            selected_example = examples[ex_idx]
            st.caption(selected_example.reference_note)
            default_fs = selected_example.sampling_rate_hz
            default_sensor = selected_example.sensor_channel
            default_rpm = float(selected_example.approx_rpm) if selected_example.approx_rpm else 0.0
            default_geom_name = selected_example.bearing_model or "SKF_6205_2RS_DE"
        elif source_mode == "Synthetic Demo":
            s_idx = st.selectbox(
                "Synthetic Signal (NOT real CWRU)",
                options=list(range(len(synth_demos))),
                format_func=lambda i: synth_demos[i].label,
                key="selected_synth_idx",
            )
            selected_synth = synth_demos[s_idx]
            st.caption(selected_synth.description)
            default_fs = selected_synth.sampling_rate_hz
            default_sensor = selected_synth.sensor_channel
            default_rpm = float(selected_synth.rpm)
            default_geom_name = selected_synth.bearing_model
        else:
            uploaded_file = st.file_uploader(
                f"Upload .mat, .csv, or .npy (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
                type=[ext.lstrip(".") for ext in sorted(ALLOWED_UPLOAD_EXTENSIONS)],
                accept_multiple_files=False,
                key="uploaded_signal_file",
            )
            if uploaded_file is not None:
                raw_preview = uploaded_file.getvalue()
                upload_token = f"{uploaded_file.name}:{len(raw_preview)}:{hashlib.sha256(raw_preview).hexdigest()[:12]}"
            st.caption(
                "Model/pickle uploads (.joblib, .pkl, .pickle) are rejected. "
                "Uploaded files are processed in memory/temp dir and never retained or used for training."
            )

        # Sync defaults cleanly ONLY when source/example changes so manual edits stick.
        if source_mode == "Local CWRU Example" and selected_example is not None:
            src_token = f"example:{selected_example.filepath.name}"
        elif source_mode == "Synthetic Demo" and selected_synth is not None:
            src_token = f"synth:{selected_synth.demo_id}"
        else:
            src_token = "upload"

        if st.session_state.get("_last_src_token") != src_token:
            st.session_state["_last_src_token"] = src_token
            st.session_state["sampling_rate_hz"] = int(default_fs)
            st.session_state["sensor_channel"] = default_sensor
            st.session_state["rpm_input"] = float(default_rpm)
            if default_geom_name:
                st.session_state["bearing_geometry_choice"] = default_geom_name

        sampling_rate = int(
            st.number_input(
                "Sampling Frequency (Hz)",
                min_value=1,
                max_value=MAX_SAMPLING_RATE_HZ,
                value=int(default_fs),
                step=1000,
                disabled=(source_mode == "Synthetic Demo"),
                key="sampling_rate_hz",
            )
        )
        sensor_channel = st.selectbox(
            "Sensor Channel (for .mat)",
            options=["DE", "FE", "BA"],
            index=["DE", "FE", "BA"].index(default_sensor),
            disabled=(source_mode == "Synthetic Demo"),
            key="sensor_channel",
        )
        csv_column = ""
        if source_mode == "Upload Recording":
            csv_column = st.text_input(
                "CSV Column Name (optional)",
                value="",
                help="Required if the CSV has multiple columns and no column named 'signal' or 'amplitude'.",
                key="csv_column_name",
            )

        rpm_val: float | None = None
        geom_obj: BearingGeometry | None = None
        geom_error: str | None = None
        geom_sig: tuple[object, ...] = ("none",)
        if selected_model.requires_rpm or selected_model.requires_bearing_geometry:
            st.divider()
            st.header("3. Required Physics Inputs")

        if selected_model.requires_rpm:
            rpm_raw = float(
                st.number_input(
                    "Shaft Speed (RPM) — 0 uses embedded .mat RPM if present",
                    min_value=0.0,
                    max_value=MAX_RPM,
                    value=float(default_rpm),
                    step=10.0,
                    key="rpm_input",
                )
            )
            rpm_val = rpm_raw if rpm_raw > 0.0 else None

        if selected_model.requires_bearing_geometry:
            presets = list_verified_geometries()
            geom_choices = [*sorted(presets.keys()), "Custom verified geometry"]
            g_default_idx = geom_choices.index(default_geom_name) if default_geom_name in geom_choices else 0
            geom_choice = st.selectbox(
                "Bearing Geometry",
                options=geom_choices,
                index=g_default_idx,
                key="bearing_geometry_choice",
            )
            if geom_choice == "Custom verified geometry":
                z = int(st.number_input("Number of balls (Z)", min_value=2, max_value=100, value=9, key="custom_z"))
                d_in = float(
                    st.number_input("Ball diameter d (in)", min_value=0.001, max_value=10.0, value=0.3126, format="%.4f", key="custom_d")
                )
                D_in = float(
                    st.number_input("Pitch diameter D (in)", min_value=0.002, max_value=50.0, value=1.5370, format="%.4f", key="custom_D")
                )
                ang = float(
                    st.number_input("Contact angle θ (deg)", min_value=0.0, max_value=89.0, value=0.0, format="%.1f", key="custom_theta")
                )
                geom_sig = ("custom", z, d_in, D_in, ang)
                try:
                    geom_obj = BearingGeometry(
                        name="Custom_Geometry",
                        num_balls=z,
                        ball_diameter_in=d_in,
                        pitch_diameter_in=D_in,
                        contact_angle_deg=ang,
                        source_note="User-entered geometry in Streamlit demo.",
                    )
                except ValueError as exc:
                    geom_error = f"Invalid geometry: {exc}"
                    st.error(geom_error)
            else:
                geom_obj = presets[geom_choice]
                geom_sig = ("preset", geom_choice)

        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

    # Clear stale results whenever any model/input/parameter selection changes.
    current_selection_key = (
        selected_model.model_sha256_prefix,
        source_mode,
        src_token,
        upload_token,
        sampling_rate,
        sensor_channel,
        csv_column.strip(),
        rpm_val,
        geom_sig,
    )
    stale_cleared = False
    if (
        "last_selection_key" in st.session_state
        and st.session_state["last_selection_key"] != current_selection_key
        and not run_clicked
    ):
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_error", None)
        stale_cleared = True

    tab_pred, tab_sig, tab_bench = st.tabs(
        ["Prediction & Diagnostics", "Signal & Feature Analysis", "Benchmark Results Comparison"]
    )

    if run_clicked:
        st.session_state["last_selection_key"] = current_selection_key
        try:
            if geom_error is not None:
                raise DemoValidationError(geom_error)
            with st.spinner("Verifying pinned model checksum and running pipeline…"):
                if source_mode == "Local CWRU Example" and selected_example is not None:
                    result = run_demo_analysis(
                        selected_example.filepath,
                        selected_model,
                        sampling_rate_hz=sampling_rate,
                        sensor_channel=sensor_channel,
                        rpm=rpm_val,
                        geometry=geom_obj,
                        display_name=selected_example.filepath.name,
                        input_source="bundled_example",
                    )
                elif source_mode == "Synthetic Demo" and selected_synth is not None:
                    result = run_synthetic_demo_analysis(
                        selected_synth.demo_id,
                        selected_model,
                        rpm=rpm_val,
                        geometry=geom_obj,
                    )
                elif uploaded_file is not None:
                    raw_bytes = uploaded_file.getvalue()
                    validate_upload_bytes(uploaded_file.name, len(raw_bytes))
                    result = run_demo_analysis_from_bytes(
                        uploaded_file.name,
                        raw_bytes,
                        selected_model,
                        sampling_rate_hz=sampling_rate,
                        sensor_channel=sensor_channel,
                        csv_column=csv_column.strip() or None,
                        rpm=rpm_val,
                        geometry=geom_obj,
                    )
                else:
                    raise DemoValidationError("Please upload a .mat, .csv, or .npy recording before running analysis.")
            st.session_state["last_result"] = result
            st.session_state.pop("last_error", None)
        except (DemoValidationError, DataLoadError, ArtifactError, ValueError) as exc:
            st.session_state.pop("last_result", None)
            st.session_state["last_error"] = str(exc)
        except Exception as exc:
            st.session_state.pop("last_result", None)
            st.session_state["last_error"] = f"Unexpected inference failure: {exc}"

    with tab_pred:
        if "last_error" in st.session_state:
            st.error(st.session_state["last_error"])
        elif "last_result" in st.session_state:
            _render_prediction_tab(st.session_state["last_result"])
        elif stale_cleared:
            st.info("Inputs or model changed — click **Run Analysis** to compute updated results.")
        else:
            st.info("Select a pinned repository model and a recording in the sidebar, then click **Run Analysis**.")

    with tab_sig:
        if "last_result" in st.session_state:
            _render_signals_tab(st.session_state["last_result"])
        else:
            st.info("Run an analysis to inspect raw/processed waveforms, FFT spectrum, envelope spectrum, and extracted features.")

    with tab_bench:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
