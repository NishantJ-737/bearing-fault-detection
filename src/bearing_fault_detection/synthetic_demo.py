"""Pure-NumPy synthetic bearing vibration signals for keyless cloud demonstration.

CRITICAL SCIENTIFIC NOTICE:
Signals generated here are MATHEMATICAL SIMULATIONS (damped resonance impulse trains
plus Gaussian noise). They are NOT real Case Western Reserve University (CWRU)
experimental recordings and must NEVER be presented as experimental measurements or
used to claim diagnostic accuracy.

Intended class labels are retained strictly to let the UI explain distribution-shift
disagreements transparently — never passed into any model and never tuned to maximize
classifier agreement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bearing_fault_detection.physics_features import (
    SKF_6205_2RS_DE,
    compute_characteristic_frequencies,
)


@dataclass(frozen=True)
class SyntheticDemoSignal:
    """Descriptor for a clearly labeled synthetic demonstration waveform."""

    demo_id: str
    label: str
    intended_class: str
    sampling_rate_hz: int
    sensor_channel: str
    rpm: float
    bearing_model: str
    description: str


SYNTHETIC_DEMO_CATALOG: tuple[SyntheticDemoSignal, ...] = (
    SyntheticDemoSignal(
        demo_id="synthetic_healthy_1750rpm",
        label="[SYNTHETIC — NOT real CWRU] Healthy (1750 RPM)",
        intended_class="Normal",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        rpm=1750.0,
        bearing_model="SKF_6205_2RS_DE",
        description=(
            "SYNTHETIC simulation: low-amplitude shaft rotation sinusoids + white Gaussian noise. "
            "NOT real CWRU data (higher spectral entropy than real housing baselines)."
        ),
    ),
    SyntheticDemoSignal(
        demo_id="synthetic_outer_race_bpfo",
        label="[SYNTHETIC — NOT real CWRU] Outer-Race (BPFO≈104.6 Hz)",
        intended_class="OuterRace",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        rpm=1750.0,
        bearing_model="SKF_6205_2RS_DE",
        description=(
            "SYNTHETIC simulation: periodic 4.0 kHz damped resonance pulses at SKF 6205 "
            "BPFO (~104.6 Hz). NOT real CWRU experimental data."
        ),
    ),
    SyntheticDemoSignal(
        demo_id="synthetic_inner_race_bpfi",
        label="[SYNTHETIC — NOT real CWRU] Inner-Race (BPFI≈157.9 Hz)",
        intended_class="InnerRace",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        rpm=1750.0,
        bearing_model="SKF_6205_2RS_DE",
        description=(
            "SYNTHETIC simulation: 1xRPM-modulated 4.0 kHz damped impulses at SKF 6205 "
            "BPFI (~157.9 Hz). NOT real CWRU experimental data."
        ),
    ),
    SyntheticDemoSignal(
        demo_id="synthetic_ball_2xbsf",
        label="[SYNTHETIC — NOT real CWRU] Ball-Spin (2xBSF≈137.5 Hz)",
        intended_class="Ball",
        sampling_rate_hz=12000,
        sensor_channel="DE",
        rpm=1750.0,
        bearing_model="SKF_6205_2RS_DE",
        description=(
            "SYNTHETIC simulation: FTF-modulated 3.8 kHz damped impulses at SKF 6205 "
            "2xBSF (~137.5 Hz). NOT real CWRU experimental data."
        ),
    ),
)


def _impulse_train(
    t: np.ndarray,
    rep_freq_hz: float,
    resonance_hz: float,
    decay_per_sec: float,
    *,
    amplitude: float,
    modulation_freq_hz: float | None = None,
    modulation_depth: float = 0.0,
) -> np.ndarray:
    """Build a causal periodic damped-sinusoid impact train."""
    period = 1.0 / rep_freq_hz
    phase = np.mod(t, period)
    carrier = np.exp(-decay_per_sec * phase) * np.sin(2.0 * np.pi * resonance_hz * phase)
    if modulation_freq_hz is not None and modulation_depth > 0.0:
        envelope = 1.0 + modulation_depth * np.cos(2.0 * np.pi * modulation_freq_hz * t)
        carrier = carrier * envelope
    return np.asarray(amplitude * carrier, dtype=np.float64)


def generate_synthetic_demo_signal(
    demo_id: str,
    *,
    duration_sec: float = 4.0,
    seed: int = 42,
) -> tuple[SyntheticDemoSignal, np.ndarray]:
    """Generate a deterministic synthetic vibration waveform by catalog demo_id."""
    spec_map = {s.demo_id: s for s in SYNTHETIC_DEMO_CATALOG}
    if demo_id not in spec_map:
        raise ValueError(f"Unknown synthetic demo_id {demo_id!r}; expected one of {sorted(spec_map)}.")
    spec = spec_map[demo_id]
    n_samples = int(round(duration_sec * spec.sampling_rate_hz))
    if n_samples < 4096:
        raise ValueError("Synthetic demo duration must yield at least 4096 samples.")

    t = np.arange(n_samples, dtype=np.float64) / float(spec.sampling_rate_hz)
    rng = np.random.default_rng(seed)
    fr = spec.rpm / 60.0
    freqs = compute_characteristic_frequencies(SKF_6205_2RS_DE, spec.rpm)

    # Subtle baseline shaft component shared across demos
    base_noise = rng.normal(0.0, 0.045, size=n_samples)
    shaft = 0.018 * np.sin(2.0 * np.pi * fr * t) + 0.009 * np.sin(4.0 * np.pi * fr * t)

    if demo_id == "synthetic_healthy_1750rpm":
        sig = base_noise + shaft
    elif demo_id == "synthetic_outer_race_bpfo":
        pulses = _impulse_train(
            t,
            rep_freq_hz=freqs["BPFO"],
            resonance_hz=4000.0,
            decay_per_sec=1100.0,
            amplitude=1.25,
        )
        sig = base_noise + shaft + pulses
    elif demo_id == "synthetic_inner_race_bpfi":
        pulses = _impulse_train(
            t,
            rep_freq_hz=freqs["BPFI"],
            resonance_hz=4000.0,
            decay_per_sec=1200.0,
            amplitude=0.75,
            modulation_freq_hz=fr,
            modulation_depth=0.65,
        )
        sig = base_noise + shaft + pulses
    else:  # synthetic_ball_2xbsf
        pulses = _impulse_train(
            t,
            rep_freq_hz=freqs["2xBSF"],
            resonance_hz=3800.0,
            decay_per_sec=1300.0,
            amplitude=0.40,
            modulation_freq_hz=freqs["FTF"],
            modulation_depth=0.55,
        )
        sig = base_noise + shaft + pulses

    return spec, np.asarray(sig, dtype=np.float64)
