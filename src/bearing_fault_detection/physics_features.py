"""Physics-informed bearing characteristic fault-frequency and fixed-RPM order features.

Verified bearing geometry constants sourced from:
  https://engineering.case.edu/bearingdatacenter/bearing-information

IMPORTANT DISTINCTION:
  Fixed-RPM frequency normalization (order = f / f_r using a scalar shaft speed per
  recording) is NOT tachometer-based angular resampling / order tracking. CWRU .mat
  files contain only a scalar RPM (or omit it altogether), so instantaneous speed
  tracking is not possible here.

NTN NOTE:
  Internal geometry (Z, d, D) for CWRU's NTN 0.028"/0.040" replacement bearings is
  NOT published by CWRU. This module deliberately refuses to invent NTN constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bearing_fault_detection.features import FeatureExtractionError

EPS = 1e-12

DEFAULT_ORDER_BANDS: tuple[tuple[float, float], ...] = (
    (0.2, 2.0),
    (2.0, 4.2),
    (4.2, 5.1),
    (5.1, 6.2),
    (6.2, 12.0),
    (12.0, 40.0),
)


@dataclass(frozen=True)
class BearingGeometry:
    """Verified rolling-element bearing pitch/ball geometry for defect frequency math."""

    name: str
    num_balls: int
    ball_diameter_in: float
    pitch_diameter_in: float
    contact_angle_deg: float = 0.0
    source_note: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_balls, bool)
            or not isinstance(self.num_balls, int)
            or self.num_balls < 2
        ):
            raise FeatureExtractionError(
                f"num_balls must be an integer >= 2, got {self.num_balls!r}."
            )
        for fname, val in (
            ("ball_diameter_in", self.ball_diameter_in),
            ("pitch_diameter_in", self.pitch_diameter_in),
        ):
            if isinstance(val, bool) or not np.isfinite(float(val)) or float(val) <= 0.0:
                raise FeatureExtractionError(f"{fname} must be finite and > 0, got {val!r}.")
        if float(self.ball_diameter_in) >= float(self.pitch_diameter_in):
            raise FeatureExtractionError(
                f"ball_diameter_in ({self.ball_diameter_in}) must be < pitch_diameter_in "
                f"({self.pitch_diameter_in})."
            )
        if (
            isinstance(self.contact_angle_deg, bool)
            or not np.isfinite(float(self.contact_angle_deg))
            or not (0.0 <= float(self.contact_angle_deg) < 90.0)
        ):
            raise FeatureExtractionError(
                f"contact_angle_deg must satisfy 0 <= angle < 90, got {self.contact_angle_deg!r}."
            )


# Verified directly against https://engineering.case.edu/bearingdatacenter/bearing-information
SKF_6205_2RS_DE = BearingGeometry(
    name="SKF_6205_2RS_DE",
    num_balls=9,
    ball_diameter_in=0.3126,
    pitch_diameter_in=1.537,
    contact_angle_deg=0.0,
    source_note="Official CWRU Drive-End bearing table (SKF 6205-2RS JEM).",
)

SKF_6203_2RS_FE = BearingGeometry(
    name="SKF_6203_2RS_FE",
    num_balls=8,
    ball_diameter_in=0.2656,
    pitch_diameter_in=1.122,
    contact_angle_deg=0.0,
    source_note="Official CWRU Fan-End bearing table (SKF 6203-2RS JEM).",
)

BEARING_GEOMETRY_REGISTRY: dict[str, BearingGeometry] = {
    SKF_6205_2RS_DE.name: SKF_6205_2RS_DE,
    SKF_6203_2RS_FE.name: SKF_6203_2RS_FE,
}


def resolve_bearing_geometry(name: str) -> BearingGeometry:
    """Look up a verified bearing geometry preset by exact registered name."""
    if name not in BEARING_GEOMETRY_REGISTRY:
        raise FeatureExtractionError(
            f"Unknown bearing geometry {name!r}. Verified presets: "
            f"{sorted(BEARING_GEOMETRY_REGISTRY.keys())}. "
            "(NTN geometry is not published by CWRU and is intentionally omitted.)"
        )
    return BEARING_GEOMETRY_REGISTRY[name]


def rpm_to_hz(rpm: float) -> float:
    """Convert scalar shaft speed in revolutions per minute to Hz (cycles/sec)."""
    if isinstance(rpm, bool) or not np.isfinite(float(rpm)) or float(rpm) <= 0.0:
        raise FeatureExtractionError(f"rpm must be finite and > 0, got {rpm!r}.")
    return float(rpm) / 60.0


def compute_defect_multipliers(geom: BearingGeometry) -> dict[str, float]:
    """Compute dimensionless characteristic defect frequency ratios (multiple of shaft Hz)."""
    cos_theta = math.cos(math.radians(float(geom.contact_angle_deg)))
    ratio = (float(geom.ball_diameter_in) / float(geom.pitch_diameter_in)) * cos_theta
    z = float(geom.num_balls)
    ftf = 0.5 * (1.0 - ratio)
    bpfo = 0.5 * z * (1.0 - ratio)
    bpfi = 0.5 * z * (1.0 + ratio)
    bsf = (float(geom.pitch_diameter_in) / (2.0 * float(geom.ball_diameter_in))) * (
        1.0 - ratio * ratio
    )
    return {
        "FTF": ftf,
        "BPFO": bpfo,
        "BPFI": bpfi,
        "BSF": bsf,
        "2xBSF": 2.0 * bsf,
    }


def compute_characteristic_frequencies(geom: BearingGeometry, rpm: float) -> dict[str, float]:
    """Compute bearing defect frequencies in Hz for the given geometry and scalar RPM."""
    f_r = rpm_to_hz(rpm)
    mults = compute_defect_multipliers(geom)
    out = {"shaft_hz": f_r}
    for name, mult in mults.items():
        out[name] = mult * f_r
    return out


def frequency_tolerance_hz(
    target_freq_hz: float,
    df_hz: float,
    *,
    slip_fraction: float = 0.03,
    min_bins: float = 1.5,
) -> float:
    """Return tolerance half-width accounting for bin spacing df_hz and bearing slip."""
    if df_hz <= 0.0 or not np.isfinite(df_hz):
        raise FeatureExtractionError(f"df_hz must be finite and > 0, got {df_hz}.")
    if slip_fraction < 0.0 or not np.isfinite(slip_fraction):
        raise FeatureExtractionError(f"slip_fraction must be >= 0, got {slip_fraction}.")
    if min_bins < 0.5 or not np.isfinite(min_bins):
        raise FeatureExtractionError(f"min_bins must be >= 0.5, got {min_bins}.")
    return max(min_bins * float(df_hz), slip_fraction * abs(float(target_freq_hz)))


def _band_ratio_and_snr(
    freqs_ac: np.ndarray,
    amp_scaled: np.ndarray,
    power_scaled: np.ndarray,
    total_power_scaled: float,
    target_hz: float,
    tol_hz: float,
    bg_median_amp: float,
) -> tuple[float, float]:
    """Compute relative power ratio and local peak-to-background-median SNR near target_hz."""
    if target_hz <= 0.0 or freqs_ac.size == 0 or total_power_scaled <= 0.0:
        return 0.0, 0.0
    max_f = float(freqs_ac[-1])
    if target_hz > max_f:
        return 0.0, 0.0
    mask = (freqs_ac >= max(0.0, target_hz - tol_hz)) & (freqs_ac <= min(max_f, target_hz + tol_hz))
    if not np.any(mask):
        return 0.0, 0.0
    ratio = float(np.sum(power_scaled[mask]) / total_power_scaled)
    peak_amp = float(np.max(amp_scaled[mask]))
    denom = bg_median_amp if bg_median_amp > 1e-12 else 1e-6
    snr = float(min(peak_amp / denom, 1e6))
    return ratio, snr


def get_physics_feature_columns() -> list[str]:
    """Return canonical ordered list of physics-informed defect-frequency feature names."""
    cols: list[str] = []
    for key in ("bpfo", "bpfi", "two_bsf", "ftf"):
        cols.append(f"phys_env_{key}_h1_ratio")
        cols.append(f"phys_env_{key}_h123_ratio")
        cols.append(f"phys_env_{key}_h1_snr")
    cols.extend(
        [
            "phys_env_bpfi_sideband_ratio",
            "phys_env_log_bpfi_over_bpfo",
            "phys_env_log_2bsf_over_bpfo",
            "phys_env_log_2bsf_over_bpfi",
            "phys_raw_bpfo_h1_ratio",
            "phys_raw_bpfi_h1_ratio",
            "phys_raw_two_bsf_h1_ratio",
        ]
    )
    return cols


def extract_physics_frequency_features(
    env_freqs: np.ndarray,
    env_amp: np.ndarray,
    raw_freqs: np.ndarray,
    raw_amp: np.ndarray,
    geom: BearingGeometry,
    rpm: float,
    *,
    slip_fraction: float = 0.03,
    min_tol_bins: float = 1.5,
) -> dict[str, float]:
    """Extract geometry- and RPM-parameterized envelope & raw defect-frequency features.

    All returned features are strictly dimensionless (relative energy ratios, peak-to-median
    SNRs, and log contrasts), so linear sensor gain scaling does not distort them.
    """
    char_freqs = compute_characteristic_frequencies(geom, rpm)
    f_r = char_freqs["shaft_hz"]

    ef_ac = np.asarray(env_freqs[1:], dtype=np.float64)
    ea_ac = np.asarray(env_amp[1:], dtype=np.float64)
    rf_ac = np.asarray(raw_freqs[1:], dtype=np.float64)
    ra_ac = np.asarray(raw_amp[1:], dtype=np.float64)

    expected = get_physics_feature_columns()
    if ef_ac.size < 2 or rf_ac.size < 2:
        return {c: 0.0 for c in expected}

    df_env = float(env_freqs[1] - env_freqs[0])
    df_raw = float(raw_freqs[1] - raw_freqs[0])

    # Normalize spectra before squaring to prevent overflow/underflow
    env_max = float(np.max(ea_ac))
    raw_max = float(np.max(ra_ac))
    feats: dict[str, float] = {c: 0.0 for c in expected}

    family_map = {
        "bpfo": char_freqs["BPFO"],
        "bpfi": char_freqs["BPFI"],
        "two_bsf": char_freqs["2xBSF"],
        "ftf": char_freqs["FTF"],
    }

    if env_max > 0.0:
        ea_s = ea_ac / env_max
        ep_s = ea_s * ea_s
        ep_tot = float(np.sum(ep_s))
        # Background median over low-frequency envelope band (1 to 15*f_r)
        bg_mask = (ef_ac >= max(1.0, 0.2 * f_r)) & (ef_ac <= min(float(ef_ac[-1]), 15.0 * f_r))
        bg_med = float(np.median(ea_s[bg_mask])) if np.any(bg_mask) else float(np.median(ea_s))

        h1_ratios: dict[str, float] = {}
        for short, base_f in family_map.items():
            tol1 = frequency_tolerance_hz(
                base_f, df_env, slip_fraction=slip_fraction, min_bins=min_tol_bins
            )
            r1, snr1 = _band_ratio_and_snr(ef_ac, ea_s, ep_s, ep_tot, base_f, tol1, bg_med)
            h123_sum = r1
            for h in (2, 3):
                hf = h * base_f
                tol_h = frequency_tolerance_hz(
                    hf, df_env, slip_fraction=slip_fraction, min_bins=min_tol_bins
                )
                rh, _ = _band_ratio_and_snr(ef_ac, ea_s, ep_s, ep_tot, hf, tol_h, bg_med)
                h123_sum += rh
            feats[f"phys_env_{short}_h1_ratio"] = r1
            feats[f"phys_env_{short}_h123_ratio"] = min(1.0, h123_sum)
            feats[f"phys_env_{short}_h1_snr"] = snr1
            h1_ratios[short] = r1

        # Inner-race shaft-speed sidebands: BPFI - f_r and BPFI + f_r
        f_bpfi = char_freqs["BPFI"]
        sb_sum = 0.0
        for sb_f in (f_bpfi - f_r, f_bpfi + f_r):
            tol_sb = frequency_tolerance_hz(
                sb_f, df_env, slip_fraction=slip_fraction, min_bins=min_tol_bins
            )
            rsb, _ = _band_ratio_and_snr(ef_ac, ea_s, ep_s, ep_tot, sb_f, tol_sb, bg_med)
            sb_sum += rsb
        feats["phys_env_bpfi_sideband_ratio"] = min(1.0, sb_sum)

        # Log-ratio contrasts between competing fault classes (clipped via EPS)
        eps_r = 1e-4
        feats["phys_env_log_bpfi_over_bpfo"] = float(
            math.log((h1_ratios["bpfi"] + eps_r) / (h1_ratios["bpfo"] + eps_r))
        )
        feats["phys_env_log_2bsf_over_bpfo"] = float(
            math.log((h1_ratios["two_bsf"] + eps_r) / (h1_ratios["bpfo"] + eps_r))
        )
        feats["phys_env_log_2bsf_over_bpfi"] = float(
            math.log((h1_ratios["two_bsf"] + eps_r) / (h1_ratios["bpfi"] + eps_r))
        )

    if raw_max > 0.0:
        ra_s = ra_ac / raw_max
        rp_s = ra_s * ra_s
        rp_tot = float(np.sum(rp_s))
        bg_med_r = float(np.median(ra_s))
        for short in ("bpfo", "bpfi", "two_bsf"):
            base_f = family_map[short]
            tol_r = frequency_tolerance_hz(
                base_f, df_raw, slip_fraction=slip_fraction, min_bins=min_tol_bins
            )
            rr, _ = _band_ratio_and_snr(rf_ac, ra_s, rp_s, rp_tot, base_f, tol_r, bg_med_r)
            feats[f"phys_raw_{short}_h1_ratio"] = rr

    return {c: float(feats[c]) for c in expected}


def _order_band_name(prefix: str, lo: float, hi: float) -> str:
    lo_s = f"{lo:.1f}".replace(".", "p")
    hi_s = f"{hi:.1f}".replace(".", "p")
    return f"{prefix}_band_ratio_{lo_s}_{hi_s}"


def get_order_feature_columns(
    order_bands: tuple[tuple[float, float], ...] = DEFAULT_ORDER_BANDS,
    *,
    prefix: str = "order_env",
) -> list[str]:
    """Return canonical ordered list of fixed-RPM shaft-order-normalized feature names."""
    cols = [
        f"{prefix}_dominant_order",
        f"{prefix}_centroid_order",
        f"{prefix}_bandwidth_order",
        f"{prefix}_spectral_entropy",
    ]
    for lo, hi in order_bands:
        cols.append(_order_band_name(prefix, lo, hi))
    return cols


def extract_order_normalized_features(
    freqs_hz: np.ndarray,
    amp: np.ndarray,
    rpm: float,
    *,
    order_bands: tuple[tuple[float, float], ...] = DEFAULT_ORDER_BANDS,
    prefix: str = "order_env",
) -> dict[str, float]:
    """Compute fixed-RPM shaft-order-normalized spectral features (order = f / f_r).

    NOTE: This normalizes the frequency axis by a scalar per-recording shaft speed f_r.
    It is NOT tachometer-based angular resampling order tracking.
    """
    f_r = rpm_to_hz(rpm)
    expected = get_order_feature_columns(order_bands=order_bands, prefix=prefix)
    if freqs_hz.size < 2 or amp.size < 2:
        return {c: 0.0 for c in expected}

    orders_ac = np.asarray(freqs_hz[1:], dtype=np.float64) / f_r
    amp_ac = np.asarray(amp[1:], dtype=np.float64)
    max_ord = float(max(hi for _, hi in order_bands))
    band_lo_min = float(min(lo for lo, _ in order_bands))
    in_range = (orders_ac >= band_lo_min) & (orders_ac <= max_ord)

    if not np.any(in_range) or float(np.max(amp_ac[in_range])) == 0.0:
        return {c: 0.0 for c in expected}

    ord_sub = orders_ac[in_range]
    amp_sub = amp_ac[in_range]
    a_scaled = amp_sub / float(np.max(amp_sub))
    p_scaled = a_scaled * a_scaled
    p_tot = float(np.sum(p_scaled))
    p_norm = p_scaled / p_tot

    dom_order = float(ord_sub[int(np.argmax(amp_sub))])
    centroid = float(np.sum(ord_sub * p_norm))
    bandwidth = float(np.sqrt(max(0.0, np.sum(((ord_sub - centroid) ** 2) * p_norm))))
    nz = p_norm[p_norm > 0.0]
    entropy = (
        float(np.clip(-np.sum(nz * np.log(nz)) / np.log(float(p_norm.size)), 0.0, 1.0))
        if p_norm.size > 1
        else 0.0
    )

    feats: dict[str, float] = {
        f"{prefix}_dominant_order": dom_order,
        f"{prefix}_centroid_order": centroid,
        f"{prefix}_bandwidth_order": bandwidth,
        f"{prefix}_spectral_entropy": entropy,
    }
    for idx, (lo, hi) in enumerate(order_bands):
        if idx == len(order_bands) - 1:
            mask = (ord_sub >= lo) & (ord_sub <= hi)
        else:
            mask = (ord_sub >= lo) & (ord_sub < hi)
        feats[_order_band_name(prefix, lo, hi)] = float(np.sum(p_scaled[mask]) / p_tot)

    return {c: float(feats[c]) for c in expected}
