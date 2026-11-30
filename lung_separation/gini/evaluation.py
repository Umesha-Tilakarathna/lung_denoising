"""Common reference-relative Gini evaluation, extracted from wavelet Gini v4."""
from __future__ import annotations
from typing import Any, Callable
import numpy as np
from .gini import spectral_gini
from .gini_refined import refined_wheeze_spectrum
from .spectral import mean_magnitude_spectrum

DEFAULT_CONFIG = {
    "remove_dc": True, "peak_normalize": False,
    "stft": {"n_fft": 256, "win_length": 256, "hop_length": 128, "window": "hann", "magnitude_power": 1.0},
    "frequency_band": {"f_min": 100.0, "f_max": 1600.0},
    "spectrum_aggregation": "mean",
    "gini": {"use_exact_unit_normalization": False, "epsilon": 1e-12, "silence_threshold": 1e-10, "decision_threshold": 0.5},
    "refined_gini": {"target_sample_rate": 2048, "win_length": 256, "hop_length": 192, "n_fft": 512, "f_min": 100.0, "f_max": 1000.0, "K_max": 80, "n_iter": 120, "ortho_weight": 1.0, "seed": 0},
}

def clip_to_common_length(*signals):
    n = min(len(x) for x in signals)
    if n == 0:
        raise ValueError("Empty input signal")
    return tuple(np.asarray(x)[:n] for x in signals)

def calculate_signal_gini(
    signal: np.ndarray,
    sample_rate: int,
    config: dict[str, Any],
    spectral_gini: Callable,
    mean_magnitude_spectrum: Callable,
) -> dict[str, float | int]:
    """Calculate raw/normalized spectral Gini and RMS for one signal."""
    processed = np.asarray(signal, dtype=np.float64)

    if config.get("remove_dc", True):
        processed = processed - np.mean(processed)

    if config.get("peak_normalize", False):
        peak = float(np.max(np.abs(processed))) if processed.size else 0.0
        if peak > 0.0:
            processed = processed / peak

    spectrum, number_bins = mean_magnitude_spectrum(
        processed,
        sample_rate,
        config,
    )

    gini_options = config["gini"]
    raw_value, selected_value = spectral_gini(
        spectrum,
        normalize_to_unit=gini_options["use_exact_unit_normalization"],
        epsilon=gini_options["epsilon"],
        silence_threshold=gini_options["silence_threshold"],
    )

    return {
        "raw": float(raw_value),
        "value": float(selected_value),
        "rms": float(np.sqrt(np.mean(processed ** 2))),
        "number_frequency_bins": int(number_bins),
    }


def threshold_flag(value: float, threshold: float) -> int | str:
    """Return 1 when ``value >= threshold``, 0 otherwise, or blank for NaN."""
    return int(value >= threshold) if np.isfinite(value) else ""


def compute_gini_metrics(
    mixture: np.ndarray,
    lung_reference: np.ndarray,
    heart_reference: np.ndarray,
    lung_estimate: np.ndarray,
    sample_rate: int,
    config: dict[str, Any],
    spectral_gini: Callable,
    mean_magnitude_spectrum: Callable,
) -> dict[str, Any]:
    """Calculate the requested four-signal Gini comparison."""
    (
        mixture,
        lung_reference,
        heart_reference,
        lung_estimate,
    ) = clip_to_common_length(
        mixture,
        lung_reference,
        heart_reference,
        lung_estimate,
    )

    mix = calculate_signal_gini(
        mixture,
        sample_rate,
        config,
        spectral_gini,
        mean_magnitude_spectrum,
    )
    ref_lung = calculate_signal_gini(
        lung_reference,
        sample_rate,
        config,
        spectral_gini,
        mean_magnitude_spectrum,
    )
    ref_heart = calculate_signal_gini(
        heart_reference,
        sample_rate,
        config,
        spectral_gini,
        mean_magnitude_spectrum,
    )
    est_lung = calculate_signal_gini(
        lung_estimate,
        sample_rate,
        config,
        spectral_gini,
        mean_magnitude_spectrum,
    )

    if not np.isfinite(ref_lung["value"]):
        raise ValueError("Clean lung reference is silent in the Gini band.")
    if not np.isfinite(mix["value"]):
        raise ValueError("Mixed HLS signal is silent in the Gini band.")
    if not np.isfinite(est_lung["value"]):
        raise ValueError("Estimated lung signal is silent in the Gini band.")

    g_mix = float(mix["value"])
    g_ref_lung = float(ref_lung["value"])
    g_ref_heart = float(ref_heart["value"])
    g_est_lung = float(est_lung["value"])

    mix_minus_ref = g_mix - g_ref_lung
    est_minus_ref = g_est_lung - g_ref_lung
    abs_mix_error = abs(mix_minus_ref)
    abs_est_error = abs(est_minus_ref)

    # The user-requested unsigned gap between the absolute delta values.
    absolute_gap = abs(abs_mix_error - abs_est_error)

    # Signed version: positive means separation moved closer to the reference.
    error_reduction = abs_mix_error - abs_est_error
    tolerance = 1.0e-12

    epsilon = float(config["gini"]["epsilon"])
    threshold = float(config["gini"]["decision_threshold"])
    retention_ratio = g_est_lung / (g_ref_lung + epsilon)
    symmetric_error = (
        2.0 * abs(est_minus_ref)
        / (abs(g_est_lung) + abs(g_ref_lung) + epsilon)
    )

    ref_lung_flag = threshold_flag(g_ref_lung, threshold)
    ref_heart_flag = threshold_flag(g_ref_heart, threshold)
    mix_flag = threshold_flag(g_mix, threshold)
    est_lung_flag = threshold_flag(g_est_lung, threshold)

    return {
        "number_frequency_bins": int(ref_lung["number_frequency_bins"]),

        # Requested four Gini values.
        "gini_mixed_raw": float(mix["raw"]),
        "gini_mixed": g_mix,
        "gini_ref_lung_raw": float(ref_lung["raw"]),
        "gini_ref_lung": g_ref_lung,
        "gini_ref_heart_raw": float(ref_heart["raw"]),
        "gini_ref_heart": g_ref_heart,
        "gini_est_lung_raw": float(est_lung["raw"]),
        "gini_est_lung": g_est_lung,

        # Requested differences.
        "gini_mix_minus_ref_lung": float(mix_minus_ref),
        "gini_est_minus_ref_lung": float(est_minus_ref),
        "gini_abs_mix_error": float(abs_mix_error),
        "gini_abs_est_error": float(abs_est_error),
        "gini_absolute_error_gap": float(absolute_gap),

        # Direction-preserving companion metric and binary decisions.
        "gini_error_reduction": float(error_reduction),
        "gini_est_closer_to_ref_flag": int(error_reduction > tolerance),
        "gini_est_same_distance_flag": int(abs(error_reduction) <= tolerance),
        "gini_threshold_preserved_flag": int(ref_lung_flag == est_lung_flag),

        # Threshold flags for every signal.
        "gini_threshold": threshold,
        "gini_mixed_ge_threshold": mix_flag,
        "gini_ref_lung_ge_threshold": ref_lung_flag,
        "gini_ref_heart_ge_threshold": ref_heart_flag,
        "gini_est_lung_ge_threshold": est_lung_flag,

        # Existing preservation metrics.
        "gini_retention_ratio": float(retention_ratio),
        "gini_retention_percent": float(100.0 * retention_ratio),
        "gini_symmetric_error": float(symmetric_error),
        "mixed_rms": float(mix["rms"]),
        "reference_lung_rms": float(ref_lung["rms"]),
        "reference_heart_rms": float(ref_heart["rms"]),
        "estimated_lung_rms": float(est_lung["rms"]),

        # Compatibility aliases required by the attached plotting.py module.
        "gini_ref_raw": float(ref_lung["raw"]),
        "gini_ref": g_ref_lung,
        "gini_ref_ge_0_5": ref_lung_flag,
        "gini_sep_raw": float(est_lung["raw"]),
        "gini_sep": g_est_lung,
        "gini_sep_ge_0_5": est_lung_flag,
        "gini_mixed_ge_0_5": mix_flag,
        "gini_change": float(est_minus_ref),
        "gini_abs_change": float(abs_est_error),
        "reference_rms": float(ref_lung["rms"]),
        "separated_rms": float(est_lung["rms"]),
    }

def evaluate(mixture, lung_reference, heart_reference, lung_estimate, sample_rate=4000, *, protocol="refined", config=None):
    """Evaluate four aligned signals; positive error recovery is improvement.

    refined: ONMF protocol in the manuscript; mean: legacy Chebyshev runner.
    """
    if protocol not in ("refined", "mean"):
        raise ValueError("Unknown Gini protocol")
    return compute_gini_metrics(
        mixture, lung_reference, heart_reference, lung_estimate, sample_rate,
        DEFAULT_CONFIG if config is None else config, spectral_gini,
        refined_wheeze_spectrum if protocol == "refined" else mean_magnitude_spectrum,
    )
