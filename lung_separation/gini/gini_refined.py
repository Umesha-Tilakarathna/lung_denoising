"""
ONMF-based wheeze-related spectral distribution for Gini analysis.

Implements the single-pass procedure:
audio -> STFT -> ONMF -> Gini of bases -> median selection
      -> wheeze-related spectrum epsilon(f)

The final Gini of epsilon(f) can then be calculated using spectral_gini().
"""

from __future__ import annotations

from math import gcd

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import resample_poly, stft

def spectral_gini(
    values: ArrayLike,
    *,
    normalize_to_unit: bool = True,
    epsilon: float = 1e-12,
    silence_threshold: float = 1e-10,
) -> tuple[float, float]:
    """Return raw and selected Gini values for a non-negative vector.

    The raw finite-sample form has maximum ``(F - 1) / F``.  The selected
    value is exactly normalized to ``[0, 1]`` unless ``normalize_to_unit`` is
    false.  Near-silent inputs deliberately return ``(nan, nan)``.
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size < 2:
        raise ValueError("Gini calculation requires at least two values.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Gini input contains NaN or infinite values.")
    if np.min(x) < -epsilon:
        raise ValueError("Gini input must be non-negative.")

    x = np.maximum(x, 0.0)
    total = float(np.sum(x))
    if total <= silence_threshold:
        return float("nan"), float("nan")

    ordered = np.sort(x)
    count = ordered.size
    ranks = np.arange(1, count + 1, dtype=np.float64)
    weighted_sum = np.sum((count + 1 - ranks) * ordered)
    raw = ((count + 1) / count) - (2.0 / count) * (weighted_sum / total)
    raw = float(np.clip(raw, 0.0, (count - 1) / count))
    normalized = float(np.clip(raw * count / (count - 1), 0.0, 1.0))
    return raw, normalized if normalize_to_unit else raw


EPS = 1.0e-12


def _raw_gini(values: np.ndarray) -> float:
    """
    Raw finite-sample Gini, corresponding to the form used
    for NMF basis sparsity.
    """
    raw, _ = spectral_gini(
        values,
        normalize_to_unit=False,
        epsilon=EPS,
        silence_threshold=1.0e-10,
    )
    return float(raw)


def _resample(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:

    audio = np.asarray(audio, dtype=np.float64)

    if source_rate == target_rate:
        return audio

    divisor = gcd(int(source_rate), int(target_rate))

    return resample_poly(
        audio,
        target_rate // divisor,
        source_rate // divisor,
    )


def band_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_sample_rate: int = 2048,
    win_length: int = 256,
    hop_length: int = 192,
    n_fft: int = 512,
    f_min: float = 100.0,
    f_max: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Magnitude STFT using the parameters of the
    reference-style wheeze analysis.
    """

    x = np.asarray(audio, dtype=np.float64)

    # Remove DC.
    x = x - np.mean(x)

    # Wavelet runner supplies 4 kHz audio, while this analysis
    # uses 2048 Hz.
    x = _resample(
        x,
        sample_rate,
        target_sample_rate,
    )

    if x.size < win_length:
        raise ValueError(
            "Signal is too short for refined Gini analysis."
        )

    frequencies, _times, spectrum = stft(
        x,
        fs=target_sample_rate,
        window="hamming",
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=n_fft,
        boundary=None,
        padded=False,
    )

    magnitude = np.abs(spectrum)

    band = (
        (frequencies >= f_min)
        & (frequencies <= f_max)
    )

    magnitude = magnitude[band]
    frequencies = frequencies[band]

    if magnitude.shape[0] < 2:
        raise ValueError(
            "Too few frequency bins remain."
        )

    if magnitude.shape[1] < 2:
        raise ValueError(
            "Too few STFT frames remain."
        )

    return magnitude, frequencies


def onmf(
    X: np.ndarray,
    K: int,
    *,
    n_iter: int = 120,
    ortho_weight: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Single-channel KL-NMF with the orthogonality term
    used in the supplied implementation.
    """

    rng = np.random.default_rng(seed)

    F, T = X.shape

    B = rng.random((F, K)) + EPS
    A = rng.random((K, T)) + EPS

    ones = np.ones_like(X)

    for _ in range(n_iter):

        # Update B
        R = X / (B @ A + EPS)

        B *= (
            R @ A.T + ortho_weight * B
        ) / (
            ones @ A.T
            + ortho_weight * B.sum(
                axis=1,
                keepdims=True,
            )
            + EPS
        )

        # Unit-L1 normalization of each basis.
        scale = B.sum(
            axis=0,
            keepdims=True,
        ) + EPS

        B /= scale
        A *= scale.T

        # Update A
        R = X / (B @ A + EPS)

        A *= (
            B.T @ R
        ) / (
            B.T @ ones + EPS
        )

    return B, A


def refined_wheeze_spectrum(
    audio: np.ndarray,
    sample_rate: int,
    config: dict,
) -> tuple[np.ndarray, int]:
    """
    Produce epsilon(f) from ONMF-selected high-sparsity bases.

    Signature intentionally matches mean_magnitude_spectrum():

        spectrum, number_bins =
            refined_wheeze_spectrum(audio, sample_rate, config)

    This allows it to be plugged into the existing wavelet
    evaluation runner with minimal changes.
    """

    settings = config.get(
        "refined_gini",
        {},
    )

    target_sample_rate = int(
        settings.get(
            "target_sample_rate",
            2048,
        )
    )

    win_length = int(
        settings.get(
            "win_length",
            256,
        )
    )

    hop_length = int(
        settings.get(
            "hop_length",
            192,
        )
    )

    n_fft = int(
        settings.get(
            "n_fft",
            512,
        )
    )

    f_min = float(
        settings.get(
            "f_min",
            100.0,
        )
    )

    f_max = float(
        settings.get(
            "f_max",
            1000.0,
        )
    )

    K_max = int(
        settings.get(
            "K_max",
            80,
        )
    )

    n_iter = int(
        settings.get(
            "n_iter",
            120,
        )
    )

    ortho_weight = float(
        settings.get(
            "ortho_weight",
            1.0,
        )
    )

    seed = int(
        settings.get(
            "seed",
            0,
        )
    )

    # -------------------------------------------------------
    # 1. Magnitude spectrogram
    # -------------------------------------------------------

    X, frequencies = band_spectrogram(
        audio,
        sample_rate,
        target_sample_rate=target_sample_rate,
        win_length=win_length,
        hop_length=hop_length,
        n_fft=n_fft,
        f_min=f_min,
        f_max=f_max,
    )

    mean_value = float(np.mean(X))

    if mean_value <= EPS:
        raise ValueError(
            "Near-silent spectrogram."
        )

    # Reference-style normalization.
    X = X / (mean_value + EPS)

    # -------------------------------------------------------
    # 2. Select number of components
    # -------------------------------------------------------

    number_frames = X.shape[1]

    even_number_frames = (
        number_frames
        - number_frames % 2
    )

    K = min(
        K_max,
        even_number_frames,
    )

    if K < 2:
        raise ValueError(
            "Too few STFT frames for ONMF."
        )

    # -------------------------------------------------------
    # 3. ONMF
    # -------------------------------------------------------

    B, A = onmf(
        X,
        K,
        n_iter=n_iter,
        ortho_weight=ortho_weight,
        seed=seed,
    )

    # -------------------------------------------------------
    # 4. Gini of each spectral basis
    # -------------------------------------------------------

    basis_gini = np.asarray(
        [
            _raw_gini(B[:, k])
            for k in range(K)
        ],
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(basis_gini)
    ):
        raise ValueError(
            "Non-finite basis Gini."
        )

    # Median sparsity threshold.
    threshold = float(
        np.median(basis_gini)
    )

    selected = (
        basis_gini >= threshold
    )

    if not np.any(selected):
        raise ValueError(
            "No high-sparsity bases selected."
        )

    # -------------------------------------------------------
    # 5. Construct epsilon(f)
    #
    # X_W = B_W A_W
    #
    # epsilon(f)
    #   = sum_t X_W(f,t)
    #   = B_W sum_t A_W(:,t)
    # -------------------------------------------------------

    activation_sum = np.sum(
        A[selected, :],
        axis=1,
    )

    epsilon_spectrum = (
        B[:, selected]
        @ activation_sum
    )

    epsilon_spectrum = np.maximum(
        epsilon_spectrum,
        0.0,
    )

    return (
        epsilon_spectrum,
        int(epsilon_spectrum.size),
    )