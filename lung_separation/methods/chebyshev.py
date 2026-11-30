"""Chebyshev separation core extracted from the direct evaluation runner."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.signal import cheby1, sosfiltfilt

SAMPLE_RATE = 4000
F_LOW = 20.0
F_HIGH = 1600.0
RIPPLE_DB = 0.5
FILTER_ORDER = 6

@dataclass(frozen=True)
class ChebyshevConfig:
    """Configuration for the Chebyshev Type-I band-pass baseline."""

    sample_rate: int = SAMPLE_RATE
    f_low: float = F_LOW
    f_high: float = F_HIGH
    ripple_db: float = RIPPLE_DB
    order: int = FILTER_ORDER

    def validate(self) -> None:
        """Validate filter settings before processing the dataset."""
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")

        if self.f_low <= 0:
            raise ValueError("f_low must be greater than 0 Hz.")

        if self.f_high <= self.f_low:
            raise ValueError("f_high must be greater than f_low.")

        if self.ripple_db <= 0:
            raise ValueError("ripple_db must be positive.")

        if self.order <= 0:
            raise ValueError("order must be a positive integer.")

        nyquist = self.sample_rate / 2.0
        if self.f_low >= nyquist:
            raise ValueError(
                f"f_low={self.f_low} Hz must be below Nyquist "
                f"({nyquist} Hz)."
            )


# =====================================================================
# FILTER AND SEPARATION FUNCTIONS
# =====================================================================


def cheby_bandpass_filter(
    x: np.ndarray,
    fs: int,
    f_low: float = 20.0,
    f_high: float = 1600.0,
    ripple_db: float = 0.5,
    order: int = 6,
) -> np.ndarray:
    """
    Apply a zero-phase Chebyshev Type-I band-pass filter.

    The implementation follows the supplied baseline: the filter is designed
    in second-order-section form and applied using ``sosfiltfilt``.

    Parameters
    ----------
    x:
        Input heart-lung sound mixture.
    fs:
        Sampling frequency in Hz.
    f_low:
        Lower cutoff frequency in Hz.
    f_high:
        Upper cutoff frequency in Hz.
    ripple_db:
        Allowed passband ripple in dB.
    order:
        Chebyshev filter order.

    Returns
    -------
    np.ndarray
        Band-passed signal, treated as the estimated lung sound.
    """
    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1:
        x = np.ravel(x)

    if x.size == 0:
        raise ValueError("The input signal is empty.")

    nyquist = fs / 2.0

    if f_high >= nyquist:
        f_high = 0.99 * nyquist

    wn = [f_low / nyquist, f_high / nyquist]

    sos = cheby1(
        N=order,
        rp=ripple_db,
        Wn=wn,
        btype="bandpass",
        output="sos",
    )

    y_filt = sosfiltfilt(sos, x)
    return np.asarray(y_filt, dtype=np.float32)


def separate_signal_chebyshev(
    mixture: np.ndarray,
    config: ChebyshevConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Estimate lung and heart signals using the Chebyshev baseline.

    Returns
    -------
    hs_est, ls_est, diagnostics
        Estimated heart signal, estimated lung signal, and processing details.
    """
    mixture = np.asarray(mixture, dtype=np.float64).reshape(-1)

    start_time = time.perf_counter()

    ls_est = cheby_bandpass_filter(
        mixture,
        fs=config.sample_rate,
        f_low=config.f_low,
        f_high=config.f_high,
        ripple_db=config.ripple_db,
        order=config.order,
    ).astype(np.float64)

    # Complementary residual required by the two-source evaluation workflow.
    hs_est = mixture - ls_est

    processing_time_s = time.perf_counter() - start_time

    reconstructed = hs_est + ls_est
    residual = mixture - reconstructed
    eps = np.finfo(np.float64).eps

    diagnostics = {
        "processing_time_s": float(processing_time_s),
        "effective_f_high_hz": float(
            min(config.f_high, 0.99 * (config.sample_rate / 2.0))
        ),
        "relative_l2_reconstruction_error": float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(mixture), eps)
        ),
        "relative_l1_reconstruction_error": float(
            np.sum(np.abs(residual))
            / max(np.sum(np.abs(mixture)), eps)
        ),
    }

    return (
        np.asarray(hs_est, dtype=np.float32),
        np.asarray(ls_est, dtype=np.float32),
        diagnostics,
    )
