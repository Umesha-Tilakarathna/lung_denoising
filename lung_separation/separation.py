"""Common interface for the supplied separation implementations."""
import numpy as np

METHODS = ("chebyshev", "emd_fft", "wavelet", "nmf_dl")
SAMPLE_RATE = 4000


def separate(mixture, method, sample_rate=SAMPLE_RATE):
    """Return (heart estimate, lung estimate) at 4 kHz.

    For Chebyshev and EMD–FFT the heart output is the complementary residual.
    """
    x = np.asarray(mixture, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty mono signal")
    if sample_rate != SAMPLE_RATE:
        raise ValueError("The experimental configuration requires 4000 Hz")
    if method == "chebyshev":
        from .methods.chebyshev import ChebyshevConfig, separate_signal_chebyshev
        heart, lung, _ = separate_signal_chebyshev(x, ChebyshevConfig())
    elif method == "emd_fft":
        from .methods.emd_fft import mondal2017_filter
        heart, lung = mondal2017_filter(x, sr=sample_rate)
    elif method == "wavelet":
        from .methods.wavelet import separate_signal, WTSTNSTConfig
        heart, lung, _ = separate_signal(x, sample_rate, WTSTNSTConfig())
    elif method == "nmf_dl":
        raise NotImplementedError("MCNMF–KS–ECNet code/checkpoints were not supplied. Use precomputed lung estimates for Gini evaluation.")
    else:
        raise ValueError(f"Unknown method: {method}")
    return heart, lung
