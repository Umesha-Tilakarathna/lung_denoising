"""STFT spectrum extraction for the Gini statistic."""

from __future__ import annotations

import numpy as np
from scipy import signal


def mean_magnitude_spectrum(audio: np.ndarray, sample_rate: int, config: dict) -> tuple[np.ndarray, int]:
    stft_config = config["stft"]
    n_fft = int(stft_config["n_fft"])
    if audio.size < n_fft:
        raise ValueError("too_short")
    frequencies, _times, spectrum = signal.stft(
        audio,
        fs=sample_rate,
        window=stft_config.get("window", "hann"),
        nperseg=int(stft_config.get("win_length", n_fft)),
        noverlap=int(stft_config.get("win_length", n_fft)) - int(stft_config["hop_length"]),
        nfft=n_fft,
        boundary=None,
        padded=False,
    )
    if spectrum.shape[1] == 0:
        raise ValueError("No valid STFT frames")
    magnitude = np.abs(spectrum) ** float(stft_config.get("magnitude_power", 1.0))
    band = (frequencies >= float(config["frequency_band"]["f_min"])) & (frequencies <= float(config["frequency_band"]["f_max"]))
    if int(np.sum(band)) < 2:
        raise ValueError("Fewer than two frequency bins remain in the selected band")
    values = magnitude[band]
    aggregation = config.get("spectrum_aggregation", "mean")
    if aggregation == "mean":
        return np.mean(values, axis=1), int(np.sum(band))
    if aggregation == "sum":
        return np.sum(values, axis=1), int(np.sum(band))
    raise ValueError(f"Unsupported spectrum aggregation: {aggregation}")
