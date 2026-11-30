"""
wtst_nst_core.py

Core WTST-NST heart/lung separation only.

This module intentionally contains no dataset traversal, WAV loading,
output saving, argparse, or command-line entry point. Those responsibilities
belong to the separate dataset/evaluation runner.

Dependencies:
    pip install numpy pywavelets
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pywt


@dataclass(frozen=True)
class WTSTNSTConfig:
    sample_rate: int = 4000
    window_size: int = 4096
    overlap: float = 0.50

    wavelet_name: str = "db4"
    threshold_factor: float = 2.7
    stopping_tolerance: float = 1e-5

    # Safety guard only; stopping is normally controlled by stopping_tolerance.
    max_iterations: int = 100

    # None means: use the maximum boundary-safe level.
    decomposition_level: int | None = None

    dwt_mode: str = "periodization"
    blend_mode: str = "hann"
    use_paper_r0: bool = True
    epsilon: float = 1e-12

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.window_size < 16:
            raise ValueError("window_size must be at least 16.")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must satisfy 0 <= overlap < 1.")
        if self.threshold_factor <= 0:
            raise ValueError("threshold_factor must be positive.")
        if self.stopping_tolerance <= 0:
            raise ValueError("stopping_tolerance must be positive.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if self.decomposition_level is not None and self.decomposition_level < 1:
            raise ValueError("decomposition_level must be None or at least 1.")
        if self.blend_mode not in {"hann", "uniform"}:
            raise ValueError("blend_mode must be 'hann' or 'uniform'.")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        pywt.Wavelet(self.wavelet_name)

        if self.dwt_mode not in pywt.Modes.modes:
            raise ValueError(
                f"Unsupported dwt_mode '{self.dwt_mode}'. "
                f"Available modes: {pywt.Modes.modes}"
            )


@dataclass
class FrameDiagnostics:
    frame_index: int
    decomposition_level: int
    iterations_run: int
    converged: bool
    final_stopping_error: float
    final_residual_energy: float
    relative_l2_reconstruction_error: float
    relative_l1_reconstruction_error: float


@dataclass
class SignalDiagnostics:
    sample_rate: int
    input_samples: int
    window_size: int
    hop_size: int
    overlap: float
    number_of_frames: int

    wavelet_name: str
    wavelet_filter_length: int
    decomposition_level: int
    threshold_factor: float
    stopping_tolerance: float
    max_iterations: int
    blend_mode: str

    converged_frames: int
    relative_l2_reconstruction_error: float
    relative_l1_reconstruction_error: float

    frame_diagnostics: list[FrameDiagnostics]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_decomposition_level(
    frame_length: int,
    wavelet: pywt.Wavelet,
    requested_level: int | None,
) -> int:
    """Return a valid boundary-safe decomposition level."""
    safe_level = pywt.dwt_max_level(
        data_len=frame_length,
        filter_len=wavelet.dec_len,
    )

    if safe_level < 1:
        raise ValueError(
            f"Frame length {frame_length} is too short for wavelet "
            f"'{wavelet.name}' with filter length {wavelet.dec_len}."
        )

    if requested_level is None:
        return safe_level

    level = int(requested_level)

    if level > safe_level:
        raise ValueError(
            f"Requested decomposition level {level}, but the maximum "
            f"boundary-safe level is {safe_level} for a {frame_length}-sample "
            f"frame with wavelet '{wavelet.name}'."
        )

    return level


def separate_frame(
    frame: np.ndarray,
    config: WTSTNSTConfig,
    *,
    frame_index: int = 0,
) -> tuple[np.ndarray, np.ndarray, FrameDiagnostics]:
    """
    Separate one frame into an estimated heart component and lung residual.

    Stopping criterion:
        abs(mean(R_(k-1)^2) - mean(R_k^2)) < stopping_tolerance
    """
    config.validate()

    x = np.asarray(frame, dtype=np.float64).reshape(-1)

    if x.size == 0:
        raise ValueError("The input frame is empty.")

    wavelet = pywt.Wavelet(config.wavelet_name)

    level = _resolve_decomposition_level(
        frame_length=x.size,
        wavelet=wavelet,
        requested_level=config.decomposition_level,
    )

    scale = float(np.max(np.abs(x)))

    if scale <= config.epsilon:
        zeros = np.zeros_like(x)

        diagnostics = FrameDiagnostics(
            frame_index=frame_index,
            decomposition_level=level,
            iterations_run=0,
            converged=True,
            final_stopping_error=0.0,
            final_residual_energy=0.0,
            relative_l2_reconstruction_error=0.0,
            relative_l1_reconstruction_error=0.0,
        )

        return zeros, zeros, diagnostics

    normalized_input = x / scale
    residual = normalized_input.copy()
    cumulative_heart = np.zeros_like(residual)

    previous_residual_energy = (
        0.0
        if config.use_paper_r0
        else float(np.mean(residual**2))
    )

    converged = False
    stopping_error = math.inf
    current_residual_energy = float(np.mean(residual**2))
    relative_l2_error = math.inf
    relative_l1_error = math.inf
    iterations_run = 0

    for iteration in range(1, config.max_iterations + 1):
        coefficients = pywt.wavedec(
            residual,
            wavelet=wavelet,
            mode=config.dwt_mode,
            level=level,
        )

        approximation = coefficients[0]
        details = coefficients[1:]

        coherent_coefficients = [np.zeros_like(approximation)]
        residual_coefficients = [approximation.copy()]

        for detail in details:
            sigma = float(np.std(detail, ddof=0))
            threshold = config.threshold_factor * sigma
            large_mask = np.abs(detail) > threshold

            coherent_coefficients.append(
                np.where(large_mask, detail, 0.0)
            )
            residual_coefficients.append(
                np.where(large_mask, 0.0, detail)
            )

        coherent_component = pywt.waverec(
            coherent_coefficients,
            wavelet=wavelet,
            mode=config.dwt_mode,
        )[: x.size]

        new_residual = pywt.waverec(
            residual_coefficients,
            wavelet=wavelet,
            mode=config.dwt_mode,
        )[: x.size]

        cumulative_heart += coherent_component

        current_residual_energy = float(np.mean(new_residual**2))
        stopping_error = abs(
            previous_residual_energy - current_residual_energy
        )

        reconstructed = cumulative_heart + new_residual
        difference = normalized_input - reconstructed

        relative_l2_error = float(
            np.linalg.norm(difference)
            / (np.linalg.norm(normalized_input) + config.epsilon)
        )
        relative_l1_error = float(
            np.sum(np.abs(difference))
            / (np.sum(np.abs(normalized_input)) + config.epsilon)
        )

        residual = new_residual
        previous_residual_energy = current_residual_energy
        iterations_run = iteration

        if stopping_error < config.stopping_tolerance:
            converged = True
            break

    estimated_heart = cumulative_heart * scale
    denoised_lung = residual * scale

    diagnostics = FrameDiagnostics(
        frame_index=frame_index,
        decomposition_level=level,
        iterations_run=iterations_run,
        converged=converged,
        final_stopping_error=float(stopping_error),
        final_residual_energy=float(current_residual_energy),
        relative_l2_reconstruction_error=float(relative_l2_error),
        relative_l1_reconstruction_error=float(relative_l1_error),
    )

    return estimated_heart, denoised_lung, diagnostics


def _make_blend_window(config: WTSTNSTConfig) -> np.ndarray:
    if config.blend_mode == "hann":
        return np.hanning(config.window_size).astype(np.float64)

    return np.ones(config.window_size, dtype=np.float64)


def separate_signal(
    signal: np.ndarray,
    sample_rate: int,
    config: WTSTNSTConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, SignalDiagnostics]:
    """Separate one complete mixed signal using overlapping frames."""
    if config is None:
        config = WTSTNSTConfig()

    config.validate()

    if int(sample_rate) != config.sample_rate:
        raise ValueError(
            f"Expected {config.sample_rate} Hz input, received {sample_rate} Hz."
        )

    x = np.asarray(signal, dtype=np.float64).squeeze()

    if x.ndim != 1:
        raise ValueError("signal must be one-dimensional.")
    if x.size == 0:
        raise ValueError("signal is empty.")

    hop_size = int(
        round(config.window_size * (1.0 - config.overlap))
    )

    if hop_size < 1:
        raise ValueError(
            "The selected overlap produces a hop below one sample."
        )

    blend_window = _make_blend_window(config)

    side_padding = config.window_size - hop_size
    pad_mode = "reflect" if x.size > 1 else "edge"

    padded = np.pad(
        x,
        (side_padding, side_padding),
        mode=pad_mode,
    )

    if padded.size <= config.window_size:
        number_of_frames = 1
    else:
        number_of_frames = (
            int(
                np.ceil(
                    (padded.size - config.window_size) / hop_size
                )
            )
            + 1
        )

    total_covered_length = (
        (number_of_frames - 1) * hop_size
        + config.window_size
    )

    right_padding = total_covered_length - padded.size

    if right_padding > 0:
        padded = np.pad(
            padded,
            (0, right_padding),
            mode=pad_mode,
        )

    heart_accumulator = np.zeros_like(padded)
    lung_accumulator = np.zeros_like(padded)
    weight_accumulator = np.zeros_like(padded)

    frame_diagnostics: list[FrameDiagnostics] = []

    for frame_index in range(number_of_frames):
        start = frame_index * hop_size
        stop = start + config.window_size
        raw_frame = padded[start:stop]

        heart_frame, lung_frame, diagnostics = separate_frame(
            raw_frame,
            config,
            frame_index=frame_index,
        )

        heart_accumulator[start:stop] += (
            blend_window * heart_frame
        )
        lung_accumulator[start:stop] += (
            blend_window * lung_frame
        )
        weight_accumulator[start:stop] += blend_window

        frame_diagnostics.append(diagnostics)

    valid = weight_accumulator > config.epsilon

    estimated_heart_padded = np.zeros_like(padded)
    denoised_lung_padded = np.zeros_like(padded)

    estimated_heart_padded[valid] = (
        heart_accumulator[valid]
        / weight_accumulator[valid]
    )
    denoised_lung_padded[valid] = (
        lung_accumulator[valid]
        / weight_accumulator[valid]
    )

    estimated_heart = estimated_heart_padded[
        side_padding : side_padding + x.size
    ]
    denoised_lung = denoised_lung_padded[
        side_padding : side_padding + x.size
    ]

    reconstruction_difference = (
        x - (estimated_heart + denoised_lung)
    )

    relative_l2_error = float(
        np.linalg.norm(reconstruction_difference)
        / (np.linalg.norm(x) + config.epsilon)
    )
    relative_l1_error = float(
        np.sum(np.abs(reconstruction_difference))
        / (np.sum(np.abs(x)) + config.epsilon)
    )

    wavelet = pywt.Wavelet(config.wavelet_name)

    resolved_level = _resolve_decomposition_level(
        frame_length=config.window_size,
        wavelet=wavelet,
        requested_level=config.decomposition_level,
    )

    diagnostics = SignalDiagnostics(
        sample_rate=int(sample_rate),
        input_samples=int(x.size),
        window_size=config.window_size,
        hop_size=hop_size,
        overlap=config.overlap,
        number_of_frames=number_of_frames,

        wavelet_name=config.wavelet_name,
        wavelet_filter_length=wavelet.dec_len,
        decomposition_level=resolved_level,
        threshold_factor=config.threshold_factor,
        stopping_tolerance=config.stopping_tolerance,
        max_iterations=config.max_iterations,
        blend_mode=config.blend_mode,

        converged_frames=sum(
            item.converged
            for item in frame_diagnostics
        ),

        relative_l2_reconstruction_error=
            relative_l2_error,

        relative_l1_reconstruction_error=
            relative_l1_error,

        frame_diagnostics=frame_diagnostics,
    )

    return estimated_heart, denoised_lung, diagnostics
