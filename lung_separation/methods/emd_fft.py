"""
Mondal 2017 — Lung Sound Enhancement via EMD + FFT Prediction.

Implements the full pipeline from:
  Mondal, Banerjee, Somkuwar (2017). "Enhancement of lung sounds based on
  empirical mode decomposition and fourier transform algorithm."
  Computer Methods and Programs in Biomedicine.

Pipeline:
  1. EMD decomposition → IMFs
  2. Heart sound localization via Hilbert Heron Algorithm (HHA)
  3. Remove HS segments from each IMF
  4. FFT-based prediction to fill the gaps
  5. XOR merge and reconstruction
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import (
    argrelextrema,
    butter,
    filtfilt,
    hilbert,
    resample_poly,
)

# ── Paper constants ──────────────────────────────────────────────────────────
TARGET_SR = 4000
BUTTERWORTH_ORDER = 10
BUTTERWORTH_CUTOFF = 150       # Hz — LPF cutoff for HS detection
HP_FORWARD_MS = 100            # HS boundary forward extension (ms)
HP_BACKWARD_MS = 50            # HS boundary backward extension (ms)
FFT_SIZE = 256                 # sub-segment size for FFT prediction
MAX_IMFS = 12
NSD_THRESHOLD = 0.3            # sifting stopping criterion (paper: 0.2–0.3)
MAX_SIFT_ITERATIONS = 200

# ── Optional bandpass (not in the original paper, but useful for raw data) ──
BANDPASS_LOW = 120
BANDPASS_HIGH = 1800


# ═════════════════════════════════════════════════════════════════════════════
# EMD
# ═════════════════════════════════════════════════════════════════════════════

try:
    from PyEMD import EMD as _EMD_class
    _EMD_MODE = "class"
except ImportError:
    _EMD_MODE = "fallback"


def _scipy_emd_fallback(signal: np.ndarray, max_imfs: int = MAX_IMFS) -> np.ndarray:
    """Minimal EMD via iterative cubic-spline sifting (scipy only)."""

    def _sift(residual: np.ndarray, max_iter: int = 10) -> np.ndarray:
        x = np.arange(len(residual))
        h = residual.copy()
        for _ in range(max_iter):
            max_idx = argrelextrema(h, np.greater, order=2)[0]
            min_idx = argrelextrema(h, np.less, order=2)[0]
            if len(max_idx) < 4 or len(min_idx) < 4:
                break
            max_idx = np.concatenate([[0], max_idx, [len(h) - 1]])
            min_idx = np.concatenate([[0], min_idx, [len(h) - 1]])
            upper = CubicSpline(max_idx, h[max_idx])(x)
            lower = CubicSpline(min_idx, h[min_idx])(x)
            mean_env = (upper + lower) / 2.0
            h = h - mean_env
            if np.mean(mean_env ** 2) < 0.01 * np.mean(h ** 2):
                break
        return h

    imf_list = []
    residual = signal.copy()
    for _ in range(max_imfs):
        if np.max(np.abs(residual)) < 1e-10:
            break
        imf = _sift(residual)
        residual = residual - imf
        imf_list.append(imf)
    imf_list.append(residual)
    return np.stack(imf_list, axis=0)


def decompose_emd(signal: np.ndarray, max_imfs: int = MAX_IMFS) -> List[np.ndarray]:
    """Decompose a signal into IMFs using EMD (Section II of the paper)."""
    sig = signal.astype(np.float64)
    try:
        if _EMD_MODE == "class":
            emd = _EMD_class()
            emd.MAX_ITERATION = MAX_SIFT_ITERATIONS
            imfs = emd.emd(sig, max_imf=max_imfs)
        else:
            imfs = _scipy_emd_fallback(sig, max_imfs)
        imf_list = [imf for imf in imfs if len(imf) == len(signal)]
        if not imf_list:
            raise ValueError("No valid IMFs produced.")
        return imf_list
    except Exception:
        return [signal.copy()]


# ═════════════════════════════════════════════════════════════════════════════
# Hilbert Heron Algorithm (HHA) — Section III-B
# ═════════════════════════════════════════════════════════════════════════════

def _normalize(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    peak = np.max(np.abs(signal))
    if peak < 1e-10:
        return signal.copy(), 1.0
    return signal / peak, float(peak)


def _butterworth_lowpass(signal: np.ndarray, sr: int,
                         cutoff: float = BUTTERWORTH_CUTOFF,
                         order: int = BUTTERWORTH_ORDER) -> np.ndarray:
    nyq = sr / 2.0
    norm = min(cutoff / nyq, 0.999)
    b, a = butter(order, norm, btype='low')
    min_len = 3 * max(len(a), len(b))
    if len(signal) < min_len:
        return signal.copy()
    return filtfilt(b, a, signal)


def _hilbert_envelope(signal: np.ndarray) -> np.ndarray:
    return np.abs(hilbert(signal))


def _smooth(signal: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    window_size = max(1, int(0.02 * sr))  # 20 ms
    kernel = np.ones(window_size) / window_size
    return np.convolve(signal, kernel, mode='same')


def _detect_peaks(envelope: np.ndarray, sr: int = TARGET_SR,
                  min_distance_ms: float = 200.0) -> np.ndarray:
    """Detect local maxima via first-derivative sign changes (Algorithm 1, step 4)."""
    min_dist = max(1, int(min_distance_ms * sr / 1000))
    derivative = np.diff(envelope)
    sign_change = (derivative[:-1] >= 0) & (derivative[1:] < 0)
    candidates = np.where(sign_change)[0] + 1

    if len(candidates) == 0:
        return candidates

    sorted_by_amp = candidates[np.argsort(envelope[candidates])[::-1]]
    kept = []
    for pk in sorted_by_amp:
        if not kept or all(abs(pk - k) >= min_dist for k in kept):
            kept.append(int(pk))
    return np.sort(np.array(kept, dtype=int))


def _herons_area(p1: Tuple[float, float], p2: Tuple[float, float],
                 p3: Tuple[float, float]) -> float:
    """Triangle area via Heron's formula (Algorithm 1, step 5)."""
    a = math.dist(p1, p2)
    b = math.dist(p2, p3)
    c = math.dist(p1, p3)
    s = (a + b + c) / 2.0
    return math.sqrt(max(s * (s - a) * (s - b) * (s - c), 0.0))


def _select_peaks_heron(candidates: np.ndarray, envelope: np.ndarray,
                        sr: int = TARGET_SR,
                        area_threshold_percentile: float = 50.0) -> np.ndarray:
    """Select genuine HS peaks using Heron's triangle area criterion."""
    if len(candidates) == 0:
        return candidates
    window = max(1, int(0.05 * sr))  # 50 ms
    areas = []
    for pk in candidates:
        left = max(0, pk - window)
        right = min(len(envelope) - 1, pk + window)
        area = _herons_area(
            (float(left), float(envelope[left])),
            (float(pk), float(envelope[pk])),
            (float(right), float(envelope[right])),
        )
        areas.append(area)
    areas = np.array(areas)
    threshold = np.percentile(areas, area_threshold_percentile)
    return candidates[areas > threshold]


def detect_hs_peaks(signal: np.ndarray, sr: int = TARGET_SR,
                    lp_cutoff: float = BUTTERWORTH_CUTOFF,
                    area_threshold_percentile: float = 50.0) -> np.ndarray:
    """Full HHA pipeline (Algorithm 1): normalize → LPF → Hilbert → peaks → Heron."""
    normed, _ = _normalize(signal)
    lp = _butterworth_lowpass(normed, sr, lp_cutoff)
    envelope = _hilbert_envelope(lp)
    smoothed = _smooth(envelope, sr)
    candidates = _detect_peaks(smoothed, sr)
    return _select_peaks_heron(candidates, smoothed, sr, area_threshold_percentile)


def estimate_hs_boundaries(hs_peaks: np.ndarray, sr: int,
                           forward_ms: float = HP_FORWARD_MS,
                           backward_ms: float = HP_BACKWARD_MS,
                           signal_len: Optional[int] = None) -> List[Tuple[int, int]]:
    """Boundary estimation (Algorithm 2): extend each peak ±backward/forward ms."""
    if len(hs_peaks) == 0:
        return []
    fwd = int(forward_ms * sr / 1000)
    bwd = int(backward_ms * sr / 1000)
    raw = []
    for pk in hs_peaks:
        start = max(0, int(pk) - bwd)
        end = int(pk) + fwd
        if signal_len is not None:
            end = min(signal_len - 1, end)
        raw.append((start, end))
    raw.sort(key=lambda x: x[0])
    merged = [raw[0]]
    for start, end in raw[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


# ═════════════════════════════════════════════════════════════════════════════
# FFT-Based Missing Sample Prediction — Section III-C
# ═════════════════════════════════════════════════════════════════════════════

def _xor_merge(resultant: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """XOR merge (Section III-D, Tables I–II): fill gaps only."""
    merged = resultant.copy()
    gap_mask = (np.abs(resultant) < 1e-12) & (np.abs(predicted) > 1e-12)
    merged[gap_mask] = predicted[gap_mask]
    return merged


def predict_missing_fft(resultant: np.ndarray,
                        boundaries: List[Tuple[int, int]],
                        fft_size: int = FFT_SIZE) -> np.ndarray:
    """FFT-based gap filling (Algorithm 4 + Criteria 1–3)."""
    predicted = np.zeros_like(resultant)
    n = len(resultant)

    for gap_start, gap_end in boundaries:
        gap_len = gap_end - gap_start + 1
        if gap_len <= 0:
            continue

        sp_start = max(0, gap_start - fft_size)
        sp_neighbors = resultant[sp_start:gap_start]
        ep_start = gap_end + 1
        ep_end = min(n, gap_end + 1 + fft_size)
        ep_neighbors = resultant[ep_start:ep_end]

        SP_fft = np.fft.fft(sp_neighbors, n=fft_size) if len(sp_neighbors) > 0 else np.zeros(fft_size, dtype=complex)
        EP_fft = np.fft.fft(ep_neighbors, n=fft_size) if len(ep_neighbors) > 0 else np.zeros(fft_size, dtype=complex)

        n_subseg = max(1, math.ceil(gap_len / fft_size))
        predicted_gap = np.zeros(gap_len)

        for j in range(n_subseg):
            seg_start = j * fft_size
            seg_end = min(seg_start + fft_size, gap_len)
            seg_len = seg_end - seg_start

            w = (j / (n_subseg - 1)) if n_subseg > 1 else 0.5

            if j == 0:
                mixed_fft = SP_fft
            elif j == n_subseg - 1:
                mixed_fft = EP_fft
            else:
                mixed_fft = (1.0 - w) * SP_fft + w * EP_fft

            predicted_gap[seg_start:seg_end] = np.real(np.fft.ifft(mixed_fft))[:seg_len]

        predicted[gap_start:gap_end + 1] = predicted_gap

    return _xor_merge(resultant, predicted)


# ═════════════════════════════════════════════════════════════════════════════
# Full Enhancement Pipeline — Section III
# ═════════════════════════════════════════════════════════════════════════════

def enhance_lung_sound(
    signal: np.ndarray,
    sr: int = TARGET_SR,
    max_imfs: int = MAX_IMFS,
    lp_cutoff: float = BUTTERWORTH_CUTOFF,
    forward_ms: float = HP_FORWARD_MS,
    backward_ms: float = HP_BACKWARD_MS,
    fft_size: int = FFT_SIZE,
    area_threshold_percentile: float = 50.0,
) -> Tuple[np.ndarray, Dict]:
    """
    Full Mondal 2017 pipeline.

    Returns (enhanced_ls, metadata_dict).
    """
    t0 = time.time()
    n_samples = len(signal)

    if n_samples < 2 * fft_size:
        return signal.copy(), {
            "num_imfs": 0, "num_hs_events": 0,
            "total_hs_duration_ms": 0.0, "processing_time": 0.0,
            "fallback": True,
        }

    # Step 1: normalize
    normed, scale = _normalize(signal)

    # Step 2: EMD decomposition
    imfs = decompose_emd(normed, max_imfs)

    # Step 3: detect HS peaks and boundaries
    hs_peaks = detect_hs_peaks(normed, sr, lp_cutoff, area_threshold_percentile)
    boundaries = estimate_hs_boundaries(hs_peaks, sr, forward_ms, backward_ms, n_samples)

    # Step 4: zero out HS segments in each IMF
    hs_mask = np.zeros(n_samples, dtype=bool)
    for start, end in boundaries:
        hs_mask[start:end + 1] = True

    hs_free_imfs = []
    for imf in imfs:
        imf_free = imf.copy()
        imf_free[hs_mask] = 0.0
        hs_free_imfs.append(imf_free)

    # Step 5: sum HS-free IMFs → resultant signal with gaps
    resultant = np.sum(np.stack(hs_free_imfs, axis=0), axis=0)

    # Step 6: FFT-based gap prediction
    if boundaries:
        enhanced_normed = predict_missing_fft(resultant, boundaries, fft_size)
    else:
        enhanced_normed = resultant

    # Step 7: denormalize
    enhanced = enhanced_normed * scale

    metadata = {
        "num_imfs": len(imfs),
        "num_hs_events": len(boundaries),
        "total_hs_duration_ms": int(np.sum(hs_mask)) / sr * 1000,
        "processing_time": time.time() - t0,
        "fallback": False,
    }
    return enhanced, metadata


def mondal2017_filter(mix: np.ndarray, sr: int = TARGET_SR,
                      **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience wrapper matching the interface of classical_filters.

    Returns (estimated_hs, estimated_ls).
    """
    estimated_ls, _ = enhance_lung_sound(mix, sr, **kwargs)
    n = min(len(mix), len(estimated_ls))
    estimated_hs = mix[:n] - estimated_ls[:n]
    return estimated_hs.astype(np.float32), estimated_ls[:n].astype(np.float32)
