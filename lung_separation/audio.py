"""Mono WAV I/O; no peak normalization or PCM quantization of estimates."""
from pathlib import Path
import numpy as np
import soundfile as sf


def load_audio(path, sample_rate=4000):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != sample_rate:
        # Match the source runners' librosa resampling for non-4-kHz audio.
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=sample_rate)
    return x


def save_audio(path, x, sample_rate=4000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(x, dtype=np.float32), sample_rate, subtype="FLOAT")
