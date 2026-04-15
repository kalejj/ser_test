"""Audio preprocessing: resample to mono 16 kHz, normalize, simple energy VAD."""

from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy import signal


def load_audio_mono(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    """Load file, convert to mono float32 in [-1, 1], resample to target_sr."""
    try:
        data, sr = sf.read(path, always_2d=False)
    except Exception:
        import librosa

        data, sr = librosa.load(path, sr=None, mono=True)
        data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = np.mean(data.astype(np.float64), axis=1)
    data = data.astype(np.float32)
    max_abs = np.max(np.abs(data)) if data.size else 1.0
    if max_abs > 1.0:
        data = data / max_abs
    if sr != target_sr:
        n_out = int(len(data) * target_sr / sr)
        data = signal.resample(data, n_out).astype(np.float32)
        sr = target_sr
    return data, sr


def decode_upload_bytes(raw: bytes, target_sr: int, suffix: str = ".wav") -> tuple[np.ndarray, int]:
    """Write bytes to a temp file and load (soundfile/librosa)."""
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(raw)
        path = f.name
    try:
        return load_audio_mono(path, target_sr)
    finally:
        os.unlink(path)


def peak_normalize(x: np.ndarray, peak: float = 0.99) -> np.ndarray:
    if x.size == 0:
        return x
    m = float(np.max(np.abs(x)))
    if m < 1e-8:
        return x
    return (x / m * peak).astype(np.float32)


def frame_energy_db(x: np.ndarray, frame_len: int = 512, hop: int = 256) -> np.ndarray:
    if x.size < frame_len:
        return np.array([-80.0], dtype=np.float32)
    n = 1 + (len(x) - frame_len) // hop
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        frame = x[i * hop : i * hop + frame_len]
        rms = float(np.sqrt(np.mean(frame**2) + 1e-12))
        out[i] = 20.0 * np.log10(max(rms, 1e-10))
    return out


def speech_ratio(
    x: np.ndarray,
    sr: int,
    energy_threshold_db: float = -35.0,
    frame_len: int = 512,
) -> float:
    """Fraction of frames above energy threshold (crude VAD proxy)."""
    hop = frame_len // 2
    e = frame_energy_db(x, frame_len=frame_len, hop=hop)
    if e.size == 0:
        return 0.0
    return float(np.mean(e > energy_threshold_db))


def prepare_window_for_model(x: np.ndarray, sr: int, vad_energy_db: float) -> tuple[np.ndarray, float]:
    """Normalize window and return speech ratio for confidence."""
    x = peak_normalize(x)
    sr = int(sr)
    ratio = speech_ratio(x, sr, energy_threshold_db=vad_energy_db)
    return x, ratio
