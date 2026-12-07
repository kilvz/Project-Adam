"""Raw-signal front ends for the sensory encoders.

The VAE encoders take fixed-size feature vectors (2048 for vision, 1024 for
audio). These helpers produce those vectors from actual signals, so the
vision/audio path is no longer interface-only:

  * image  -> grayscale 64x32 pixels (2048 floats in [0, 1])
  * audio  -> 32 frames x 32 log-spaced spectral bands (1024 floats in [0, 1])

Both are deliberately dependency-light: Pillow for images (optional), numpy
and the stdlib `wave` module for audio. They are front ends, not feature
learners; the VAE is what learns the latent code.
"""
from __future__ import annotations

import io
import wave

import numpy as np

IMAGE_SIZE = (64, 32)          # width, height -> 2048 features
AUDIO_FEATURES = 1024          # 32 frames x 32 bands
_N_FFT = 512


def image_to_features(source, size=IMAGE_SIZE) -> np.ndarray:
    """Convert a path, bytes, file-like object or PIL image to 2048 floats."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "Pillow is required for raw image input: pip install pillow"
        ) from exc

    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(source)))
    elif isinstance(source, str):
        img = Image.open(source)
    else:
        img = source
    img = img.convert("L").resize(size, Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32).reshape(-1) / 255.0)


def read_wav(path):
    """Read a PCM WAV file or bytes -> (mono float32 samples, sample_rate)."""
    source = io.BytesIO(bytes(path)) if isinstance(path, (bytes, bytearray)) else path
    with wave.open(source, "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        raw = wav.readframes(wav.getnframes())
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    peak = float(np.abs(x).max()) if x.size else 1.0
    return x / max(peak, 1e-6), sample_rate


def audio_to_features(samples, sample_rate: int = 16000,
                      n_frames: int = 32, n_bands: int = 32,
                      n_fft: int = _N_FFT) -> np.ndarray:
    """Log-spaced spectral summary of a waveform -> 1024 floats in [0, 1]."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))

    hop = max(1, (x.size - n_fft) // max(n_frames - 1, 1))
    starts = [min(i * hop, x.size - n_fft) for i in range(n_frames)]
    frames = np.stack([x[s:s + n_fft] for s in starts])
    window = np.hanning(n_fft).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1))       # (frames, n_fft/2+1)

    edges = np.linspace(0, spectrum.shape[1], n_bands + 1).astype(int)
    bands = np.stack([
        spectrum[:, edges[b]:max(edges[b] + 1, edges[b + 1])].mean(axis=1)
        for b in range(n_bands)
    ], axis=1)

    feats = np.log1p(bands).reshape(-1)
    span = float(feats.max() - feats.min())
    if span > 0:
        feats = (feats - feats.min()) / span
    target = n_frames * n_bands
    if feats.size < target:
        feats = np.pad(feats, (0, target - feats.size))
    return feats[:target].astype(np.float32)
