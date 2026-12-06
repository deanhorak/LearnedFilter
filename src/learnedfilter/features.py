"""Frozen reference signal path. See docs/protocol.md for numerical conventions."""

import wave
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
SAMPLES = 16_000
WINDOW = 400
HOP = 160
FFT = 512
MELS = 40
FRAMES = 98
LOG_FLOOR = 1e-6


def read_pcm(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono 16-bit PCM: {path}")
        if audio.getcomptype() != "NONE":
            raise ValueError(f"Compressed WAV is unsupported: {path}")
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def hann_window() -> np.ndarray:
    # Periodic Hann: the paper does not choose periodic versus symmetric.
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)


def mel_matrix() -> np.ndarray:
    # HTK mel spacing, triangles in Hz, peak normalization, no area normalization.
    mel_edges = np.linspace(
        2595 * np.log10(1 + 20 / 700), 2595 * np.log10(1 + 7600 / 700), MELS + 2
    )
    edges = 700 * (10 ** (mel_edges / 2595) - 1)
    bins = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    rising = (bins[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - bins[None, :]) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


def log_mel(pcm: np.ndarray) -> np.ndarray:
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("PCM must be a finite mono vector")
    resident = np.zeros(SAMPLES, dtype=np.float32)
    resident[: min(len(pcm), SAMPLES)] = pcm[:SAMPLES]
    frames = np.lib.stride_tricks.sliding_window_view(resident, WINDOW)[::HOP]
    spectrum = np.fft.rfft(frames * hann_window(), n=FFT, axis=-1)
    power = spectrum.real**2 + spectrum.imag**2
    return np.log(np.maximum(power @ mel_matrix().T, LOG_FLOOR)).astype(np.float32)


@dataclass
class Moments:
    """Mergeable float64 population moments; accepts one clip at a time."""

    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty finite matrix")
        n = len(values)
        mean = values.mean(axis=0)
        m2 = ((values - mean) ** 2).sum(axis=0)
        if not self.count:
            self.mean, self.m2, self.count = mean, m2, n
            return
        if mean.shape != self.mean.shape:
            raise ValueError("Moment dimensions changed")
        delta = mean - self.mean
        total = self.count + n
        self.m2 += m2 + delta**2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.count:
            raise ValueError("No training observations")
        scale = np.sqrt(np.maximum(self.m2 / self.count, 0))
        scale[scale == 0] = 1.0
        return self.mean.astype(np.float32), scale.astype(np.float32)


def fit_normalization(clips: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    moments = Moments()
    for clip in clips:
        moments.update(clip)
    return moments.finish()
