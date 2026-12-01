"""Synthetic "VHS concert" test material: piano-like, bowed-string-like, wind-like and timpani-like parts,
band-limited to ~9 kHz with mains hum, sub-rumble and tape hiss. No copyrighted audio needed."""

from __future__ import annotations

import numpy as np
from scipy import signal


def make_concert(seconds: float = 24.0, sr: int = 44100, seed: int = 0, degrade: bool = True, hum_hz: float = 50.2) -> np.ndarray:
    """Returns float32 mono ``(samples,)`` peaking around -6 dBFS."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    piano, strings, winds, timp = (np.zeros(n) for _ in range(4))
    for k, start in enumerate(np.arange(0.0, seconds, 0.75)):  # piano: decaying inharmonic-ish partials
        s = int(start * sr)
        m = min(n - s, int(2.2 * sr))
        tt = np.arange(m) / sr
        for f in ([261.6, 329.6, 392.0], [293.7, 349.2, 440.0], [246.9, 329.6, 415.3], [220.0, 277.2, 329.6])[k % 4]:
            for h in range(1, 14):
                piano[s : s + m] += 0.1 / h**1.1 * np.sin(2 * np.pi * f * h * (1 + 0.0004 * h * h) * tt) * np.exp(-tt * (1.2 + 0.5 * h))
    for f in (196.0, 246.9, 293.7, 392.0):  # strings: sawtooth section with vibrato and slow swells
        phase = 2 * np.pi * f * t + 2.5 * np.sin(2 * np.pi * (5.2 + f / 400) * t)
        strings += 0.05 * sum(np.sin(h * phase) / h for h in range(1, 30)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * t + f))
    for start, f in zip(np.arange(1.5, seconds, 3.0), [523.3, 587.3, 659.3, 698.5, 784.0, 659.3, 587.3, 523.3] * 4):  # winds
        s = int(start * sr)
        m = min(n - s, int(1.4 * sr))
        tt = np.arange(m) / sr
        env = np.minimum(1, tt / 0.08) * np.minimum(1, (tt[-1] - tt) / 0.15)
        winds[s : s + m] += 0.12 * env * sum(np.sin(2 * np.pi * f * h * tt) / h**1.5 for h in (1, 3, 5, 7))
    for start in np.arange(3.0, seconds, 6.0):  # timpani
        s = int(start * sr)
        m = min(n - s, int(1.5 * sr))
        tt = np.arange(m) / sr
        timp[s : s + m] += 0.5 * sum(np.sin(2 * np.pi * 98 * r * tt) * np.exp(-tt * (2 + r)) for r in (1.0, 1.5, 1.99, 2.44))
    mix = piano + strings + winds + timp
    mix = mix / np.max(np.abs(mix)) * 0.5
    if degrade:
        mix = signal.sosfiltfilt(signal.butter(8, 9000, fs=sr, output="sos"), mix)  # VHS linear-track bandwidth
        mix += 0.012 * rng.standard_normal(n)  # tape hiss
        mix += sum(a * np.sin(2 * np.pi * hum_hz * k * t + k) for k, a in ((1, 0.02), (2, 0.008), (3, 0.012), (5, 0.004)))
        mix += 0.03 * np.sin(2 * np.pi * 14 * t)  # motor rumble
    return mix.astype(np.float32)
