"""Stage 1 - pre-cleanup: sub-rumble high-pass, adaptive mains-hum notches, gentle DeepFilterNet 3 pass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import signal

from ..chunking import overlap_add


def declip(audio: np.ndarray, ceiling_ratio: float = 0.95, min_run: int = 2, context: int = 12) -> tuple[np.ndarray, int]:
    """Rebuild peaks that were chopped off at the recorder's ceiling. Returns ``(audio, repaired_runs)``.

    A clipped peak is a short run of samples stuck at the maximum level. Its flat top carries harsh
    overtones that are heard as crackle, all the more once the high band is restored. Each run is
    replaced by a smooth curve through the intact samples on both sides (a cubic spline), which
    overshoots the ceiling the way the real peak did; the whole signal is then scaled back to fit.
    Works at the source sample rate, before any resampling smears the flat tops.
    """
    from scipy.interpolate import CubicSpline

    out = audio.astype(np.float64).copy()
    peak = float(np.max(np.abs(out)))
    if peak <= 0:
        return audio, 0
    # Is the recording clipped at all? In an unclipped one the very loudest moments are rare, so the
    # level exceeded by only 0.01% of the samples lies well below the absolute maximum (around 70%
    # in clean orchestral recordings). When samples pile up at the ceiling it is nearly the maximum.
    # That level also serves as the ceiling itself: a lossy codec leaves a few overshoots above it.
    ceiling = float(np.percentile(np.abs(out), 99.99))
    if ceiling < 0.9 * peak:
        return audio, 0
    repaired = 0
    for channel in out:
        stuck = np.abs(channel) >= ceiling_ratio * ceiling
        edges = np.flatnonzero(np.diff(np.concatenate([[0], stuck.astype(np.int8), [0]])))
        for start, end in zip(edges[::2], edges[1::2]):  # [start, end) is one run
            if end - start < min_run or start < context or end + context > channel.size:
                continue
            left = np.arange(start - context, start)
            right = np.arange(end, end + context)
            good = np.concatenate([left[~stuck[left]], right[~stuck[right]]])
            if good.size < 6 or not (np.any(good < start) and np.any(good >= end)):
                continue
            curve = CubicSpline(good, channel[good])(np.arange(start, end))
            sign = np.sign(channel[start])
            # the rebuilt peak must rise above the clipped level, not dip below it or shoot off
            curve = np.clip(sign * curve, ceiling_ratio * ceiling, 2.0 * ceiling) * sign
            channel[start:end] = curve
            repaired += 1
    peak = float(np.max(np.abs(out)))
    if peak > 0.97:
        out *= 0.97 / peak
    return out.astype(np.float32), repaired


def highpass(audio: np.ndarray, sr: int, hz: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass (8th-order magnitude response)."""
    if hz <= 0:
        return audio
    sos = signal.butter(4, hz, "highpass", fs=sr, output="sos")
    return np.stack([signal.sosfiltfilt(sos, ch) for ch in audio]).astype(np.float32)


@dataclass
class HumReport:
    fundamental: float | None = None  # measured mains frequency (tape speed error shifts it off 50/60)
    notched: list[float] = field(default_factory=list)
    prominence_db: list[float] = field(default_factory=list)


def _prominence(freqs: np.ndarray, psd_db: np.ndarray, f: float) -> tuple[float, float]:
    """(peak frequency near ``f``, dB above the median of the surrounding band)."""
    near = (freqs >= f - 0.6) & (freqs <= f + 0.6)
    ring = (np.abs(freqs - f) > 2.0) & (np.abs(freqs - f) < 9.0)
    if not near.any() or not ring.any():
        return f, 0.0
    i = np.argmax(np.where(near, psd_db, -np.inf))
    return float(freqs[i]), float(psd_db[i] - np.median(psd_db[ring]))


def detect_hum(audio: np.ndarray, sr: int, mode: str = "auto", threshold_db: float = 8.0, max_hz: float = 1000.0) -> HumReport:
    """Find the mains fundamental (50 or 60 Hz, +/-0.8 Hz for tape speed error) and its audible harmonics.

    The fundamental itself must stand out: a harmonic series without it (for example sustained
    notes that happen to be multiples of 49 Hz) is music, not hum.

    Uses a median-over-time spectrum, so only tones that sit there for the whole recording
    count: held musical notes that happen to land near a harmonic do not trigger a notch.
    """
    report = HumReport()
    if mode == "off":
        return report
    mono = audio.mean(axis=0)
    limit = sr * 600  # ten minutes from the middle is plenty to characterise a constant tone
    if mono.size > limit:
        start = (mono.size - limit) // 2
        mono = mono[start : start + limit]
    nper = int(sr * 4)  # 0.25 Hz bins
    if mono.size < nper * 3:
        return report  # too short for a stable median spectrum
    freqs, psd = signal.welch(mono, sr, nperseg=nper, noverlap=nper // 2, average="median")
    psd_db = 10 * np.log10(psd + 1e-20)

    best: tuple[float, float] | None = None  # (score, fundamental)
    for base in ((50.0, 60.0) if mode == "auto" else (float(mode),)):
        for f0 in np.arange(base - 0.8, base + 0.8001, 0.1):
            score = float(np.mean([_prominence(freqs, psd_db, f0 * k)[1] for k in (1, 2, 3, 4)]))
            if best is None or score > best[0]:
                best = (score, float(f0))
    if best is None or best[0] < threshold_db * 0.6:
        return report
    f0 = best[1]
    # refine on the strongest low harmonic, then walk up the series
    peaks = [(_prominence(freqs, psd_db, f0 * k), k) for k in (1, 2, 3)]
    if peaks[0][0][1] < threshold_db:
        return report
    (peak_f, _), k = max(peaks, key=lambda p: p[0][1])
    f0 = peak_f / k
    report.fundamental = round(f0, 3)
    k = 1
    while f0 * k <= max_hz:
        peak_f, prom = _prominence(freqs, psd_db, f0 * k)
        if prom >= threshold_db:
            report.notched.append(round(peak_f, 2))
            report.prominence_db.append(round(prom, 1))
        k += 1
    if not report.notched:
        report.fundamental = None
    return report


def notch(audio: np.ndarray, sr: int, freqs: list[float], bandwidth_hz: float = 1.6) -> np.ndarray:
    """Zero-phase narrow notches (constant bandwidth, so high harmonics stay surgical)."""
    if not freqs:
        return audio
    sos = np.vstack([signal.tf2sos(*signal.iirnotch(f, f / bandwidth_hz, fs=sr)) for f in freqs if f < sr / 2 - 100])
    return np.stack([signal.sosfiltfilt(sos, ch) for ch in audio]).astype(np.float32)


# ---- tonal restoration ----------------------------------------------------------------------

# Long-term 1/3-octave spectrum of well-recorded orchestral / piano music, in dB relative to the
# 200-800 Hz region (frequency, level). A smooth target, not a fingerprint of any one recording.
REFERENCE_TILT = ((31.5, -20.0), (63.0, -11.0), (125.0, -5.0), (250.0, -1.5), (500.0, 0.0), (1000.0, -2.5),
                  (2000.0, -7.5), (4000.0, -15.0), (8000.0, -26.0), (16000.0, -36.0), (22000.0, -42.0))  # fmt: skip


def tone_curve(
    audio: np.ndarray, sr: int, bandwidth_hz: float, amount: float = 0.75, max_boost_db: float = 14.0, max_cut_db: float = 8.0
) -> tuple[np.ndarray, np.ndarray]:
    """Corrective EQ ``(frequencies, gain_db)`` that moves the recording's tonal balance towards the reference.

    The recording's own 1/3-octave spectrum is compared with :data:`REFERENCE_TILT`, the difference
    is smoothed over about an octave (so notes and resonances are left alone), limited, and faded
    out towards the recording's bandwidth: nothing is boosted where there is only noise.
    """
    mono = audio.mean(axis=0)
    limit = sr * 300
    if mono.size > limit:
        start = (mono.size - limit) // 2
        mono = mono[start : start + limit]
    freqs, psd = signal.welch(mono, sr, nperseg=16384)
    centres = 1000.0 * 2.0 ** (np.arange(-15, 14) / 3.0)
    centres = centres[(centres >= 40.0) & (centres <= min(bandwidth_hz, sr / 2 * 0.9))]
    level = np.array([10 * np.log10(psd[(freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum() + 1e-30) for c in centres])
    mid = (centres > 200.0) & (centres < 800.0)
    level -= level[mid].mean()
    ref_f, ref_db = np.array(REFERENCE_TILT).T
    target = np.interp(np.log2(centres), np.log2(ref_f), ref_db)
    diff = target - level
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    padded = np.pad(diff, 2, mode="edge")
    diff = np.convolve(padded, kernel / kernel.sum(), mode="valid")  # about one octave of smoothing
    diff -= diff[mid].mean()  # the mid-range is the anchor: overall level is not this stage's business
    gain = np.clip(diff * float(np.clip(amount, 0.0, 1.0)), -max_cut_db, max_boost_db)
    fade = np.clip(np.log2(bandwidth_hz / centres) / 0.5, 0.0, 1.0)  # last half octave below the bandwidth
    return centres, gain * fade


def apply_tone(audio: np.ndarray, sr: int, centres: np.ndarray, gain_db: np.ndarray) -> np.ndarray:
    """Apply a tone curve with a linear-phase FIR (no phase shift, so transients keep their shape)."""
    grid = np.concatenate([[0.0], centres, [sr / 2]])
    gains = np.concatenate([[gain_db[0]], gain_db, [0.0]])
    taps = signal.firwin2(4095, grid, 10 ** (gains / 20.0), fs=sr)
    return np.stack([signal.oaconvolve(ch.astype(np.float64), taps, mode="same") for ch in audio]).astype(np.float32)


# ---- music-safe stationary hiss reduction -------------------------------------------------

_N_FFT, _HOP = 2048, 512


def estimate_noise_profile(audio: np.ndarray, sr: int) -> np.ndarray | None:
    """Per-bin power of the stationary noise floor (tape hiss), or None if it cannot be estimated.

    Two estimates are combined bin by bin (the lower one wins, which avoids mistaking quiet music
    for noise): the mean spectrum of the quietest 5% of frames, and a minimum-statistics estimate
    (20th percentile over time, bias-corrected for exponentially distributed noise power).
    """
    mono = audio.mean(axis=0)
    limit = sr * 300
    if mono.size > limit:  # five minutes spread over the recording
        parts = np.array_split(mono, 10)
        mono = np.concatenate([p[: limit // 10] for p in parts])
    if mono.size < sr * 2:
        return None
    _, _, spec = signal.stft(mono, sr, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
    power = (np.abs(spec) ** 2).astype(np.float32)
    frame = power.sum(axis=0)
    live = frame > frame.max() * 1e-9  # ignore digital silence (blank tape leader, padding)
    if live.sum() < 50:
        return None
    power, frame = power[:, live], frame[live]
    quiet = power[:, frame <= np.quantile(frame, 0.05)].mean(axis=1)
    minstat = np.quantile(power, 0.20, axis=1) / 0.223
    return np.minimum(quiet, minstat).astype(np.float32)


def spectral_denoise(
    audio: np.ndarray, sr: int, atten_db: float, noise_power: np.ndarray,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:  # fmt: skip
    """Spectral subtraction of a fixed noise profile, never attenuating any bin by more than ``atten_db``.

    Unlike a speech enhancer this only removes energy that looks like the measured noise floor,
    so sustained notes, reverb tails and quiet passages are left alone.
    """
    from scipy.ndimage import uniform_filter

    floor = 10 ** (-abs(atten_db) / 20)
    noise = noise_power[:, None] * 2.0  # over-subtraction factor

    def run(chunk: np.ndarray) -> np.ndarray:
        out = np.empty_like(chunk)
        for c, x in enumerate(chunk):
            _, _, spec = signal.stft(x, sr, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
            power = np.abs(spec) ** 2
            gain = np.sqrt(np.clip(1.0 - noise / (power + 1e-20), 0.0, 1.0))
            gain = uniform_filter(np.maximum(gain, floor), size=(3, 5))  # tame musical noise
            _, y = signal.istft(spec * gain, sr, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
            y = y[: x.size] if y.size >= x.size else np.pad(y, (0, x.size - y.size))
            out[c] = y
        return out

    return overlap_add(audio, run, chunk=sr * 30, overlap=sr, progress=progress)


class Denoiser:
    """DeepFilterNet 3 with an attenuation limit, run in overlapping chunks at 48 kHz."""

    def __init__(self) -> None:
        import torch
        import torchaudio

        # DeepFilterNet 0.5.6 imports an I/O type that newer torchaudio releases removed; it is
        # only used for file loading, which this app does not go through.
        try:
            import torchaudio.backend.common  # noqa: F401
        except Exception:
            import sys
            import types

            meta = getattr(torchaudio, "AudioMetaData", type("AudioMetaData", (), {}))
            backend, common = types.ModuleType("torchaudio.backend"), types.ModuleType("torchaudio.backend.common")
            common.AudioMetaData = meta
            backend.common = common
            sys.modules.setdefault("torchaudio.backend", backend)
            sys.modules.setdefault("torchaudio.backend.common", common)
        # DeepFilterNet asks git which commit it was built from, for its log. Installed as a package it is
        # not in a repository, and git's "fatal: not a git repository" lands in the terminal. Hide git's
        # complaint for the duration of the start-up; the answer (no commit) is the same.
        import subprocess

        check_output = subprocess.check_output

        def quiet_git(args, *more, **kwargs):
            if isinstance(args, (list, tuple)) and args and args[0] == "git":
                kwargs.setdefault("stderr", subprocess.DEVNULL)
            return check_output(args, *more, **kwargs)

        subprocess.check_output = quiet_git
        try:
            from df.enhance import enhance, init_df

            self._torch, self._enhance = torch, enhance
            self.model, self.state, _ = init_df(default_model="DeepFilterNet3", log_level="ERROR", log_file=None)
        finally:
            subprocess.check_output = check_output
        self.sr = self.state.sr()

    def __call__(
        self, audio: np.ndarray, sr: int, atten_db: float, progress: Callable[[float], None] | None = None
    ) -> np.ndarray:
        if sr != self.sr:
            raise ValueError(f"DeepFilterNet expects {self.sr} Hz audio, got {sr}")

        def run(chunk: np.ndarray) -> np.ndarray:
            with self._torch.no_grad():
                out = self._enhance(self.model, self.state, self._torch.from_numpy(np.ascontiguousarray(chunk)),
                                    atten_lim_db=atten_db)  # fmt: skip
            return out.numpy()

        return overlap_add(audio, run, chunk=sr * 30, overlap=sr, progress=progress)

    def programme_loss_db(self, audio: np.ndarray, sr: int, seconds: float = 10.0) -> float:
        """How much DeepFilterNet (unlimited) turns down the loudest passage of the recording.

        It is a speech enhancer: on speech this is close to 0 dB, but it classifies instrumental
        music as noise. A large negative number means the "denoised" result would mostly be the
        attenuation limit applied to the music itself.
        """
        n = int(seconds * sr)
        mono = audio.mean(axis=0)
        if mono.size > n:
            block = sr // 2
            energy = np.add.reduceat(mono.astype(np.float64) ** 2, np.arange(0, mono.size, block))
            window = max(1, n // block)
            start = int(np.argmax(np.convolve(energy, np.ones(window), "valid"))) * block
            audio = audio[:, start : start + n]
        with self._torch.no_grad():
            out = self._enhance(self.model, self.state, self._torch.from_numpy(np.ascontiguousarray(audio)),
                                atten_lim_db=None).numpy()  # fmt: skip
        rms_in, rms_out = np.sqrt(np.mean(audio.astype(np.float64) ** 2)), np.sqrt(np.mean(out.astype(np.float64) ** 2))
        return float(20 * np.log10((rms_out + 1e-12) / (rms_in + 1e-12)))

    def close(self) -> None:
        self.model = None
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
